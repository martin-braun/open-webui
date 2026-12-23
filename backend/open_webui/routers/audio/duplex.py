"""Direct native Duplex calls. All state belongs to one authenticated socket."""

import base64
import binascii
import logging
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
from uuid import uuid4

from open_webui.routers.audio.duplex_retirement import ITEM_EVENTS, DuplexRetirement, DuplexSyncError
from open_webui.utils.json_codec import JSONCodec

log = logging.getLogger(__name__)
LIMIT = 4096
INSTRUCTIONS = (
    'You are a conversational voice assistant. Answer the user directly in their language. '
    'Use natural spoken language and keep responses concise unless the user asks for more detail.'
)
TRANSCRIPTION = 'conversation.item.input_audio_transcription.'
TEXT_EVENTS = {
    f'response.{name}.{suffix}'
    for name in ('text', 'output_text', 'audio_transcript', 'output_audio_transcript')
    for suffix in ('delta', 'done')
}
AUDIO_EVENTS = {'response.audio.delta', 'response.output_audio.delta'}
INTERRUPTED = {'cancelled', 'canceled', 'interrupted'}


def trace_id(value):
    # Provider-assigned IDs are opaque and can contain user-controlled data.
    return sha256(value.encode()).hexdigest()[:12]


def identity(value):
    if not isinstance(value, str) or not 0 < len(value) <= 256:
        raise ValueError('Missing or invalid Duplex item identity')
    return value


def pcm_samples(data):
    try:
        pcm = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise ValueError('Invalid Duplex PCM') from None
    if not pcm or len(pcm) % 2:
        raise ValueError('Invalid Duplex PCM')
    return len(pcm) // 2


def session_config(config, voice):
    params = config.get('audio.realtime.input_params') or {}
    tuning = params.get('turn_detection') or {}
    transcription = params.get('transcription') or {}
    if not isinstance(tuning, dict) or not isinstance(transcription, dict):
        raise ValueError('Invalid Duplex transcription or VAD settings')
    audio_input = {'transcription': {**transcription, 'model': config['audio.realtime.transcription_model']}}
    if 'noise_reduction' in params:
        audio_input['noise_reduction'] = params['noise_reduction']
    # Turn prompts may require delegation. In Duplex the model answers directly;
    # the bridge alone starts generation, the provider decides barge-in, and
    # only browser playback reports commit assistant audio to native history.
    return {
        'model': config['audio.realtime.model'],
        'voice': voice,
        'instructions': INSTRUCTIONS,
        'modalities': ['audio', 'text'],
        'input_audio_format': 'pcm16',
        'output_audio_format': 'pcm16',
        'audio': {'input': audio_input},
        'turn_detection': {
            'type': 'server_vad',
            'create_response': False,
            'interrupt_response': True,
            'threshold': tuning.get('threshold', 0.7),
            'silence_duration_ms': tuning.get('silence_duration_ms', 700),
            'prefix_padding_ms': tuning.get('prefix_padding_ms', 300),
        },
        'overlap_policy': 'barge_in_on_speech',
        'playback_commit_policy': 'ack_only',
        'extra_body': {'auto_response': False},
    }


def verify_session(session, expected):
    vad = session.get('turn_detection') or {}
    transcription = (
        ((session.get('audio') or {}).get('input') or {}).get('transcription')
        or session.get('input_audio_transcription')
        or {}
    )
    if (
        vad.get('type') != 'server_vad'
        or vad.get('create_response') is not False
        or vad.get('interrupt_response') is not True
        or (session.get('extra_body') or {}).get('auto_response', False) is not False
        or session.get('auto_response', False) is not False
        or set(session.get('modalities') or []) != {'audio', 'text'}
        or any(session.get(key) != expected[key] for key in ('overlap_policy', 'playback_commit_policy'))
        or any(session.get(key, 'pcm16') != 'pcm16' for key in ('input_audio_format', 'output_audio_format'))
    ):
        raise ValueError('Provider did not confirm native Duplex playback and manual response settings.')
    if any(transcription.get(k) != v for k, v in expected['audio']['input']['transcription'].items()):
        raise ValueError('Provider did not confirm Duplex input transcription.')
    # Tuning may be absent from the public snapshot, but must not contradict it.
    for key in ('threshold', 'silence_duration_ms', 'prefix_padding_ms'):
        if key in vad and vad[key] != expected['turn_detection'][key]:
            raise ValueError('Provider rejected Duplex voice activity settings.')


@dataclass
class Turn:
    order: int
    state: str = 'pending'
    request: str | None = None
    response: str | None = None
    attempts: int = 0
    cancel: bool = False


@dataclass
class Playback:
    response: str
    rate: int
    samples: int = 0
    played: int = 0
    confirmed: int = 0
    warned: bool = False

    @property
    def milliseconds(self):
        # A partial final millisecond still has to be committed under ack_only.
        return (self.samples * 1000 + self.rate - 1) // self.rate


class DuplexProtocol:
    def __init__(self, auth, count):
        if type(auth.get('duplex_version')) is not int or auth['duplex_version'] != 1:
            raise ValueError('Update the frontend before using native Duplex calls.')
        self.call_id = identity(auth.get('call_id'))
        self.count = count
        self.capacity = LIMIT
        self.retirement = None
        self.blocked = False
        self.session_id = None
        self.history = set()
        self.inputs = {}
        self.discarded = set()
        self.transcribed = set()
        self.early_transcripts = {}
        self.audio_parts = {}
        self.final_parts = {}
        self.predecessors = {}
        self.pending = deque()
        self.creating = None
        self.active = None
        self.responses = {}
        self.playback = {}
        self.cleared = set()
        self.clear_receipts = set()
        self.operations = {}
        self.completed_operations = set()
        self.samples = 0
        self.deadline = None
        self.busy = False
        self.busy_response = None
        self.finished_conflicts = set()
        self.progress = None
        self.speech_target = None
        self.speech_seen = False
        self.outputs = {}
        self.last_response = None

    async def open(self, upstream, ws, config, voice):
        settings = session_config(config, voice)
        update = {'type': 'session.update', 'session': settings}
        # Native servers may wait for a model-bearing update before opening.
        # Reapplying it to the same socket also works with eager session.created.
        await upstream.send_json(update)
        created = await upstream.receive_json()
        if created.get('type') != 'session.created':
            raise ValueError('Provider did not open a native Duplex session. Check the endpoint and model.')
        session = created.get('session') or {}
        self.session_id = identity(session.get('id') or created.get('session_id'))
        # Some creation snapshots only contain an ID. The two native policies
        # must then be positively confirmed by session.updated before capture.
        if session.get('duplex') is False or session.get('session_mode') == 'turn':
            raise ValueError('Provider does not support native Duplex calls.')
        self.apply_capacity(session)
        await upstream.send_json(update)
        updated = await upstream.receive_json()
        if updated.get('type') != 'session.updated':
            raise ValueError('Provider rejected native Duplex configuration. Check voice and transcription settings.')
        self.settings = settings
        self.confirm(updated)
        await self.import_history(upstream, ws)
        if self.count:
            self.retirement = DuplexRetirement(self.count, self.call_id)
        log.info('Realtime Duplex enabled: session=%s retention=%d', trace_id(self.session_id), self.count)

    async def import_history(self, upstream, ws):
        await ws.send_json({'type': 'bridge.duplex.history', 'call_id': self.call_id})
        raw = await ws.receive_text()
        if len(raw.encode()) > 512 * 1024:
            raise ValueError('Duplex history is too large')
        history = JSONCodec.loads(raw)
        if (
            not isinstance(history, dict)
            or history.get('type') != 'bridge.duplex.history'
            or history.get('call_id') != self.call_id
        ):
            raise ValueError('Missing initial Duplex history')
        messages = history.get('messages')
        if not isinstance(messages, list) or len(messages) > 100:
            raise ValueError('Invalid Duplex history')
        budget = 64000
        waiting = {}
        previous = None
        for message in messages:
            if not isinstance(message, dict) or set(message) != {'role', 'content'}:
                raise ValueError('Invalid Duplex history item')
            role, text = message['role'], message['content']
            if (
                role not in ('user', 'assistant')
                or not isinstance(text, str)
                or not 0 < len(text) <= min(32000, budget)
            ):
                raise ValueError('Invalid Duplex history content')
            budget -= len(text)
            item_id = f'owui_history_{uuid4().hex}'
            self.history.add(item_id)
            request_id = uuid4().hex
            waiting[item_id] = (request_id, previous)
            await upstream.send_json(
                {
                    'type': 'conversation.item.create',
                    'event_id': request_id,
                    **({'previous_item_id': previous} if previous else {}),
                    'item': {
                        'id': item_id,
                        'type': 'message',
                        'role': role,
                        'content': [{'type': 'input_text' if role == 'user' else 'output_text', 'text': text}],
                    },
                }
            )
            previous = item_id
        while waiting:
            event = await upstream.receive_json()
            if event.get('type') == 'session.updated':
                self.confirm(event)
            elif event.get('type') in ITEM_EVENTS:
                item_id = (event.get('item') or {}).get('id')
                if item_id in waiting:
                    request_id, previous = waiting.pop(item_id)
                    if previous and event.get('previous_item_id', previous) != previous:
                        raise ValueError('Provider reordered Duplex chat history.')
                    self.completed_operations.add(request_id)
            else:
                raise ValueError('Provider did not accept initial Duplex history.')

    def confirm(self, event):
        session = event.get('session') or {}
        if (
            session.get('id', self.session_id) != self.session_id
            or session.get('duplex') is False
            or session.get('session_mode') == 'turn'
        ):
            raise ValueError('Unexpected Duplex session change')
        verify_session(session, self.settings)
        self.apply_capacity(session)

    def apply_capacity(self, session):
        capacity = (session.get('limit_mm_per_prompt') or {}).get('audio')
        if type(capacity) is int and capacity > 0:
            self.capacity = min(self.capacity, capacity)
            if self.count:
                self.count = min(self.count, capacity)
                if self.retirement:
                    self.retirement.count = self.count

    def operation(self, kind, **fields):
        event_id = uuid4().hex
        self.operations[event_id] = (kind, fields.get('response_id'), fields.get('item_id'), fields.get('played_ms'))
        if len(self.operations) > 1024:
            self.operations.pop(next(iter(self.operations)))
        return {'type': kind, 'event_id': event_id, **fields}

    def command(self, event):
        kind = event.get('type')
        if kind == 'input_audio_buffer.append' and set(event) == {'type', 'audio'}:
            # duplex-audio.js converts the 24 kHz graph to 16 kHz before framing.
            # Clock only validated frames, never browser timestamps or mute gaps.
            samples = pcm_samples(event['audio'])
            if samples != 3200:
                raise ValueError('Expected a 200 ms Duplex microphone frame')
            self.samples += samples
            return [
                {
                    **event,
                    'input_audio_format': 'pcm16',
                    'sample_rate_hz': 16000,
                    'duration_ms': samples // 16,
                    'audio_end_ms': self.samples // 16,
                }
            ]
        if kind == 'input_audio_buffer.clear' and set(event) == {'type'}:
            return [event]
        if kind == 'bridge.duplex.saved' and self.retirement:
            self.retirement.saved(event)
            return []
        if kind == 'playback.ack' and set(event) == {'type', 'response_id', 'item_id', 'played_ms', 'committed_ms'}:
            audio = self.playback.get(event['item_id'])
            played = event['played_ms']
            if (
                not audio
                or audio.response != event['response_id']
                or type(played) is not int
                or type(event['committed_ms']) is not int
                or event['committed_ms'] != played
                or not audio.played <= played <= audio.milliseconds
            ):
                raise ValueError('Invalid Duplex playback progress')
            if played == audio.played:
                return []
            audio.played = played
            self.progress = monotonic()
            if played == audio.milliseconds and audio.response != self.active:
                log.debug(
                    'Duplex playback drained order=%d ms=%d', self.inputs[self.responses[audio.response]].order, played
                )
            return [self.operation(kind, **{k: v for k, v in event.items() if k != 'type'})]
        if kind == 'bridge.duplex.stop' and set(event) == {'type', 'input_item_id'}:
            turn = self.inputs.get(event['input_item_id'])
            if not turn:
                raise ValueError('Unknown Duplex interruption target')
            if turn.cancel:
                return []
            turn.cancel = True
            if (
                turn.response
                and turn.response not in self.cleared
                and (turn.response == self.active or turn.response in self.playing())
            ):
                return [self.stop(turn.response)]
            return []
        raise ValueError('Unsupported Duplex command')

    def stop(self, response):
        kind = 'response.cancel' if response == self.active else 'output_audio_buffer.clear'
        self.cleared.add(response)
        return self.operation(kind, response_id=response)

    def playing(self):
        return {
            audio.response
            for audio in self.playback.values()
            if audio.response not in self.cleared and audio.played < audio.milliseconds
        }

    def pump(self):
        if self.blocked:
            return []
        now = monotonic()
        if self.retirement:
            self.retirement.check_timeout()
        if self.deadline and now >= self.deadline:
            if self.busy:
                raise DuplexSyncError('Duplex provider remained busy without confirming progress.')
            raise ValueError('Duplex provider did not confirm response availability. Start a new call.')
        if self.creating or self.active or not self.pending:
            return []
        # A stopped, explicitly rejected request has no generation to cancel.
        # Keep the capacity barrier for the next input, not a retry of this one.
        if self.inputs[self.pending[0]].cancel and self.inputs[self.pending[0]].attempts:
            self.inputs[self.pending.popleft()].state = 'cancelled'
            if not self.pending:
                return []
        selected = self.pending[0]
        turn = self.inputs[selected]
        if self.playing() or self.busy:
            if turn.state != 'waiting':
                log.debug('Duplex waiting for provider playback order=%d', turn.order)
            turn.state = 'waiting'
            if not self.busy and now - (self.progress or now) > 30:
                raise ValueError('Duplex playback progress stalled.')
            return []
        if self.retirement:
            ready, operation = self.retirement.prepare(selected)
            if not ready:
                turn.state = 'retiring'
                return [operation] if operation else []
        elif turn.order >= self.capacity:
            raise DuplexSyncError('Provider audio capacity reached with Duplex retirement disabled.')
        self.creating = selected
        turn.request = uuid4().hex
        turn.attempts += 1
        turn.state = 'submitted'
        self.deadline = now + 15
        log.debug('Duplex request order=%d event=%s', turn.order, turn.request)
        return [
            {'type': 'response.create', 'event_id': turn.request, 'response': {'metadata': {'input_item_id': selected}}}
        ]

    def error(self, event):
        error = event.get('error') or {}
        code = error.get('code')
        event_id = error.get('event_id') or event.get('event_id')
        command, rid, iid, progress = self.operations.get(event_id, (None, None, None, None))
        log.debug(
            'Duplex provider error type=%s request=%s',
            code
            if code in ('response_cancel_not_active', 'response_already_active', 'invalid_request_error')
            else 'other',
            trace_id(event_id) if isinstance(event_id, str) else 'uncorrelated',
        )
        if event_id and event_id in self.completed_operations:
            return
        if command and rid != self.last_response:
            return
        if code == 'response_cancel_not_active':
            return
        if self.retirement and event_id and event_id == self.retirement.operation_id:
            raise DuplexSyncError('Duplex provider rejected safe audio retirement.')
        if self.creating and event_id == self.inputs[self.creating].request:
            turn = self.inputs[self.creating]
            if code == 'response_already_active':
                self.completed_operations.add(event_id)
                if turn.attempts >= 4:
                    raise DuplexSyncError('Duplex provider repeatedly rejected generation as busy.')
                log.debug('Duplex provider busy request=%s attempt=%d', event_id, turn.attempts)
                self.busy = True
                self.busy_response = error.get('response_id') or event.get('response_id')
                self.creating = None
                self.deadline = monotonic() + 15
                turn.state = 'waiting'
                return
            turn.state = 'failed'
            raise ValueError('Duplex provider rejected targeted native audio generation.')
        if command == 'playback.ack':
            audio = self.playback[iid]
            if rid in self.cleared or progress <= audio.confirmed or audio.warned:
                return
            # A later cumulative receipt can cover the rejected report. Do not
            # reset rendered progress, replay audio or terminate transcription.
            audio.warned = True
            return {
                'type': 'bridge.error',
                'fatal': False,
                'code': 'duplex_playback',
                'message': 'Duplex provider rejected playback progress. Spoken history may be incomplete.',
            }
        raise ValueError('Duplex provider rejected a call operation.')

    def commit(self, event):
        details = event.get('event') or {}
        item = details.get('item') or event.get('item') or {}
        item_id = event.get('item_id') or details.get('item_id') or item.get('id')
        if item_id in self.history or (self.retirement and item_id in self.retirement.replacements):
            return None
        if item_id in self.inputs or item_id in self.discarded:
            return None
        if len(self.inputs) + len(self.discarded) >= LIMIT:
            raise ValueError('Duplex call limit reached. Start a new call.')
        if any(
            source.get('no_response') is True
            or source.get('empty') is True
            or source.get('discarded') is True
            or source.get('is_speech') is False
            or source.get('status') == 'discarded'
            for source in (event, details, item)
        ):
            if item_id:
                self.discarded.add(identity(item_id))
                self.early_transcripts.pop(item_id, None)
            return None
        identity(item_id)
        if item.get('content'):
            self.input_snapshot({'item_id': item_id, 'previous_item_id': event.get('previous_item_id')}, item)
        if len(self.pending) >= 64:
            raise ValueError('Too many unanswered Duplex inputs. Start a new call.')
        order = len(self.inputs)
        self.inputs[item_id] = Turn(order)
        if self.blocked:
            self.inputs[item_id].state = 'failed'
        else:
            self.pending.append(item_id)
        if self.retirement:
            self.retirement.commit(item_id, order)
            if item_id in self.early_transcripts:
                self.retirement.transcription(item_id, self.early_transcripts.pop(item_id))
        log.debug(
            'Duplex committed session=%s input=%s order=%d pending=%d',
            trace_id(self.session_id),
            trace_id(item_id),
            order,
            len(self.pending),
        )
        return {
            'type': event['type'],
            'item_id': item_id,
            'bridge_input_order': order,
            'previous_item_id': event.get(
                'previous_item_id', details.get('previous_item_id', self.predecessors.get(item_id))
            ),
        }

    def input_snapshot(self, event, item):
        iid = identity(item.get('id') or event.get('item_id'))
        if iid in self.discarded or (self.retirement and iid in self.retirement.replacements):
            return
        if iid not in self.audio_parts and len(self.audio_parts) >= LIMIT:
            raise ValueError('Duplex input item limit reached')
        indices = {i for i, part in enumerate(item.get('content') or []) if part.get('type') == 'input_audio'}
        if not indices:
            return
        if iid in self.transcribed and indices != self.audio_parts[iid]:
            raise ValueError('Duplex provider changed finalized audio parts.')
        self.audio_parts[iid] = indices
        self.predecessors[iid] = event.get('previous_item_id')

    def transcription(self, event, iid):
        kind = event['type']
        if (
            iid in self.discarded
            or iid in self.transcribed
            or (self.retirement and iid in self.retirement.replacements)
        ):
            return None
        identity(iid)
        if kind not in {TRANSCRIPTION + suffix for suffix in ('delta', 'completed', 'failed')}:
            return None
        index = event.get('content_index', 0)
        if type(index) is not int or not 0 <= index < 128:
            raise ValueError('Unexpected Duplex input audio part')
        if iid not in self.audio_parts and len(self.audio_parts) >= LIMIT:
            raise ValueError('Duplex input item limit reached')
        # Native microphone commits normally have a single audio part. If a
        # snapshot declares more, never use a partial final as text coverage.
        indices = self.audio_parts.setdefault(iid, {index})
        if index not in indices:
            raise ValueError('Unexpected Duplex input audio part')
        if kind.endswith('.delta'):
            return {'type': kind, 'item_id': iid, 'content_index': index, 'delta': event.get('delta', '')}
        text = event.get('transcript') or ''
        if not isinstance(text, str):
            raise ValueError('Invalid Duplex transcript')
        parts = self.final_parts.setdefault(iid, {})
        parts.setdefault(index, None if kind.endswith('.failed') else text)
        if parts.keys() != indices:
            return None
        failed = None in parts.values()
        text = '\n'.join(parts[i] or '' for i in sorted(indices))
        text = text if text.strip() else ''
        coverage = text if all(part and part.strip() for part in parts.values()) else ''
        del self.final_parts[iid]
        # Keep a tombstone, not a second archive of retired transcripts.
        self.transcribed.add(iid)
        if self.retirement:
            if iid in self.inputs:
                self.retirement.transcription(iid, coverage)
            else:
                self.early_transcripts[iid] = coverage
        return {
            'type': TRANSCRIPTION + ('failed' if failed else 'completed'),
            'item_id': iid,
            'transcript': text,
            'complete': bool(coverage),
        }

    def accepted(self, response):
        rid = identity(response.get('id'))
        if rid in self.responses:
            return None, []
        selected = self.creating
        if not selected or (response.get('metadata') or {}).get('input_item_id') != selected:
            raise ValueError('Duplex requires a provider that confirms targeted native audio responses.')
        turn = self.inputs[selected]
        self.completed_operations.add(turn.request)
        self.pending.popleft()
        self.creating = self.deadline = None
        self.active = rid
        self.last_response = rid
        self.responses[rid] = selected
        turn.response = rid
        turn.state = 'accepted'
        log.debug('Duplex accepted order=%d request=%s response=%s', turn.order, turn.request, trace_id(rid))
        return {'type': 'response.created', 'response': {'id': rid, 'metadata': {'input_item_id': selected}}}, (
            [self.stop(rid)] if turn.cancel else []
        )

    def affected(self):
        # A response can own several items. Prefer the one still audible over
        # a newer generation, and never guess between multiple audible owners.
        playing = self.playing()
        if len(playing) == 1:
            return playing.pop()
        if not playing and self.active not in self.cleared:
            return self.active
        return None

    def advance(self, rid):
        if self.busy and self.busy_response in (None, rid):
            self.busy = False
            self.busy_response = None
            self.deadline = None

    def observe(self, event):
        """Return a browser event and immediate provider commands, without waiting for receipts."""
        kind = event.get('type')
        if not isinstance(kind, str):
            raise ValueError('Invalid Duplex event')
        details = event.get('event') or {}
        if not isinstance(details, dict):
            details = {}
        if event.get('session_id', self.session_id) != self.session_id or kind == 'session.created':
            raise ValueError('Unexpected Duplex provider session')
        if kind == 'error':
            return self.error(event), []
        if kind == 'session.updated':
            self.confirm(event)
            return None, []
        if kind == 'input_audio_buffer.committed':
            return self.commit(event), []
        if kind in {
            'input_audio_buffer.speech_started',
            'input_audio_buffer.speech_stopped',
            'input_audio_buffer.cleared',
        }:
            if kind.endswith('speech_started'):
                self.speech_target = self.affected()
                self.speech_seen = True
            return {'type': kind, 'item_id': event.get('item_id') or details.get('item_id')}, []
        item = event.get('item') or {}
        iid = event.get('item_id') or item.get('id') or details.get('item_id')
        if iid in self.history:
            return None, []
        if self.retirement and not self.blocked and (kind in ITEM_EVENTS or kind == 'conversation.item.deleted'):
            previous = self.retirement.operation_id
            command = self.retirement.observe(event)
            if previous and previous != self.retirement.operation_id:
                self.completed_operations.add(previous)
            if command or iid in self.retirement.replacements:
                return None, [command] if command else []
        if kind in ITEM_EVENTS:
            if item.get('role') == 'user':
                self.input_snapshot(event, item)
            if item.get('role') != 'assistant' or item.get('type') != 'message':
                return None, []
            return event, []
        if kind.startswith(TRANSCRIPTION):
            return self.transcription(event, iid), []
        rid = event.get('response_id') or details.get('response_id')
        if kind == 'playback.acknowledged':
            audio = self.playback.get(iid)
            if audio and (not rid or audio.response == rid):
                progress = details.get(
                    'committed_ms', event.get('committed_ms', details.get('played_ms', event.get('played_ms')))
                )
                if type(progress) is int and audio.confirmed < progress <= audio.played:
                    audio.confirmed = progress
                    if audio.response == self.last_response or audio.response == self.busy_response:
                        self.advance(audio.response)
            return None, []
        if kind in {'output_audio_buffer.cleared', 'overlap.decision'}:
            if not rid and iid in self.playback:
                rid = self.playback[iid].response
            if kind == 'overlap.decision':
                if event.get('action', details.get('action')) != 'barge_in':
                    return None, []
                rid = rid or (self.speech_target if self.speech_seen else self.affected())
            if (
                kind == 'output_audio_buffer.cleared'
                and rid
                and rid not in self.clear_receipts
                and (rid == self.last_response or rid == self.busy_response)
            ):
                self.clear_receipts.add(rid)
                self.advance(rid)
            if rid not in self.responses:
                return None, []
            if rid in self.cleared:
                return None, []
            if rid == self.last_response:
                self.advance(rid)
            self.cleared.add(rid)
            log.debug('Duplex provider interrupted order=%d', self.inputs[self.responses[rid]].order)
            return {'type': 'output_audio_buffer.cleared', 'response_id': rid}, []
        if kind == 'response.created':
            return self.accepted(event['response'])
        if kind == 'response.done':
            response = event['response']
            rid = identity(response['id'])
            if rid != self.active:
                # A correlated busy rejection can refer to provider work that
                # was never accepted for this request. Its terminal event frees
                # capacity, but must not claim or finalize our pending input.
                if self.busy and rid == self.busy_response and rid not in self.finished_conflicts:
                    self.finished_conflicts.add(rid)
                    self.advance(rid)
                if rid in self.responses and response.get('status') in INTERRUPTED and rid not in self.cleared:
                    # A late cancellation may still own draining audio after done.
                    self.cleared.add(rid)
                    return {'type': 'output_audio_buffer.cleared', 'response_id': rid}, []
                return None, []
            status = response.get('status', 'completed')
            turn = self.inputs[self.responses[rid]]
            turn.state = status
            self.active = None
            self.advance(rid)
            if status in INTERRUPTED:
                # A terminal cancellation need not be followed by a buffer clear.
                self.cleared.add(rid)
            log.debug('Duplex generation ended order=%d interrupted=%s', turn.order, rid in self.cleared)
            return {'type': kind, 'response': {'id': rid, 'status': status, 'output': response.get('output') or []}}, []
        if kind in AUDIO_EVENTS | TEXT_EVENTS | {
            'response.output_item.added',
            'response.output_item.done',
            'response.audio.done',
            'response.output_audio.done',
        }:
            if rid not in self.responses:
                raise ValueError('Unknown Duplex response')
            event['response_id'] = rid
            if rid == self.active:
                self.inputs[self.responses[rid]].state = 'generating'
            slot = (rid, event.get('output_index', 0))
            if iid:
                event['item_id'] = identity(iid)
                if slot not in self.outputs and len(self.outputs) >= LIMIT:
                    raise ValueError('Duplex output item limit reached')
                self.outputs[slot] = iid
            elif slot in self.outputs:
                iid = self.outputs[slot]
                event['item_id'] = iid
            if kind in AUDIO_EVENTS:
                if rid in self.cleared or rid != self.active:
                    return None, []
                identity(iid)
                rate = event.get('sample_rate_hz', self.playback[iid].rate if iid in self.playback else 24000)
                event['sample_rate_hz'] = rate
                if type(rate) is not int or not 8000 <= rate <= 96000:
                    raise ValueError('Invalid Duplex output sample rate')
                if iid not in self.playback:
                    if len(self.playback) >= LIMIT:
                        raise ValueError('Duplex playback item limit reached')
                    self.playback[iid] = Playback(rid, rate)
                    log.debug('Duplex first audio response=%s item=%s', trace_id(rid), trace_id(iid))
                audio = self.playback[iid]
                if audio.response != rid or audio.rate != rate:
                    raise ValueError('Invalid Duplex audio ownership')
                audio.samples += pcm_samples(event['delta'])
                self.progress = monotonic()
            return event, []
        return None, []
