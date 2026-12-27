"""Direct native Duplex calls. All state belongs to one authenticated socket."""

import base64
import binascii
import logging
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from time import monotonic
from uuid import uuid4

from open_webui.config import duplex_frame_ms, duplex_output_rate
from open_webui.routers.audio.duplex_audio import (
    PROVIDER_RATE,
    DuplexAudio,
    require_conversion,
    validate_provider_audio,
)
from open_webui.utils.json_codec import JSONCodec

log = logging.getLogger(__name__)
LIMIT = 4096
TICKS_PER_MS = 48
PROVIDER_TICKS = TICKS_PER_MS * 1000 // PROVIDER_RATE
INSTRUCTIONS = (
    'You are a conversational voice assistant. Answer the user directly in their language. '
    'Use natural spoken language and keep responses concise unless the user asks for more detail.'
)
TRANSCRIPTION = 'conversation.item.input_audio_transcription.'
ITEM_EVENTS = {'conversation.item.added', 'conversation.item.created', 'conversation.item.done'}
TEXT_EVENTS = {
    f'response.{name}.{suffix}'
    for name in ('text', 'output_text', 'audio_transcript', 'output_audio_transcript')
    for suffix in ('delta', 'done')
}
AUDIO_EVENTS = {'response.audio.delta', 'response.output_audio.delta'}
AUDIO_DONE = {'response.audio.done', 'response.output_audio.done'}
INTERRUPTED = {'cancelled', 'canceled', 'interrupted'}
OUTPUT_ITEMS = {'response.output_item.added', 'response.output_item.done'}
CONTENT_PARTS = {'response.content_part.added', 'response.content_part.done'}
OUTPUT_TERMINALS = (
    AUDIO_DONE
    | {'response.done', 'response.output_item.done', 'response.content_part.done', 'conversation.item.done'}
    | {kind for kind in TEXT_EVENTS if kind.endswith('.done')}
)
PUBLIC_PARTS = {None, 'text', 'output_text', 'audio', 'output_audio', 'audio_transcript', 'output_audio_transcript'}


def hidden(entry):
    # Live visibility is independent of generation progress and terminal status.
    if not isinstance(entry, dict):
        return False
    return any(
        isinstance(fields, dict)
        and (
            any(fields.get(flag) for flag in ('private', 'hidden', 'internal', 'draft'))
            or fields.get('visible') is False
            or fields.get('public') is False
            or fields.get('visibility') not in (None, 'public')
            or fields.get('status') == 'draft'
        )
        for fields in (entry, entry.get('meta'), entry.get('metadata'))
    )


def excluded_part(part):
    return isinstance(part, dict) and (hidden(part) or part.get('type') not in PUBLIC_PARTS)


@dataclass
class OutputVisibility:
    private: bool = False
    parts: set = field(default_factory=set)
    response_id: str | None = None
    output_index: int | None = None

    def collect(self, item, restricted=False):
        self.private |= restricted or hidden(item) or item.get('type') != 'message' or item.get('role') != 'assistant'
        if not self.private:
            for position, part in enumerate(item.get('content') or []):
                if excluded_part(part):
                    self.parts.add(part.get('content_index', position))

    def snapshot(self, item, restricted, iid):
        self.collect(item, restricted)
        return self.project(item, iid)

    def project(self, item, iid):
        result = {key: item[key] for key in ('type', 'role', 'response_id', 'output_index', 'status') if key in item}
        if iid is not None:
            result['id'] = iid
        result['content'] = []
        if self.private:
            result['hidden'] = True
            return result
        for position, part in enumerate(item.get('content') or []):
            if not isinstance(part, dict):
                result['content'].append({})
                continue
            index = part.get('content_index', position)
            if type(index) is not int or index < 0:
                raise ValueError('Invalid Duplex content index')
            if index in self.parts:
                result['content'].append({'hidden': True, 'content_index': index})
            else:
                result['content'].append(
                    {
                        k: part[k]
                        for k in ('type', 'content_index', 'text', 'transcript')
                        if isinstance(part.get(k), (str, int))
                    }
                )
        return result


def trace_id(value):
    # Provider-assigned IDs are opaque and can contain user-controlled data.
    return sha256(value.encode()).hexdigest()[:12]


def identity(value):
    if not isinstance(value, str) or not 0 < len(value) <= 256:
        raise ValueError('Missing or invalid Duplex item identity')
    return value


def output_identity(item, event=None, details=None):
    candidates = (item.get('id'), item.get('item_id'), (event or {}).get('item_id'), (details or {}).get('item_id'))
    ids = {identity(value) for value in candidates if value is not None}
    if len(ids) > 1:
        raise ValueError('Conflicting Duplex item identity')
    return next(iter(ids), None)


def decode_pcm(data):
    try:
        pcm = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise ValueError('Invalid Duplex PCM') from None
    if not pcm or len(pcm) % 2:
        raise ValueError('Invalid Duplex PCM')
    return pcm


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
    validate_provider_audio(session)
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
    provider_samples: int = 0
    delivered: int = 0
    finished: bool = False
    client_ms: int = 0
    provider_ms: int = 0
    confirmed: int = 0
    warned: bool = False
    padding: deque = field(default_factory=deque)
    skipped_ticks: int = 0
    discarded: bool = False
    incomplete: bool = False

    @property
    def client_limit(self):
        # Match the worklet consumer: only a fully rendered final item rounds up.
        return (self.delivered * 1000 + (self.rate - 1 if self.finished else 0)) // self.rate

    @property
    def settlement_ms(self):
        # After unsuccessful generation OpenRing reports only whole milliseconds.
        # The browser can still ACK the final fraction once its queue drains.
        if self.incomplete:
            return self.delivered * 1000 // self.rate
        return self.client_limit

    def record_output(self, stream, before):
        count = stream.delivered - before
        self.delivered += count
        # 48 kHz ticks represent both sample periods exactly. A drained part can
        # end inside its last output sample. Charge that excess only after the
        # client reaches this boundary, not against earlier or subsequent PCM.
        ticks = TICKS_PER_MS * 1000 // self.rate
        excess = stream.delivered * ticks - stream.received * PROVIDER_TICKS
        if count and excess > 0:
            self.padding.append((self.delivered, excess))

    def provider_progress(self):
        rendered = min(self.client_ms * (self.rate // 1000), self.delivered)
        while self.padding and self.padding[0][0] <= rendered:
            _, excess = self.padding.popleft()
            self.skipped_ticks += excess
        audible = rendered * (TICKS_PER_MS * 1000 // self.rate) - self.skipped_ticks
        # A temporary underrun proves only whole milliseconds. Revisit an early
        # ACK on response.done, but never round buffered or discarded audio up.
        complete = self.finished and not self.discarded and audible == self.provider_samples * PROVIDER_TICKS
        return (audible + (TICKS_PER_MS - 1 if complete else 0)) // TICKS_PER_MS


class DuplexSyncError(Exception):
    """Stop dispatch without tearing down the native conversation."""


class DuplexProtocol:
    def __init__(self, auth, input_frame_ms, output_rate):
        if type(auth.get('duplex_version')) is not int or auth['duplex_version'] != 1:
            raise ValueError('Update the frontend before using native Duplex calls.')
        self.call_id = identity(auth.get('call_id'))
        # Version 1 clients without this capability always capture fixed 200 ms frames.
        configurable = auth.get('duplex_input_framing', False)
        if type(configurable) is not bool:
            raise ValueError('Invalid Duplex input framing capability')
        try:
            configured_ms = duplex_frame_ms.validate_python(input_frame_ms)
        except ValueError:
            raise ValueError('Invalid Duplex microphone frame duration') from None
        self.input_frame_ms = configured_ms if configurable else 200
        try:
            self.output_rate = duplex_output_rate.validate_python(output_rate)
        except ValueError:
            raise ValueError('Invalid Duplex audio quality') from None
        # Legacy clients always construct a 24 kHz graph before authentication.
        rates = auth.get('duplex_output_rates_hz', [24000])
        if (
            not isinstance(rates, list)
            or not 1 <= len(rates) <= 2
            or any(type(rate) is not int or rate not in (16000, 24000) for rate in rates)
            or len(set(rates)) != len(rates)
        ):
            raise ValueError('Declare duplex_output_rates_hz as a nonempty list of supported rates: 16000, 24000.')
        if self.output_rate not in rates:
            alternative = 'Standard (16 kHz)' if self.output_rate == 24000 else 'High (24 kHz)'
            raise ValueError(
                f'This client does not support {self.output_rate} Hz Duplex playback. '
                f'Update the client or ask an administrator to select {alternative} audio quality.'
            )
        require_conversion(self.output_rate)
        self.streams = {}
        self.finished_parts = set()
        self.blocked = False
        self.session_id = None
        self.history = set()
        self.inputs = {}
        self.discarded = set()
        self.transcribed = set()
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
        self.visibility = {}
        self.pending_snapshots = deque()
        self.snapshot_bytes = 0
        self.provider_events = {}
        self.private_responses = set()
        self.last_response = None

    @property
    def audio_config(self):
        return {
            'input_frame_ms': self.input_frame_ms,
            'input_sample_rate_hz': 16000,
            'output_sample_rate_hz': self.output_rate,
        }

    async def open(self, upstream, ws, config, voice):
        settings = session_config(config, voice)
        update = {'type': 'session.update', 'session': settings}
        # Native servers may wait for a model-bearing update before opening.
        # Reapplying it to the same socket also works with eager session.created.
        await upstream.send_json(update)
        created = await upstream.receive_json()
        if created.get('type') != 'session.created':
            raise ValueError('Provider did not open a native Duplex session. Check the endpoint and model.')
        session = created.get('session', {})
        validate_provider_audio(session)
        self.session_id = identity(session.get('id') or created.get('session_id'))
        # Some creation snapshots only contain an ID. The two native policies
        # must then be positively confirmed by session.updated before capture.
        if session.get('duplex') is False or session.get('session_mode') == 'turn':
            raise ValueError('Provider does not support native Duplex calls.')
        await upstream.send_json(update)
        updated = await upstream.receive_json()
        if updated.get('type') != 'session.updated':
            raise ValueError('Provider rejected native Duplex configuration. Check voice and transcription settings.')
        self.settings = settings
        self.confirm(updated)
        await self.import_history(upstream, ws)
        log.info('Realtime Duplex enabled: session=%s', trace_id(self.session_id))

    async def import_history(self, upstream, ws):
        await ws.send_json({'type': 'bridge.duplex.history', 'call_id': self.call_id, **self.audio_config})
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
        session = event.get('session', {})
        verify_session(session, self.settings)
        if (
            session.get('id', self.session_id) != self.session_id
            or session.get('duplex') is False
            or session.get('session_mode') == 'turn'
        ):
            raise ValueError('Unexpected Duplex session change')

    def operation(self, kind, **fields):
        event_id = uuid4().hex
        self.operations[event_id] = (kind, fields.get('response_id'), fields.get('item_id'), fields.get('played_ms'))
        if len(self.operations) > 1024:
            self.operations.pop(next(iter(self.operations)))
        return {'type': kind, 'event_id': event_id, **fields}

    def playback_ack(self, iid, audio):
        progress = audio.provider_progress()
        if progress <= audio.provider_ms:
            return []
        audio.provider_ms = progress
        return [
            self.operation(
                'playback.ack', response_id=audio.response, item_id=iid, played_ms=progress, committed_ms=progress
            )
        ]

    def command(self, event):
        kind = event.get('type')
        if kind == 'input_audio_buffer.append' and set(event) == {'type', 'audio'}:
            # Clock only validated frames, never browser timestamps or mute gaps.
            samples = len(decode_pcm(event['audio'])) // 2
            if samples != self.input_frame_ms * 16:
                raise ValueError(f'Expected a {self.input_frame_ms} ms Duplex microphone frame')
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
        if kind == 'playback.ack' and set(event) == {'type', 'response_id', 'item_id', 'played_ms', 'committed_ms'}:
            iid = identity(event['item_id'])
            audio = self.playback.get(iid)
            played = event['played_ms']
            if (
                not audio
                or audio.response != event['response_id']
                or type(played) is not int
                or type(event['committed_ms']) is not int
                or event['committed_ms'] != played
                or not audio.client_ms <= played <= audio.client_limit
            ):
                raise ValueError('Invalid Duplex playback progress')
            if played == audio.client_ms:
                return []
            audio.client_ms = played
            self.progress = monotonic()
            return self.playback_ack(iid, audio)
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
        self.finish_audio(response, discard=True)
        return self.operation(kind, response_id=response)

    def playing(self):
        return {
            audio.response
            for audio in self.playback.values()
            if audio.response not in self.cleared and audio.client_ms < audio.settlement_ms
        }

    def pump(self):
        if self.blocked:
            return None
        now = monotonic()
        if self.deadline and now >= self.deadline:
            if self.busy:
                raise DuplexSyncError('Duplex provider remained busy without confirming progress.')
            raise ValueError('Duplex provider did not confirm response availability. Start a new call.')
        if self.creating or self.active or not self.pending:
            return None
        # A stopped, explicitly rejected request has no generation to cancel.
        if self.inputs[self.pending[0]].cancel and self.inputs[self.pending[0]].attempts:
            self.inputs[self.pending.popleft()].state = 'cancelled'
            if not self.pending:
                return None
        selected = self.pending[0]
        turn = self.inputs[selected]
        if self.playing() or self.busy:
            if turn.state != 'waiting':
                log.debug('Duplex waiting for provider playback order=%d', turn.order)
            turn.state = 'waiting'
            if not self.busy and now - (self.progress or now) > 30:
                raise ValueError('Duplex playback progress stalled.')
            return None
        self.creating = selected
        turn.request = uuid4().hex
        turn.attempts += 1
        turn.state = 'submitted'
        self.deadline = now + 15
        log.debug('Duplex request order=%d event=%s', turn.order, turn.request)
        return {
            'type': 'response.create',
            'event_id': turn.request,
            'response': {'metadata': {'input_item_id': selected}},
        }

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
        if item_id in self.history:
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
        if iid in self.discarded:
            return
        indices = {i for i, part in enumerate(item.get('content') or []) if part.get('type') == 'input_audio'}
        if not indices:
            return
        if iid not in self.audio_parts and len(self.audio_parts) >= LIMIT:
            raise ValueError('Duplex input item limit reached')
        if iid in self.transcribed and indices != self.audio_parts[iid]:
            raise ValueError('Duplex provider changed finalized audio parts.')
        self.audio_parts[iid] = indices
        self.predecessors[iid] = event.get('previous_item_id')

    def transcription(self, event, iid):
        kind = event['type']
        if iid in self.discarded or iid in self.transcribed:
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
        # snapshot declares more, wait for every part before finalizing the bubble.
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
        del self.final_parts[iid]
        self.transcribed.add(iid)
        return {
            'type': TRANSCRIPTION + ('failed' if failed else 'completed'),
            'item_id': iid,
            'transcript': text,
            'complete': all(bool(part and part.strip()) for part in parts.values()),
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

    def output_visibility(self, rid, index, iid):
        # A provisional output slot and a later ID-only conversation snapshot
        # must share revocations, even after response.done.
        state = self.visibility.get(iid)
        if state:
            if rid and state.response_id and rid != state.response_id:
                raise ValueError('Conflicting Duplex response ownership')
            if index is not None and state.output_index is not None and index != state.output_index:
                raise ValueError('Conflicting Duplex output index')
            rid = rid or state.response_id
            if index is None:
                index = state.output_index
        if rid is not None:
            identity(rid)
        slot = (rid, index)
        if index is not None and (type(index) is not int or index < 0):
            raise ValueError('Invalid Duplex output index')
        if rid and index is not None and iid:
            if self.outputs.get(slot, iid) != iid:
                raise ValueError('Conflicting Duplex output identity')
            if slot not in self.outputs and len(self.outputs) >= LIMIT:
                raise ValueError('Duplex output item limit reached')
            self.outputs[slot] = identity(iid)
        if not state and rid and index is not None:
            state = self.visibility.get(slot)
        if state is None:
            state = OutputVisibility()
        if rid:
            state.response_id = rid
            state.private |= rid in self.private_responses
        if index is not None:
            state.output_index = index
        if rid and index is not None:
            previous = self.visibility.get(slot)
            if previous and previous is not state:
                state.private |= previous.private
                state.parts.update(previous.parts)
            self.visibility[slot] = state
        if iid:
            self.visibility[identity(iid)] = state
        if len(self.visibility) > 3 * LIMIT:
            raise ValueError('Duplex output item limit reached')
        return state

    def response_output(self, response):
        rid = response['id']
        entries = []
        # A later explicit binding takes precedence over an earlier array position.
        for output in response.get('output') or []:
            if output.get('response_id') not in (None, rid):
                raise ValueError('Conflicting Duplex response ownership')
            output_id = output_identity(output)
            index = output.get('output_index')
            if output_id and index is not None:
                self.output_visibility(rid, index, output_id)
            entries.append((output, output_id))

        slots = []
        for position, (output, output_id) in enumerate(entries):
            known = self.visibility.get(output_id)
            index = output.get('output_index')
            if index is None:
                index = known.output_index if known and known.output_index is not None else position
            output_id = output_id or self.outputs.get((rid, index))
            state = self.output_visibility(rid, index, output_id)
            state.collect(output)
            slots.append((output, index))

        # A duplicate slot may revoke an earlier entry or replace its provisional state.
        snapshots = []
        for output, index in slots:
            slot = (rid, index)
            snapshot = self.visibility[slot].project(output, self.outputs.get(slot))
            snapshot['output_index'] = index
            snapshots.append(snapshot)
        return snapshots

    def reconcile_snapshots(self):
        # A later slot binding may carry stricter visibility than the original
        # ID-only snapshot. Reproject against the merged state before release.
        ready = []
        for _ in range(len(self.pending_snapshots)):
            size, key, event = self.pending_snapshots.popleft()
            state = self.visibility[key]
            if state.response_id not in self.responses or state.output_index is None:
                self.pending_snapshots.append((size, key, event))
                continue
            self.snapshot_bytes -= size
            event['response_id'] = state.response_id
            event['output_index'] = state.output_index
            iid = self.outputs.get((state.response_id, state.output_index))
            if iid:
                event['item_id'] = iid
            event['item'] = state.snapshot(event['item'], state.response_id in self.private_responses, iid)
            ready.append(event)
        return ready

    def finish_audio(self, rid, iid=None, content=None, *, discard=False):
        tails = []
        for key in list(self.streams):
            response, item, index = key
            if response != rid or (iid is not None and item != iid) or (content is not None and index != content):
                continue
            stream = self.streams.pop(key)
            audio = self.playback[item]
            state = self.visibility.get(item)
            if discard or rid in self.private_responses or (state and (state.private or index in state.parts)):
                audio.discarded = True
            else:
                before = stream.delivered
                tail = stream.drain()
                if tail:
                    audio.record_output(stream, before)
                    tails.append(tail)
        return tails

    def observe(self, event):
        """Deliver filter tails before their terminal event, never on a clear."""
        # Error and playback receipts may echo a client operation ID.
        provider_kind = event.get('type')
        event_id = None if provider_kind in ('error', 'playback.acknowledged') else event.get('event_id')
        if event_id is not None:
            identity(event_id)
            # A terminal sharing its last delta's ID must still close the stream.
            # Only the first occurrence can carry that ID to deduplicating clients.
            phase = provider_kind if provider_kind in OUTPUT_TERMINALS else None
            seen = self.provider_events.setdefault(event_id, set())
            if phase in seen:
                return self.reconcile_snapshots(), []
            if seen:
                event_id = None
                event = {**event, 'event_id': None}
            seen.add(phase)
            if len(self.provider_events) > LIMIT:
                self.provider_events.pop(next(iter(self.provider_events)))
        revocations = []
        forwarded, commands = self._observe(event, revocations)
        ready = self.reconcile_snapshots() if self.pending_snapshots else []
        ready.extend(revocations)
        if not forwarded:
            return ready, commands
        # Only the provider event owns this ID, never a generated drain tail.
        if event_id is not None and forwarded['type'] == provider_kind:
            forwarded['event_id'] = event_id
        kind = forwarded['type']
        if kind == 'response.created':
            return [forwarded, *ready], commands
        tails = []
        if kind == 'output_audio_buffer.cleared':
            self.finish_audio(forwarded['response_id'], discard=True)
        elif kind == 'response.done':
            response = forwarded['response']
            rid = response['id']
            discard = rid in self.cleared or response['status'] != 'completed'
            tails = self.finish_audio(rid, discard=discard)
            for iid, audio in self.playback.items():
                if audio.response == rid:
                    audio.finished = rid not in self.cleared
                    audio.incomplete = response['status'] in ('failed', 'incomplete')
                    audio.discarded |= discard
                    if not discard:
                        commands.extend(self.playback_ack(iid, audio))
            # _observe retired this response; subsequent deltas fail the active ID check.
            self.finished_parts.clear()
        elif kind in AUDIO_DONE or kind == 'response.output_item.done':
            rid = forwarded['response_id']
            iid = forwarded.get('item_id')
            if rid == self.active and rid not in self.cleared:
                content = forwarded.get('content_index', 0) if kind in AUDIO_DONE else None
                # Slots survive ID promotion. None closes all parts of this slot.
                key = (rid, forwarded['output_index'], content)
                if key not in self.finished_parts:
                    if len(self.finished_parts) >= LIMIT:
                        raise ValueError('Duplex audio part limit reached')
                    self.finished_parts.add(key)
                    # No stream exists without an ID; passing None would drain sibling slots.
                    if iid:
                        status = (forwarded.get('item') or {}).get('status', forwarded.get('status'))
                        tails = self.finish_audio(rid, iid, content, discard=status in INTERRUPTED)
        return [*ready, *tails, forwarded], commands

    def _observe(self, event, revocations):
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
        if item.get('id') and item['id'] != iid:
            raise ValueError('Conflicting Duplex item identity')
        if (
            kind in ITEM_EVENTS | OUTPUT_ITEMS | CONTENT_PARTS | TEXT_EVENTS | AUDIO_EVENTS | AUDIO_DONE
            and item.get('role') != 'user'
        ):
            iid = output_identity(item, event, details)
            for key in ('response_id', 'output_index'):
                values = {source[key] for source in (event, item, details) if source.get(key) is not None}
                if len(values) > 1:
                    raise ValueError('Conflicting Duplex output ownership')
        if iid in self.history:
            return None, []
        if kind in ITEM_EVENTS:
            # Only a microphone commit creates a user turn, never a provider text snapshot.
            if item.get('role') == 'user':
                self.input_snapshot(event, item)
            if item.get('role') != 'assistant' or item.get('type') != 'message':
                return None, []
            rid = event.get('response_id') or item.get('response_id') or details.get('response_id')
            index = event.get('output_index', item.get('output_index', details.get('output_index')))
            if not iid and rid and index is not None:
                iid = self.outputs.get((rid, index))
            if not iid and (not rid or index is None):
                return None, []
            state = self.output_visibility(rid, index, iid)
            snapshot = state.snapshot(item, hidden(event) or hidden(details), iid)
            outgoing = {'type': kind, 'item': snapshot}
            if iid:
                outgoing['item_id'] = iid
            if 'previous_item_id' in event:
                outgoing['previous_item_id'] = event['previous_item_id']
            if state.response_id not in self.responses or state.output_index is None:
                if event.get('event_id') is not None:
                    outgoing['event_id'] = event['event_id']
                size = len(JSONCodec.dumps(outgoing))
                self.pending_snapshots.append((size, iid or (rid, index), outgoing))
                self.snapshot_bytes += size
                # Evict only payloads. Visibility exclusions survive eviction.
                while len(self.pending_snapshots) > 128 or self.snapshot_bytes > 512 * 1024:
                    self.snapshot_bytes -= self.pending_snapshots.popleft()[0]
                return None, []
            outgoing['response_id'] = state.response_id
            outgoing['output_index'] = state.output_index
            return outgoing, []
        if kind.startswith(TRANSCRIPTION):
            return self.transcription(event, iid), []
        rid = event.get('response_id') or details.get('response_id')
        if kind == 'playback.acknowledged':
            audio = self.playback.get(iid)
            if audio and (not rid or audio.response == rid):
                progress = details.get(
                    'committed_ms', event.get('committed_ms', details.get('played_ms', event.get('played_ms')))
                )
                if type(progress) is int and audio.confirmed < progress <= audio.provider_ms:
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
            created, commands = self.accepted(event['response'])
            if created and (hidden(event) or hidden(details) or hidden(event['response'])):
                self.private_responses.add(created['response']['id'])
                created['response']['hidden'] = True
            if created and event['response'].get('output'):
                created['response']['output'] = self.response_output(event['response'])
            return created, commands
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
            if hidden(event) or hidden(details) or hidden(response):
                self.private_responses.add(rid)
            terminal = {'id': rid, 'status': status, 'output': []}
            if rid in self.private_responses:
                terminal['hidden'] = True
                for state in self.visibility.values():
                    if state.response_id == rid:
                        state.private = True
            terminal['output'] = self.response_output(response)
            return {'type': kind, 'response': terminal}, []
        if kind in AUDIO_EVENTS | AUDIO_DONE | TEXT_EVENTS | OUTPUT_ITEMS | CONTENT_PARTS:
            known = self.visibility.get(iid)
            rid = rid or item.get('response_id') or (known and known.response_id)
            if rid not in self.responses:
                raise ValueError('Unknown Duplex response')
            event_part = event.get('part')
            if event_part is None:
                event_part = event.get('content_part', {})
            if not isinstance(event_part, dict):
                raise ValueError('Invalid Duplex content part')
            index = event.get('content_index', event_part.get('content_index', 0))
            if event_part.get('content_index', index) != index:
                raise ValueError('Conflicting Duplex content index')
            if type(index) is not int or index < 0:
                raise ValueError('Invalid Duplex content index')
            if rid == self.active:
                self.inputs[self.responses[rid]].state = 'generating'
            output_index = event.get('output_index', item.get('output_index', details.get('output_index')))
            if output_index is None:
                output_index = known.output_index if known and known.output_index is not None else 0
            if type(output_index) is not int or output_index < 0:
                raise ValueError('Invalid Duplex output index')
            slot = (rid, output_index)
            if not iid and slot in self.outputs:
                iid = self.outputs[slot]
            state = self.output_visibility(rid, output_index, iid)
            restricted = hidden(event) or hidden(details)
            header = {'type': kind, 'response_id': rid, 'output_index': output_index}
            if iid:
                header['item_id'] = iid
            if kind in OUTPUT_ITEMS:
                header['item'] = state.snapshot(item, restricted, iid)
                return header, []
            if hidden(item):
                state.private = True
            if restricted or any(excluded_part(event.get(key)) for key in ('part', 'content_part', 'content', 'delta')):
                state.parts.add(index)
            for position, sibling in enumerate(item.get('content') or []):
                if not excluded_part(sibling):
                    continue
                sibling_index = sibling.get('content_index', position)
                if type(sibling_index) is not int or sibling_index < 0:
                    raise ValueError('Invalid Duplex content index')
                if sibling_index not in state.parts and sibling_index != index and not state.private:
                    # Retract the sibling separately, even if conversion buffers the current PCM.
                    revocations.append(
                        {**header, 'type': 'response.output_text.done', 'content_index': sibling_index, 'hidden': True}
                    )
                state.parts.add(sibling_index)
            header['content_index'] = index
            # Stop clears output before the provider retires the active response.
            stale_text = kind in TEXT_EVENTS and kind.endswith('.delta') and (rid != self.active or rid in self.cleared)
            if state.private or index in state.parts:
                # The client needs the index to retract a preview. No private
                # PCM may enter the converter or the playback counters.
                if kind in AUDIO_EVENTS:
                    header['type'] = kind.removesuffix('delta') + 'done'
                elif kind in CONTENT_PARTS or stale_text:
                    header['type'] = 'response.output_text.done'
                if state.private:
                    header['item'] = {'type': 'message', 'role': 'assistant', 'hidden': True}
                    if iid:
                        header['item']['id'] = iid
                return {**header, 'hidden': True}, []
            if kind in CONTENT_PARTS:
                header['part'] = {
                    key: event_part[key]
                    for key in ('type', 'text', 'transcript')
                    if isinstance(event_part.get(key), str)
                }
                return header, []
            if kind in TEXT_EVENTS:
                # Late finals and revocations remain authoritative, not incremental text.
                if stale_text:
                    return None, []
                for key in ('delta', 'text', 'transcript'):
                    if isinstance(event.get(key), str):
                        header[key] = event[key]
                return header, []
            if kind in AUDIO_EVENTS and (
                rid in self.cleared
                or rid != self.active
                or (rid, output_index, index) in self.finished_parts
                or (rid, output_index, None) in self.finished_parts
            ):
                return None, []
            event = validate_provider_audio(event, client_rate=self.output_rate)
            event = {
                **header,
                **{k: event[k] for k in ('sample_rate_hz', 'sample_rate', 'rate', 'delta', 'status') if k in event},
            }
            if kind in AUDIO_EVENTS:
                identity(iid)
                key = (rid, iid, index)
                pcm = decode_pcm(event['delta'])
                if iid not in self.playback:
                    if len(self.playback) >= LIMIT:
                        raise ValueError('Duplex playback item limit reached')
                    self.playback[iid] = Playback(rid, self.output_rate)
                    log.debug('Duplex first audio response=%s item=%s', trace_id(rid), trace_id(iid))
                audio = self.playback[iid]
                if audio.response != rid:
                    raise ValueError('Invalid Duplex audio ownership')
                if key not in self.streams:
                    if len(self.streams) >= 128:
                        raise ValueError('Duplex audio stream limit reached')
                    self.streams[key] = DuplexAudio(event, self.output_rate)
                stream = self.streams[key]
                audio.provider_samples += len(pcm) // 2
                before = stream.delivered
                outgoing = stream.append(event, pcm)
                audio.record_output(stream, before)
                self.progress = monotonic()
                return outgoing, []
            return event, []
        return None, []
