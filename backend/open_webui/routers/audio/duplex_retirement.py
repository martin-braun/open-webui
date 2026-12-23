"""Position-preserving retirement for targeted Duplex requests only."""

import logging
from dataclasses import dataclass
from time import monotonic
from uuid import UUID, uuid4

log = logging.getLogger(__name__)
ITEM_EVENTS = {'conversation.item.added', 'conversation.item.created', 'conversation.item.done'}


class DuplexSyncError(Exception):
    """Stop dispatch without tearing down the native conversation."""


@dataclass
class Recording:
    order: int
    transcript: str | None = None
    saved_id: str | None = None
    unavailable: bool = False
    retired: bool = False


class DuplexRetirement:
    def __init__(self, count, call_id):
        self.count = count
        self.call_id = call_id
        self.recordings = {}
        self.messages = {}
        self.replacements = set()
        self.target = None
        self.replacement = None
        self.operation_id = None
        self.deadline = None

    def commit(self, item_id, order):
        self.recordings[item_id] = Recording(order)

    def transcription(self, item_id, text):
        recording = self.recordings[item_id]
        if not recording.retired:
            recording.transcript = text
            recording.unavailable = not text

    def saved(self, event):
        if set(event) != {'type', 'call_id', 'item_id', 'message_id', 'transcript'} or event['call_id'] != self.call_id:
            raise ValueError('Invalid Duplex speech coverage')
        item_id, message_id = event['item_id'], event['message_id']
        recording = self.recordings.get(item_id)
        if recording and recording.retired:
            return
        try:
            if not isinstance(message_id, str) or str(UUID(message_id)) != message_id:
                raise ValueError
        except ValueError:
            raise ValueError('Invalid Duplex message UUID') from None
        if (
            not recording
            or not recording.transcript
            or recording.transcript != event['transcript']
            or recording.saved_id not in {None, message_id}
            or self.messages.get(message_id, item_id) != item_id
        ):
            raise ValueError('Invalid Duplex saved transcript identity')
        recording.saved_id = message_id
        self.messages[message_id] = item_id

    def check_timeout(self):
        if self.deadline and monotonic() >= self.deadline:
            raise DuplexSyncError(
                'Duplex audio retirement timed out waiting for saved speech or provider confirmation.'
            )

    def prepare(self, selected):
        """Called only for the FIFO head, with no outstanding creation or generation.

        Targeted provider prompts end at selected, not the latest received commit.
        Newer pending requests cannot need an older window than this one.
        """
        if self.operation_id:
            return False, None
        first = self.recordings[selected].order - self.count + 1
        for item_id, recording in self.recordings.items():
            if recording.order >= first or recording.retired:
                continue
            if recording.unavailable:
                raise DuplexSyncError('Cannot safely retire an older Duplex recording without a complete transcript.')
            if not recording.saved_id:
                if not self.deadline:
                    log.debug('Duplex waiting for saved speech order=%d', recording.order)
                    self.deadline = monotonic() + 30
                return False, None
            self.target = item_id
            self.replacement = f'owui_text_{uuid4().hex}'
            self.replacements.add(self.replacement)
            self.operation_id = uuid4().hex
            self.deadline = monotonic() + 15
            log.debug('Duplex replacing audio order=%d event=%s', recording.order, self.operation_id)
            return False, {
                'type': 'conversation.item.create',
                'event_id': self.operation_id,
                'previous_item_id': item_id,
                'item': {
                    'id': self.replacement,
                    'role': 'user',
                    'type': 'message',
                    'content': [{'type': 'input_text', 'text': recording.transcript}],
                },
            }
        self.deadline = None
        return True, None

    def observe(self, event):
        kind = event['type']
        item = event.get('item') or {}
        item_id = item.get('id') or event.get('item_id')
        if kind in ITEM_EVENTS and item_id in self.replacements:
            if item_id != self.replacement:
                return None
            previous = event.get('previous_item_id', item.get('previous_item_id', ...))
            if previous is not ... and previous != self.target:
                raise DuplexSyncError('Duplex provider inserted replacement speech in the wrong position.')
            if previous is ... or not item.get('content'):
                return None
            content = item['content']
            if (
                item.get('type') != 'message'
                or item.get('role') != 'user'
                or len(content) != 1
                or content[0].get('type') != 'input_text'
                or content[0].get('text') != self.recordings[self.target].transcript
            ):
                raise DuplexSyncError('Duplex provider did not preserve the complete transcript.')
            self.replacement = None
            self.operation_id = uuid4().hex
            self.deadline = monotonic() + 15
            return {'type': 'conversation.item.delete', 'event_id': self.operation_id, 'item_id': self.target}
        if kind == 'conversation.item.deleted' and item_id == self.target and self.target and not self.replacement:
            recording = self.recordings[item_id]
            recording.retired = True
            recording.transcript = None
            log.debug('Duplex retired audio order=%d', recording.order)
            self.target = self.operation_id = self.deadline = None
        return None
