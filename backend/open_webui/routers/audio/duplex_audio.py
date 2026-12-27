"""One continuous provider PCM stream, owned by a single Duplex content part."""

import base64
import sys
from array import array
from copy import deepcopy

try:
    from av import AudioFrame, AudioResampler
except ImportError:
    # Slim deliberately omits local media conversion. Keep Turn and High available.
    AudioResampler = None

PROVIDER_RATE = 24000
PCM_FORMATS = {'pcm', 'pcm16', 'pcm16le', 'pcm16_le', 'pcm_s16le', 's16le', 'audio/pcm', 'audio/pcm16', 'audio/pcm16le'}
RATE_FIELDS = ('rate', 'sample_rate', 'sample_rate_hz', 'rate_hz')
FORMAT_FIELDS = ('format', 'encoding', 'codec')


def check_encoding(value):
    if not isinstance(value, str) or value.lower() not in PCM_FORMATS:
        raise ValueError('Duplex provider must use signed PCM16 little-endian audio.')


def check_audio_fields(fields, expected, prefixes, *, format_object=False, output_rates=None):
    if not isinstance(fields, dict):
        raise ValueError('Invalid Duplex audio metadata')
    # Check every supplied alias. Native Duplex can omit the entire declaration;
    # neither a default nor a compatible sibling may mask a conflicting field.
    for prefix in prefixes:
        for name in RATE_FIELDS:
            key = prefix + name
            if key in fields:
                if type(fields[key]) is not int or fields[key] != expected:
                    raise ValueError(f'Duplex provider must use {expected} Hz audio.')
                if output_rates is not None:
                    output_rates.append((fields, key))
        for name, required in (('channels', 1), ('num_channels', 1), ('bits_per_sample', 16)):
            key = prefix + name
            if key in fields and (type(fields[key]) is not int or fields[key] != required):
                raise ValueError('Duplex provider must use mono PCM16 audio.')
        for name in FORMAT_FIELDS:
            key = prefix + name
            if key not in fields:
                continue
            value = fields[key]
            if name == 'format' and isinstance(value, dict) and not format_object:
                if not any(k in value for k in ('type', *FORMAT_FIELDS, *RATE_FIELDS)):
                    raise ValueError('Invalid Duplex audio format')
                check_audio_fields(value, expected, ('',), format_object=True, output_rates=output_rates)
            else:
                check_encoding(value)
    if format_object and 'type' in fields:
        check_encoding(fields['type'])


def validate_provider_audio(data, *, client_rate=None):
    """Check session declarations or return a separate downstream assistant event."""
    if not isinstance(data, dict):
        raise ValueError('Invalid Duplex audio declaration')
    if client_rate is not None:
        # Nested format objects must not alias provider metadata. The base64
        # payload is an immutable string, so deepcopy does not copy its bytes.
        data = deepcopy(data)
    else:
        # Bare sample rates describe microphone defaults on sessions, but
        # assistant output on audio events.
        defaults = {key: data[key] for key in ('sample_rate_hz', 'sample_rate') if key in data}
        check_audio_fields(defaults, 16000, ('',))
        # Native session defaults use response_format only as a fallback.
        # With an explicit wire format it can describe internal serialization.
        if 'output_audio_format' not in data and 'response_format' in data:
            check_audio_fields({'format': data['response_format']}, PROVIDER_RATE, ('',))
    audio = data.get('audio', {})
    if not isinstance(audio, dict):
        raise ValueError('Invalid Duplex audio declaration')
    output_rates = []
    for direction, rate in (('input', 16000), ('output', PROVIDER_RATE)):
        downstream = output_rates if direction == 'output' else None
        prefixes = (direction + '_', direction + '_audio_')
        if direction == 'output' and client_rate is not None:
            prefixes += ('', 'audio_')
        check_audio_fields(data, rate, prefixes, output_rates=downstream)
        check_audio_fields(audio.get(direction, {}), rate, ('', 'audio_'), output_rates=downstream)
    if client_rate is not None:
        check_audio_fields(audio, PROVIDER_RATE, ('',), output_rates=output_rates)
        for fields, key in output_rates:
            fields[key] = client_rate
    return data


def require_conversion(rate):
    if rate != PROVIDER_RATE and AudioResampler is None:
        raise ValueError('Standard Duplex playback requires PyAV. Use the full backend or select High quality.')


def native_pcm(data: bytes) -> bytes:
    # libswresample's s16 is native-endian; both wire protocols are little-endian.
    if sys.byteorder == 'little':
        return data
    samples = array('h', data)
    samples.byteswap()
    return samples.tobytes()


class DuplexAudio:
    def __init__(self, event, rate):
        self.rate = rate
        self.header = {
            key: event[key]
            for key in ('type', 'response_id', 'item_id', 'output_index', 'content_index')
            if key in event
        }
        self.converter = None if rate == PROVIDER_RATE else AudioResampler(format='s16', layout='mono', rate=rate)
        self.received = 0
        self.delivered = 0

    def append(self, event, pcm):
        count = len(pcm) // 2
        self.received += count
        if self.converter is None:
            self.delivered += count
            return {**event, 'sample_rate_hz': self.rate}
        frame = AudioFrame(format='s16', layout='mono', samples=count)
        frame.sample_rate = PROVIDER_RATE
        frame.planes[0].update(native_pcm(pcm))
        return self._convert(frame, event)

    def drain(self):
        if self.converter is not None:
            return self._convert(None, self.header)

    def _convert(self, frame, event):
        # PyAV planes can have alignment padding after the actual samples.
        pcm = b''.join(bytes(out.planes[0])[: out.samples * 2] for out in self.converter.resample(frame))
        if not pcm:
            return None
        self.delivered += len(pcm) // 2
        return {**event, 'sample_rate_hz': self.rate, 'delta': base64.b64encode(native_pcm(pcm)).decode('ascii')}
