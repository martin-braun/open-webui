import type { DuplexHistory } from './duplex-history';

type Playback = {
	response: string;
	rate: number;
	phase: number;
	source: number;
	queued: number;
	rendered: number;
	ack: number;
};

export class DuplexCall {
	private playback = new Map<string, Playback>();
	private interrupted = new Set<string>();
	private requests = new Set<string>();
	private cancelled = new Set<string>();
	private responses = new Map<string, string>();
	private active = '';
	private speech = '';

	constructor(
		private history: DuplexHistory,
		private port: MessagePort,
		private send: (event: any) => void,
		private error: (message: string) => void
	) {}

	get speaking() {
		return (
			!!(this.active && !this.interrupted.has(this.active)) ||
			this.requests.size > 0 ||
			[...this.playback.values()].some(
				(item) => item.rendered < item.queued && !this.interrupted.has(item.response)
			)
		);
	}

	get userSpeaking() {
		return !!this.speech;
	}

	clearSpeech() {
		this.speech = '';
	}

	clearRequests() {
		this.requests.clear();
	}

	private audio(event: any) {
		const { response_id, item_id, content_index = 0, sample_rate_hz = 24000 } = event;
		if (this.interrupted.has(response_id)) return;
		const bytes = Uint8Array.from(atob(event.delta), (char) => char.charCodeAt(0));
		const view = new DataView(bytes.buffer);
		let item = this.playback.get(item_id);
		if (!item) {
			item = {
				response: response_id,
				rate: sample_rate_hz,
				phase: 0,
				source: 0,
				queued: 0,
				rendered: 0,
				ack: 0
			};
			this.playback.set(item_id, item);
		}
		// Walk only this buffer. The remainder is the distance to the next
		// output sample, in 1/24000ths of a source sample, always in [0, rate).
		const length = bytes.length / 2;
		const samples = new Float32Array(Math.ceil((length * 24000) / item.rate));
		let count = 0;
		for (let index = 0; index < length; index++) {
			while (item.phase < 24000) {
				samples[count++] = view.getInt16(index * 2, true) / 32768;
				item.phase += item.rate;
			}
			item.phase -= 24000;
		}
		item.source += length;
		item.queued += count;
		let buffered = 0;
		for (const audio of this.playback.values()) buffered += audio.queued - audio.rendered;
		if (buffered > 24000 * 300) throw new Error('Duplex playback queue full');
		if (count) {
			this.port.postMessage(
				{ type: 'audio', response_id, item_id, content_index, samples: samples.subarray(0, count) },
				[samples.buffer]
			);
		}
	}

	private acknowledge(id: string, item: Playback, force: boolean) {
		// A temporary underrun can be followed by more deltas. Only round up
		// the last fractional millisecond once generation and playback both end.
		const finished = item.rendered === item.queued && this.active !== item.response &&
			!this.interrupted.has(item.response);
		const ms = finished
			? Math.ceil((item.source * 1000) / item.rate)
			: Math.min(Math.floor(item.rendered / 24), Math.floor((item.source * 1000) / item.rate));
		if (ms <= item.ack || (!force && ms - item.ack < 100)) return;
		item.ack = ms;
		this.send({
			type: 'playback.ack',
			response_id: item.response,
			item_id: id,
			played_ms: ms,
			committed_ms: ms
		});
	}

	progress(data: any) {
		for (const part of data.progress) {
			const item = this.playback.get(part.item_id);
			if (item && item.response === part.response_id) item.rendered += part.count;
		}
		for (const [id, item] of this.playback) {
			const drained = item.rendered === item.queued;
			this.acknowledge(id, item, drained || data.force);
			if ((drained && this.active !== item.response) || data.cleared === item.response)
				this.playback.delete(id);
		}
	}

	private interrupt(rid: string) {
		if (!this.responses.has(rid) || this.interrupted.has(rid)) return;
		this.interrupted.add(rid);
		this.history.interrupt(rid);
		this.port.postMessage({ type: 'clear', response_id: rid });
	}

	stop() {
		const targets = new Set<string>();
		for (const item of this.playback.values()) {
			if (item.rendered < item.queued) targets.add(item.response);
		}
		if (this.active) targets.add(this.active);
		const inputs = new Set(this.requests);
		for (const rid of targets) {
			const input = this.responses.get(rid);
			if (input && !this.interrupted.has(rid)) inputs.add(input);
			this.interrupt(rid);
		}
		for (const input_item_id of inputs) {
			this.requests.delete(input_item_id);
			this.cancelled.add(input_item_id);
			this.send({ type: 'bridge.duplex.stop', input_item_id });
		}
	}

	event(event: any) {
		const type = event.type;
		if (type === 'input_audio_buffer.speech_started') {
			this.speech = event.item_id || 'speech';
		} else if (type === 'input_audio_buffer.speech_stopped' || type === 'input_audio_buffer.cleared') {
			if (!event.item_id || event.item_id === this.speech) this.clearSpeech();
		} else if (type === 'input_audio_buffer.committed') {
			if (event.item_id === this.speech) this.clearSpeech();
			this.history.commit(event);
		} else if (type.startsWith('conversation.item.input_audio_transcription.')) {
			this.history.transcription(event);
		} else if (type === 'bridge.duplex.request') {
			if (!this.cancelled.has(event.input_item_id)) this.requests.add(event.input_item_id);
		} else if (type === 'response.created') {
			this.active = event.response.id;
			const input = event.response.metadata.input_item_id;
			this.responses.set(this.active, input);
			this.requests.delete(input);
			this.history.created(event.response);
			if (this.cancelled.has(input)) this.interrupt(this.active);
		} else if (type === 'output_audio_buffer.cleared') {
			this.interrupt(event.response_id);
		} else if (type === 'response.done') {
			const { id, output, status } = event.response;
			output.forEach((item: any, output_index: number) => {
				this.history.assistant({ type, response_id: id, item, output_index });
			});
			if (['cancelled', 'canceled', 'interrupted'].includes(status)) this.interrupt(id);
			if (['failed', 'incomplete'].includes(status)) this.error('The voice response did not complete.');
			if (this.active === id) this.active = '';
			this.progress({ progress: [] });
		} else if (type === 'response.audio.delta' || type === 'response.output_audio.delta') {
			if (this.interrupted.has(event.response_id)) return;
			this.audio(event);
			this.history.assistant(event);
		} else if (type !== 'response.audio.done' && type !== 'response.output_audio.done' &&
			(type.startsWith('conversation.item.') || type.startsWith('response.'))) {
			this.history.assistant(event);
		}
	}

	end(close: () => void) {
		for (const [id, item] of this.playback) this.acknowledge(id, item, true);
		this.stop();
		this.history.end();
		// A clear report can still contain the last audible fraction of a frame.
		// Keep only this call's socket alive briefly, even if a new call starts.
		const timeout = setTimeout(close, 150);
		this.port.onmessage = ({ data }) => {
			if (data.type === 'playback') this.progress(data);
			if (data.type === 'closed') {
				clearTimeout(timeout);
				close();
			}
		};
		this.port.postMessage({ type: 'shutdown' });
	}
}
