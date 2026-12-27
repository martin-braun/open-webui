/* Duplex capture runs continuously on the playback graph, even during playback. */
class DuplexAudioProcessor extends AudioWorkletProcessor {
	/** @param {{processorOptions: {latency: number, inputFrameMs: number, rate: number}}} options */
	constructor(options) {
		super();
		this.latency = options.processorOptions.latency;
		this.frame = 0;
		this.enabled = false;
		this.epoch = 0;
		const { rate, inputFrameMs } = options.processorOptions;
		this.direct = rate === 16000;
		this.reportSamples = rate / 25;
		this.input = new Float32Array((inputFrameMs * rate) / 1000);
		this.pcmBytes = options.processorOptions.inputFrameMs * 32;
		this.length = 0;
		/** @type {{samples: Float32Array, offset: number, response_id: string, item_id: string, content_index: number}[]} */
		this.queue = [];
		/** @type {{response_id: string, item_id: string, content_index: number, start: number, count: number}[]} */
		this.rendered = [];
		this.sinceReport = 0;
		this.inputEnergy = this.outputEnergy = 0;
		this.port.onmessage = ({ data }) => {
			if (data.type === 'capture') {
				this.enabled = data.enabled;
				this.epoch = data.epoch;
				this.length = 0;
			} else if (data.type === 'audio') {
				this.queue.push({ ...data, offset: 0 });
			} else if (data.type === 'shutdown') {
				this.enabled = false;
				this.queue = [];
				this.report(true);
				this.port.postMessage({ type: 'closed' });
			} else if (data.type === 'clear') {
				this.queue = this.queue.filter((chunk) => chunk.response_id !== data.response_id);
				// Submitted render quanta cannot be recalled. Report only samples already audible.
				this.report(true, data.response_id);
				this.rendered = this.rendered.filter((part) => part.response_id !== data.response_id);
			}
		};
	}

	/** @param {number} sample */
	capture(sample) {
		this.input[this.length++] = sample;
		if (this.length < this.input.length) return;
		const pcm = new ArrayBuffer(this.pcmBytes);
		const view = new DataView(pcm);
		if (this.direct) {
			for (let i = 0; i < this.length; i++) {
				const value = Math.max(-1, Math.min(1, this.input[i]));
				view.setInt16(i * 2, value * (value < 0 ? 32768 : 32767), true);
			}
		} else {
			this.downsample(view);
		}
		this.length = 0;
		this.port.postMessage({ type: 'input', epoch: this.epoch, pcm }, [pcm]);
	}

	/** @param {DataView} view */
	downsample(view) {
		// Box-filter each 1.5-sample interval. Every supported frame ends on a
		// 3:2 boundary, so no fractional phase is lost across render quanta or frames.
		for (let i = 0, j = 0; i < this.length; i += 3, j += 4) {
			const mid = this.input[i + 1];
			const a = Math.max(-1, Math.min(1, (2 * this.input[i] + mid) / 3));
			const b = Math.max(-1, Math.min(1, (mid + 2 * this.input[i + 2]) / 3));
			view.setInt16(j, a * (a < 0 ? 32768 : 32767), true);
			view.setInt16(j + 2, b * (b < 0 ? 32768 : 32767), true);
		}
	}

	/** @param {boolean} force @param {string} [cleared] */
	report(force, cleared) {
		const progress = [];
		const audible = this.frame - this.latency;
		while (this.rendered.length) {
			const part = this.rendered[0];
			const count = Math.min(part.count, audible - part.start);
			if (count <= 0) break;
			progress.push({ ...part, count });
			part.count -= count;
			part.start += count;
			if (!part.count) this.rendered.shift();
		}
		const n = Math.max(1, this.sinceReport);
		this.port.postMessage({
			type: 'playback', progress, force, cleared,
			inputLevel: Math.sqrt(this.inputEnergy / n),
			outputLevel: Math.sqrt(this.outputEnergy / n)
		});
		this.sinceReport = this.inputEnergy = this.outputEnergy = 0;
	}

	/** @param {Float32Array[][]} inputs @param {Float32Array[][]} outputs */
	process(inputs, outputs) {
		const input = inputs[0]?.[0];
		const output = outputs[0][0];
		let offset = 0;
		while (offset < output.length && this.queue.length) {
			const chunk = this.queue[0];
			const count = Math.min(output.length - offset, chunk.samples.length - chunk.offset);
			output.set(chunk.samples.subarray(chunk.offset, chunk.offset + count), offset);
			this.rendered.push({
				response_id: chunk.response_id, item_id: chunk.item_id, content_index: chunk.content_index,
				start: this.frame + offset, count
			});
			offset += count;
			chunk.offset += count;
			if (chunk.offset === chunk.samples.length) this.queue.shift();
		}
		for (let i = 0; i < output.length; i++) {
			if (this.enabled && input) {
				this.capture(input[i]);
				this.inputEnergy += input[i] * input[i];
			}
			this.outputEnergy += output[i] * output[i];
		}
		this.frame += output.length;
		this.sinceReport += output.length;
		if (this.sinceReport >= this.reportSamples) this.report(false);
		return true;
	}
}

registerProcessor('duplex-audio', DuplexAudioProcessor);
