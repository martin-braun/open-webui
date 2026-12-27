import { v4 as uuidv4 } from 'uuid';
import { AUDIO_API_BASE_URL } from '$lib/constants';
import { pendingBrowserRenewal, watchRealtimeSession } from '$lib/stores/session';
import { DuplexCall } from './duplex';
import { DuplexHistory, duplexHistory, type DuplexChat } from './duplex-history';

export type BridgeSubmission = {
	status: 'submitted' | 'deferred' | 'rejected';
	chatId?: string;
	userMessageId?: string;
	assistantMessageId?: string;
	runIds?: string[];
};

type CallContext = {
	chatId?: string;
	modelId: string;
	machineId?: string;
	voiceModel?: string;
	voice?: string;
	messages: { role: string; content: string }[];
};
type VoiceTurn = {
	callId: string;
	inputId: string;
	userId: string;
	assistantId?: string;
	runIds?: string[];
	modelId: string;
	finished: boolean;
	approval: boolean;
};
type Options = {
	context: (includeMessages?: boolean) => CallContext;
	duplexChat: () => DuplexChat;
	addMessage: (role: string, text: string, voice: any, parentId?: string) => Promise<string>;
	submit: (text: string, options: any) => Promise<BridgeSubmission>;
	stop: (messageId: string) => Promise<void>;
	message: (messageId: string) => any;
	visibleText: (message: any) => string;
	saveVoice: (messageId: string, voice: any) => Promise<void>;
	change: () => void;
	error: (message: string) => void;
};

export function getBridgeTurnState(message: any) {
	if (!message) return 'working';
	if (message.error) return 'failed';
	if (message.bridgeCancelled) return 'cancelled';
	if (message.bridgeStopping) return 'working';
	const output = message.output ?? [];
	const results = new Set(
		output
			.filter((item: any) => item.type === 'function_call_output')
			.map((item: any) => item.call_id)
	);
	const pending = output.filter(
		(item: any) =>
			item.type === 'function_call' &&
			!results.has(item.call_id ?? item.id) &&
			!['rejected', 'cancelled', 'failed'].includes(item.status)
	);
	if (
		pending.some(
			(item: any) =>
				['pending', 'queued', 'requires_approval'].includes(item.status) || item.name === 'ask_user'
		)
	)
		return 'approval';
	if (pending.length || !message.done) return 'working';
	return 'completed';
}

/** One browser call, with no provider credentials and no alternate chat execution path. */
export class RealtimeCall {
	connected = false;
	connecting = false;
	muted = false;
	speaking = false;
	playbackActive = false;
	userSpeaking = false;
	working = false;
	approval = false;
	model = '';
	voice = '';
	inputLevel = 0;
	outputLevel = 0;
	error = '';
	animationPlayer?: (name: string) => string;
	animationInterruption = 0;
	private animationCalls = new Set<string>();
	private ws?: WebSocket;
	private unwatchSession?: () => void;
	private pendingRefresh?: { requestId: string; queuedAt: number; recover: () => Promise<void> };
	private refreshAck?: { requestId: string; finish: () => void };
	private context?: AudioContext;
	private standardContext?: AudioContext;
	private duplexFrameMs?: number;
	private legacyDuplex = false;
	private stream?: MediaStream;
	private source?: MediaStreamAudioSourceNode;
	private audio?: AudioWorkletNode;
	private duplex?: DuplexCall;
	private duplexBufferLimit = 0;
	private captureEpoch = 0;
	private directChat?: DuplexChat;
	private timer?: ReturnType<typeof setInterval>;
	private session = 0;
	private callId = '';
	private token = '';
	private configuration = '';
	private chatContext = '';
	private cancelRequested = false;
	private receivingSpeech = '';
	private savingHistory = 0;
	private lastPong = 0;
	private activeResponse = '';
	private responseRequested = false;
	private speakingResponses = new Set<string>();
	private interrupted = new Set<string>();
	private responses = new Map<string, any>();
	private inputs = new Map<string, { text: string; userId: Promise<string>; modelId: string }>();
	private calls = new Map<string, VoiceTurn>();
	private pending?: VoiceTurn;
	private commands: any[] = [];
	private delegation = Promise.resolve();
	private recording = Promise.resolve();
	private metadata = Promise.resolve();
	private clearId = 0;
	private sentSamples = 0;
	private clears = new Map<number, Set<string>>();

	constructor(private options: Options) {}

	ownsDuplex(callId: string) {
		return !!this.duplex && this.callId === callId;
	}

	async connect(token: string) {
		if (this.connected || this.connecting) return;
		this.error = '';
		this.connecting = true;
		this.options.change();
		const session = ++this.session;
		this.callId = uuidv4();
		try {
			const context = this.options.context(false);
			this.token = token;
			this.configuration = JSON.stringify([
				context.modelId,
				context.machineId,
				context.voiceModel,
				context.voice
			]);
			if (!context.modelId) throw new Error('Select one chat model or agent.');
			// Unlock both possible graphs during the call gesture. Park the spare
			// until the authenticated bridge tells us which rate to use.
			const openGraph = async (rate: number) => {
				let graph: AudioContext | undefined;
				try {
					graph = new AudioContext({ sampleRate: rate });
					if (graph.sampleRate !== rate || !graph.audioWorklet) throw new Error();
					// end() must be able to close a graph even if resume is pending.
					if (rate === 16000) this.standardContext = graph;
					else this.context = graph;
					await graph.resume();
					if (session !== this.session) return;
					if (rate === 16000) await graph.suspend();
					if (session === this.session) return graph;
				} catch {
					// A missing rate only matters if selected for this connection.
				}
				if (graph && graph.state !== 'closed') void graph.close();
			};
			const [high, standard] = await Promise.all([openGraph(24000), openGraph(16000)]);
			if (session !== this.session) return;
			if (!high && !standard) throw new Error('This browser cannot use 16 or 24 kHz AudioWorklet audio.');
			this.context = high;
			this.standardContext = standard;
			const stream = await navigator.mediaDevices.getUserMedia({
				audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
			});
			if (session !== this.session) {
				stream.getTracks().forEach((track) => track.stop());
				return;
			}
			this.stream = stream;
			if (high) {
				await high.audioWorklet.addModule(new URL('./realtime-audio.js', import.meta.url));
				if (session !== this.session) return;
				this.audio = new AudioWorkletNode(high, 'realtime-audio', { outputChannelCount: [1] });
				this.source = high.createMediaStreamSource(stream);
				this.source.connect(this.audio);
				this.audio.connect(high.destination);
				this.audio.port.onmessage = ({ data }) => {
					if (session === this.session && !this.directChat) this.audioEvent(data);
				};
			}
			const url = new URL(`${AUDIO_API_BASE_URL}/realtime`, location.href);
			url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
			if (!token) {
				await pendingBrowserRenewal();
				if (session !== this.session) return;
				this.unwatchSession = watchRealtimeSession(this.callId, async (requestId, recover) => {
					if (session !== this.session) return;
					if (this.connected) return this.sendRefresh(requestId);
					// Never hold the browser session lock while the bridge initializes.
					this.pendingRefresh = { requestId, queuedAt: performance.now(), recover };
				});
			}
			const ws = new WebSocket(url);
			this.ws = ws;
			const started = Date.now();
			this.lastPong = started;
			ws.onopen = () => {
				if (session !== this.session) return;
				this.send({
					type: 'auth',
					...(token && { token }),
					call_id: this.callId,
					duplex_version: 1,
					duplex_input_framing: true,
					duplex_output_rates_hz: [standard?.sampleRate, high?.sampleRate].filter(Boolean),
					chat_id: context.chatId,
					model_id: context.modelId,
					machine_id: context.machineId
				});
			};
			ws.onmessage = ({ data }) => {
				if (session !== this.session) return;
				try {
					this.event(JSON.parse(data));
				} catch {
					this.fail('Invalid voice event. The call has ended.');
				}
			};
			ws.onerror = () => {
				if (session === this.session) this.fail('Voice connection failed.');
			};
			ws.onclose = () => {
				if (session === this.session) this.fail('Voice connection closed.');
			};
			this.timer = setInterval(() => {
				if (!this.connected && Date.now() - started > 45000)
					this.fail('Voice connection timed out.');
				else if (this.connected) {
					if (Date.now() - this.lastPong > 45000) this.fail('Voice connection stopped responding.');
					else this.send({ type: 'bridge.ping' });
				}
			}, 10000);
		} catch (error) {
			if (session === this.session)
				this.fail(error instanceof Error ? error.message : 'Could not start microphone.');
		}
	}

	private send(event: any) {
		if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(event));
	}

	private flushRefresh() {
		const pending = this.pendingRefresh;
		if (!pending) return;
		this.pendingRefresh = undefined;
		// A rotation expires after 30 seconds. Another tab can replace it sooner,
		// so recover once on a missing acknowledgement even for a younger record.
		if (performance.now() - pending.queuedAt >= 30_000) void pending.recover();
		else void this.sendRefresh(pending.requestId, pending.recover);
	}

	private sendRefresh(requestId: string, onTimeout?: () => Promise<void>) {
		if (!this.connected || this.ws?.readyState !== WebSocket.OPEN) return;
		if (this.refreshAck?.requestId === requestId) return;
		this.refreshAck?.finish();
		this.send({ type: 'bridge.session.refresh', call_id: this.callId, request_id: requestId });
		return new Promise<void>((resolve) => {
			const finish = () => {
				clearTimeout(timeout);
				this.refreshAck = undefined;
				resolve();
			};
			// Bound the acknowledgement wait just like Socket.IO, not the call lifetime.
			const timeout = setTimeout(() => {
				finish();
				void onTimeout?.();
			}, 5000);
			this.refreshAck = { requestId, finish };
		});
	}

	private async prepareDuplex(inputFrameMs: number, rate: number) {
		const session = this.session;
		const context = rate === 16000 ? this.standardContext : this.context;
		if (!context || context.sampleRate !== rate)
			return this.fail(`This browser cannot use ${rate} Hz Duplex audio.`);
		try {
			this.duplexFrameMs = inputFrameMs;
			const chat = this.options.duplexChat();
			this.directChat = chat;
			this.source?.disconnect();
			this.audio?.disconnect();
			this.audio?.port.close();
			const unused = rate === 16000 ? this.context : this.standardContext;
			this.standardContext = undefined;
			this.context = context;
			void unused?.close();
			await context.resume();
			if (session !== this.session) return;
			this.source = context.createMediaStreamSource(this.stream!);
			await context.audioWorklet.addModule(new URL('./duplex-audio.js', import.meta.url));
			if (session !== this.session) return;
			const latency = (context.baseLatency ?? 0) + (context.outputLatency ?? 0);
			// bufferedAmount counts UTF-8 payload bytes, including JSON and base64 padding.
			const envelope = JSON.stringify({ type: 'input_audio_buffer.append', audio: '' }).length;
			const frameBytes = envelope + 4 * Math.ceil((inputFrameMs * 32) / 3);
			this.duplexBufferLimit = Math.ceil((frameBytes * 1000) / inputFrameMs);
			this.audio = new AudioWorkletNode(context, 'duplex-audio', {
				outputChannelCount: [1],
				processorOptions: { latency: Math.ceil(latency * context.sampleRate), inputFrameMs, rate }
			});
			this.source?.connect(this.audio);
			this.audio.connect(context.destination);
			this.audio.port.onmessage = ({ data }) => {
				// A quick mute/unmute can leave pre-mute frames in the MessagePort queue.
				if (data.type === 'input' && data.epoch !== this.captureEpoch) return;
				if (session === this.session && this.duplex) this.audioEvent(data);
			};
			this.send({
				type: 'bridge.duplex.history',
				call_id: this.callId,
				messages: duplexHistory(chat.messages)
			});
		} catch {
			if (session === this.session) this.fail(`Could not initialize ${rate} Hz Duplex audio and history.`);
		}
	}

	private startDuplex(event: any) {
		if (!this.directChat || !event.session_id) throw new Error('Missing Duplex handshake');
		const session = this.session;
		const socket = this.ws!;
		const send = (message: any) => {
			if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
		};
		const history = new DuplexHistory(this.directChat, this.callId, event.session_id, this.model, () => {
			if (session === this.session) this.fail('Could not save the Duplex conversation.');
		});
		this.duplex = new DuplexCall(history, this.audio!.port, send, this.options.error, event.sample_rate);
	}

	private audioEvent(data: any) {
		if (data.type === 'input' && this.connected && !this.muted) {
			// PCM expands by 4/3 in JSON base64. Bound both modes to about one second.
			if ((this.ws?.bufferedAmount ?? 0) > (this.duplex ? this.duplexBufferLimit : 64000)) {
				this.fail('Microphone connection is more than one second behind.');
				return;
			}
			this.send({
				type: 'input_audio_buffer.append',
				audio: btoa(String.fromCharCode(...new Uint8Array(data.pcm)))
			});
		} else if (data.type === 'playback') {
			if (this.duplex) {
				this.duplex.progress(data);
				this.speaking = this.duplex.speaking;
				this.playbackActive = data.progress.length > 0;
				this.inputLevel = this.muted ? 0 : data.inputLevel;
				this.outputLevel = data.outputLevel;
				this.options.change();
				return;
			}
			// Ignore reports queued before an interruption cleared the audio.
			if ((data.clearId ?? 0) < this.clearId) return;
			const playbackActive = !!data.playbackActive;
			const playbackChanged = this.playbackActive !== playbackActive;
			this.playbackActive = playbackActive;
			const inputLevel = this.muted ? 0 : (data.inputLevel ?? 0);
			const outputLevel = data.outputLevel ?? 0;
			const levelsChanged =
				Math.abs(inputLevel - this.inputLevel) > 0.002 ||
				Math.abs(outputLevel - this.outputLevel) > 0.002;
			const nextSpeaking = data.queued > 0 || this.sentSamples > data.received;
			const speakingChanged = this.speaking !== nextSpeaking;
			this.speaking = nextSpeaking;
			if (!this.speaking && !this.activeResponse && !this.responseRequested)
				this.speakingResponses.clear();
			if (levelsChanged || speakingChanged || playbackChanged) {
				this.inputLevel = inputLevel;
				this.outputLevel = outputLevel;
				this.options.change();
			}
			this.flush();
		} else if (data.type === 'cleared') {
			const responses = this.clears.get(data.id);
			this.clears.delete(data.id);
			const latency = (this.context?.baseLatency ?? 0) + (this.context?.outputLatency ?? 0);
			for (const item of data.rendered) {
				if (!responses?.has(item.response_id)) continue;
				this.send({
					type: 'conversation.item.truncate',
					item_id: item.item_id,
					content_index: item.content_index,
					audio_end_ms: Math.max(0, Math.floor(item.samples / 24 - latency * 1000))
				});
			}
			// An item may have been queued but never rendered.
			for (const responseId of responses ?? []) {
				for (const item of this.responses.get(responseId)?.audio?.values() ?? []) {
					if (
						!data.rendered.some(
							(entry: any) =>
								entry.item_id === item.item_id && entry.content_index === item.content_index
						)
					) {
						this.send({ type: 'conversation.item.truncate', ...item, audio_end_ms: 0 });
					}
				}
			}
			this.flush();
		}
	}

	private enqueue(command: any) {
		if (
			command.type === 'bridge.status' &&
			this.commands.some((item) => item.type === 'bridge.status' && item.status === command.status)
		)
			return;
		if (command.type === 'bridge.respond' && command.item_id) {
			// The newest reply hears every transcript, so older unsent ones are redundant.
			this.commands = [command, ...this.commands.filter((item) => !item.item_id)];
		} else this.commands.push(command);
		this.flush();
	}

	private flush() {
		if (this.directChat) return;
		if (
			!this.connected ||
			this.receivingSpeech ||
			this.savingHistory ||
			this.activeResponse ||
			this.responseRequested ||
			this.speaking ||
			this.clears.size
		)
			return;
		this.syncModel();
		if (!this.connected) return;
		const command = this.commands.shift();
		if (command) {
			this.syncContext();
			this.responseRequested = true;
			this.send(command);
		}
	}

	syncModel() {
		// The selected model authorizes the socket and may override its voice.
		// Changing it requires fresh authorization, not chat-model inference.
		if (
			!this.connected ||
			(!this.duplex &&
				(this.receivingSpeech ||
					this.savingHistory ||
					this.working ||
					this.speaking ||
					this.activeResponse ||
					this.responseRequested ||
					this.commands.length))
		)
			return;
		const context = this.options.context(false);
		if (
			this.configuration !==
			JSON.stringify([context.modelId, context.machineId, context.voiceModel, context.voice])
		) {
			const token = this.token;
			this.end();
			void this.connect(token);
		}
	}

	private syncContext() {
		if (!this.connected || this.directChat) return;
		// Replace the bounded snapshot, so streaming answers and task status cannot go stale.
		let budget = 64000;
		const messages = this.options
			.context()
			.messages.slice(-100)
			.reverse()
			.flatMap((message) => {
				if (!['user', 'assistant'].includes(message.role) || budget <= 0) return [];
				const content = message.content.slice(0, Math.min(32000, budget));
				budget -= content.length;
				return content ? [{ role: message.role, content }] : [];
			})
			.reverse();
		const snapshot = JSON.stringify(messages);
		if (snapshot === this.chatContext) return;
		this.chatContext = snapshot;
		this.send({ type: 'bridge.context', messages });
	}

	private event(event: any) {
		const type = event.type;
		if (type === 'bridge.session.refreshed') {
			if (this.refreshAck && this.refreshAck.requestId === event.request_id) this.refreshAck.finish();
			return;
		}
		if (type === 'bridge.error') {
			if (event.code === 'duplex_sync' && this.duplex) {
				this.duplex.clearRequests();
				this.speaking = this.duplex.speaking;
				this.options.change();
			}
			if (event.fatal === false) this.options.error(event.message);
			else this.fail(event.message);
			return;
		}
		if (type === 'bridge.pong') {
			this.lastPong = Date.now();
			return;
		}
		if (type === 'bridge.duplex.history') {
			if (event.call_id !== this.callId || this.directChat || this.connected)
				throw new Error('Unexpected Duplex handshake');
			// Only older bridges omit the duration. Never fall back on malformed values.
			const { input_frame_ms: ms = 200 } = event;
			if (!Number.isInteger(ms) || ms < 20 || ms > 200 || ms % 20 !== 0)
				return this.fail('Invalid Duplex microphone frame duration.');
			this.legacyDuplex = !('input_sample_rate_hz' in event) && !('output_sample_rate_hz' in event);
			const rate = this.legacyDuplex ? 24000 : event.output_sample_rate_hz;
			if (
				!this.legacyDuplex &&
				(event.input_sample_rate_hz !== 16000 ||
					![16000, 24000].includes(rate) ||
					!('input_frame_ms' in event))
			)
				return this.fail('Invalid Duplex audio configuration.');
			void this.prepareDuplex(ms, rate);
			return;
		}
		if (this.duplex) {
			this.duplex.event(event);
			this.speaking = this.duplex.speaking;
			this.userSpeaking = !this.muted && this.duplex.userSpeaking;
			this.options.change();
			return;
		}
		if (type === 'bridge.ready') {
			if (!this.context || event.sample_rate !== this.context.sampleRate)
				return this.fail('The requested playback rate does not match the browser audio graph.');
			void this.standardContext?.close();
			this.standardContext = undefined;
			if (
				event.duplex && !this.legacyDuplex &&
				(event.output_sample_rate_hz !== event.sample_rate ||
					event.input_sample_rate_hz !== 16000 ||
					event.input_frame_ms !== this.duplexFrameMs)
			)
				return this.fail('Duplex audio configuration changed during initialization.');
			this.model = event.model;
			this.voice = event.voice;
			if (event.duplex) this.startDuplex(event);
			else if (this.directChat) throw new Error('Unexpected Turn fallback');
			this.connected = true;
			this.connecting = false;
			// Before ready, Duplex expects history as the first frame after auth.
			this.flushRefresh();
			this.syncContext();
			this.setCapture(!this.muted);
		} else if (type === 'input_audio_buffer.speech_started') {
			if (this.muted) return;
			this.receivingSpeech = event.item_id;
			this.userSpeaking = !this.muted;
			// VAD is provisional: retain the audio so a noise-only turn can resume it.
			this.audio?.port.postMessage({ type: 'pause', paused: true });
		} else if (type === 'input_audio_buffer.speech_stopped') {
			if (this.receivingSpeech === event.item_id) this.userSpeaking = false;
		} else if (
			type === 'conversation.item.input_audio_transcription.failed' ||
			type === 'conversation.item.input_audio_transcription.completed'
		) {
			// Transcription events from older segments can arrive during newer speech.
			if (this.receivingSpeech === event.item_id) {
				this.receivingSpeech = '';
				this.userSpeaking = false;
			}
			if (this.inputs.has(event.item_id)) return;
			const failed = type === 'conversation.item.input_audio_transcription.failed';
			const text = failed ? '' : event.transcript?.trim();
			if (text) this.stopSpeaking();
			if (!this.receivingSpeech) this.audio?.port.postMessage({ type: 'pause', paused: false });
			if (!text) {
				// Empty VAD segments are not requests and must not produce assistant replies.
				if (failed)
					this.options.error('A voice segment could not be transcribed. Please try again.');
				this.options.change();
				this.flush();
				return;
			}
			const session = this.session;
			const modelId = this.options.context().modelId;
			this.savingHistory++;
			const userId = this.recording.then(() => {
				if (session !== this.session) return '';
				return this.options.addMessage('user', text, {
					call_id: this.callId,
					input_item_id: event.item_id,
					model: this.model
				});
			});
			this.recording = userId.then(() => undefined);
			this.inputs.set(event.item_id, { text, userId, modelId });
			userId
				.finally(() => this.savingHistory--)
				.then(() => {
					if (session === this.session) this.enqueue({ type: 'bridge.respond', item_id: event.item_id });
				})
				.catch(() => {
					if (session === this.session) this.fail('Could not save the spoken message.');
				});
		} else if (type === 'response.created') {
			this.responseRequested = false;
			this.activeResponse = event.response.id;
			if (this.cancelRequested) {
				this.cancelRequested = false;
				this.interrupted.add(event.response.id);
				this.send({ type: 'response.cancel', response_id: event.response.id });
			}
			this.responses.set(event.response.id, {
				...event.response,
				statusCallId: this.pending?.callId,
				speech: new Map(),
				audio: new Map(),
				delegated: false
			});
		} else if (type === 'response.output_audio.delta') {
			if (this.interrupted.has(event.response_id)) return;
			const bytes = Uint8Array.from(atob(event.delta), (char) => char.charCodeAt(0));
			if (bytes.length % 2) throw new Error('Invalid PCM');
			const view = new DataView(bytes.buffer);
			const samples = new Float32Array(bytes.length / 2);
			for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true) / 32768;
			this.responses.get(event.response_id)?.audio.set(`${event.item_id}:${event.content_index}`, {
				item_id: event.item_id,
				content_index: event.content_index
			});
			this.sentSamples += samples.length;
			this.speakingResponses.add(event.response_id);
			this.speaking = true;
			this.audio?.port.postMessage(
				{
					type: 'audio',
					samples,
					response_id: event.response_id,
					item_id: event.item_id,
					content_index: event.content_index
				},
				[samples.buffer]
			);
		} else if (type === 'response.output_audio_transcript.delta') {
			const response = this.responses.get(event.response_id);
			if (response)
				response.speech.set(
					event.item_id,
					(response.speech.get(event.item_id) ?? '') + event.delta
				);
		} else if (type === 'response.output_audio_transcript.done') {
			this.responses.get(event.response_id)?.speech.set(event.item_id, event.transcript);
		} else if (
			type === 'response.output_item.done' &&
			event.item?.type === 'function_call' &&
			event.item.status === 'completed'
		) {
			const response = this.responses.get(event.response_id);
			if (event.item.name === 'play_animation') {
				if (this.animationCalls.has(event.item.call_id)) return;
				this.animationCalls.add(event.item.call_id);
				let status = 'unavailable';
				if (!response || this.interrupted.has(event.response_id)) status = 'cancelled';
				else {
					try {
						const args = JSON.parse(event.item.arguments);
						if (
							event.animation_valid !== false &&
							Object.keys(args).length === 1 &&
							typeof args.name === 'string'
						)
							status = this.animationPlayer?.(args.name) ?? 'unavailable';
					} catch {
						/* Bad or unavailable gestures never interrupt a voice call. */
					}
					response.animation = true;
					response.animationFailed ||= status !== 'started' && status !== 'cancelled';
				}
				this.send({ type: 'bridge.animation.result', call_id: event.item.call_id, status });
				return;
			}
			if (
				!response ||
				event.item.name !== 'generate_chat_completion' ||
				this.calls.has(event.item.call_id)
			)
				return;
			const args = JSON.parse(event.item.arguments);
			if (typeof args.request !== 'string' || !args.request.trim())
				throw new Error('Invalid function arguments');
			const inputId = response.metadata?.input_item_id;
			const input = this.inputs.get(inputId);
			if (!input) throw new Error('Function has no transcribed input');
			response.delegated = true;
			if ([...this.calls.values()].some((call) => call.inputId === inputId)) {
				this.send({
					type: 'bridge.result',
					call_id: event.item.call_id,
					status: 'cancelled',
					answer: 'This input has already been delegated.'
				});
				return;
			}
			const turn: VoiceTurn = {
				callId: event.item.call_id,
				inputId,
				userId: '',
				modelId: input.modelId,
				finished: false,
				approval: false
			};
			this.calls.set(turn.callId, turn);
			// A replacement delegation suppresses any old result still waiting to be spoken.
			this.commands = this.commands.filter((command) => !command.call_id);
			const session = this.session;
			this.delegation = this.delegation
				.then(async () => {
					if (session !== this.session) return;
					if (this.pending && !this.pending.finished && this.pending.assistantId) {
						const previous = this.pending;
						previous.finished = true;
						await this.options.stop(previous.assistantId!);
						if (session !== this.session) return;
						this.result(previous, 'cancelled', 'Superseded by a new request.', false);
						await this.options.saveVoice(previous.assistantId!, { superseded: true });
					}
					turn.userId = await input.userId;
					// The next model request must include the previous spoken reply in DB history.
					await this.metadata;
					if (session !== this.session) return;
					this.pending = turn;
					this.working = true;
					this.options.change();
					const result = await this.options.submit(input.text, {
						_raw: true,
						bridge: { userMessageId: turn.userId, modelId: turn.modelId }
					});
					if (session !== this.session) return;
					if (result?.status !== 'submitted' || !result.assistantMessageId) {
						this.result(
							turn,
							result?.status === 'deferred' ? 'deferred' : 'failed',
							'Complete the required steps in chat and try again.'
						);
						return;
					}
					turn.assistantId = result.assistantMessageId;
					turn.runIds = result.runIds;
					this.saveSpeech(response);
					this.update();
				})
				.catch(() => {
					if (session === this.session)
						this.fail('Could not submit or stop the selected chat model. Review the request in chat.');
				});
		} else if (type === 'response.done') {
			if (this.activeResponse === event.response.id) this.activeResponse = '';
			this.responseRequested = false;
			this.audio?.port.postMessage({ type: 'done', response_id: event.response.id });
			const response = this.responses.get(event.response.id);
			if (response) {
				response.done = true;
				this.saveSpeech(response);
				if (
					response.animation &&
					// A successful gesture is already the answer. Resume only for failure feedback
					// or a chat-model result that has not produced any spoken answer yet.
					(response.animationFailed ||
						(response.metadata?.call_id &&
							![...response.speech.values()].some((text) => text.trim()))) &&
					!response.delegated &&
					event.response.status === 'completed' &&
					!this.interrupted.has(response.id)
				) {
					this.enqueue({ type: 'bridge.animation.respond', response_id: response.id });
				}
			}
			if (['failed', 'incomplete'].includes(event.response.status))
				this.options.error('The voice response did not complete.');
			this.flush();
		}
		this.options.change();
	}

	update() {
		if (this.directChat) return;
		this.syncContext();
		const turn = this.pending;
		if (!turn?.assistantId || turn.finished || !this.connected) return;
		const message = this.options.message(turn.assistantId);
		const state = getBridgeTurnState(message);
		this.approval = state === 'approval';
		if (state === 'approval' && !turn.approval)
			this.enqueue({ type: 'bridge.status', status: 'approval' });
		turn.approval = this.approval;
		if (['completed', 'failed', 'cancelled'].includes(state)) {
			this.result(
				turn,
				state,
				state === 'completed'
					? this.options.visibleText(message)
					: 'The backend request did not complete successfully.'
			);
		}
		this.options.change();
	}

	private result(turn: VoiceTurn, status: string, answer: string, speak = true) {
		turn.finished = true;
		this.send({
			type: 'bridge.result',
			call_id: turn.callId,
			status,
			answer:
				answer.length <= 100000
					? answer
					: 'The complete answer is ready in chat. It is too long to read in this call.'
		});
		this.commands = this.commands.filter((command) => command.type !== 'bridge.status');
		if (speak) this.enqueue({ type: 'bridge.respond', call_id: turn.callId });
		if (this.pending === turn) {
			this.working = false;
			this.approval = false;
		}
		this.options.change();
	}

	private saveSpeech(response: any) {
		if (!response.speech.size) return;
		const inputId = response.metadata?.input_item_id;
		const turn = response.metadata?.status
			? this.calls.get(response.statusCallId)
			: response.metadata?.call_id
				? this.calls.get(response.metadata.call_id)
				: [...this.calls.values()].find((call) => call.inputId === inputId);
		if (response.delegated && !turn?.assistantId) return;
		const input = this.inputs.get(inputId ?? turn?.inputId);
		const speech = [...response.speech.entries()].map(([item_id, transcript]) => ({
			item_id,
			transcript,
			response_id: response.id,
			model: this.model,
			interrupted: this.interrupted.has(response.id)
		}));
		const metadata = {
			call_id: this.callId,
			input_item_id: inputId ?? turn?.inputId,
			function_call_id: turn?.callId,
			run_ids: turn?.runIds,
			model: this.model,
			speech
		};
		const savedChatId = this.options.context(false).chatId;
		this.savingHistory++;
		this.metadata = this.metadata
			.then(async () => {
				if (savedChatId !== this.options.context(false).chatId || this.directChat) return;
				if (turn?.assistantId) await this.options.saveVoice(turn.assistantId, metadata);
				else if (!response.messageId) {
					const parent = input ? await input.userId : undefined;
					if (savedChatId !== this.options.context(false).chatId || this.directChat) return;
					response.messageId = await this.options.addMessage(
						'assistant',
						speech.map((item) => item.transcript).join('\n'),
						metadata,
						parent
					);
				} else await this.options.saveVoice(response.messageId, metadata);
			})
			.catch(() => this.options.error('Could not save the voice transcript.'))
			.finally(() => {
				this.savingHistory--;
				this.flush();
			});
	}

	stopSpeaking() {
		if (this.duplex) {
			this.duplex.stop();
			this.speaking = this.duplex.speaking;
			this.options.change();
			return;
		}
		this.animationInterruption++;
		if (this.responseRequested) this.cancelRequested = true;
		const responses = new Set(
			[...this.speakingResponses].filter((id) => !this.interrupted.has(id))
		);
		if (this.activeResponse && !this.interrupted.has(this.activeResponse)) {
			responses.add(this.activeResponse);
			this.send({ type: 'response.cancel', response_id: this.activeResponse });
		}
		for (const id of responses) {
			this.interrupted.add(id);
			const response = this.responses.get(id);
			if (response?.done) this.saveSpeech(response);
		}
		this.speakingResponses.clear();
		this.speaking = false;
		this.playbackActive = false;
		this.outputLevel = 0;
		const id = ++this.clearId;
		this.clears.set(id, responses);
		this.audio?.port.postMessage({ type: 'clear', id });
		this.commands = this.commands.filter(
			(command) => command.type !== 'bridge.status' && command.type !== 'bridge.animation.respond'
		);
		this.options.change();
	}

	async stopBackend() {
		const session = this.session;
		const turn = this.pending;
		if (!turn?.assistantId || turn.finished) return;
		turn.finished = true;
		try {
			await this.options.stop(turn.assistantId);
			if (session === this.session && this.connected)
				this.result(
					turn,
					'cancelled',
					'The backend request was cancelled. Completed actions have not been undone.'
				);
		} catch {
			if (session === this.session)
				this.fail('Backend cancellation was not confirmed. Review the request in chat.');
		}
	}

	private setCapture(enabled: boolean) {
		this.audio?.port.postMessage({
			type: 'capture',
			enabled,
			...(this.duplex && { epoch: ++this.captureEpoch })
		});
	}

	mute() {
		this.muted = !this.muted;
		if (this.muted) {
			this.inputLevel = 0;
			this.userSpeaking = false;
			this.receivingSpeech = '';
			this.duplex?.clearSpeech();
			this.audio?.port.postMessage({ type: 'pause', paused: false });
		}
		this.stream?.getAudioTracks().forEach((track) => {
			track.enabled = !this.muted;
		});
		this.setCapture(this.connected && !this.muted);
		if (this.muted && this.connected) {
			this.send({ type: 'input_audio_buffer.clear' });
			this.flush();
		}
		this.options.change();
	}

	private fail(message: string) {
		this.error = message;
		this.options.error(message);
		this.end();
	}

	end() {
		this.unwatchSession?.();
		this.unwatchSession = undefined;
		this.pendingRefresh = undefined;
		this.refreshAck?.finish();
		const socket = this.ws;
		const audio = this.audio;
		const context = this.context;
		const close = () => {
			if (audio) {
				audio.port.onmessage = null;
				audio.disconnect();
				audio.port.close();
			}
			void context?.close();
			socket?.close();
		};
		const draining = !!this.duplex;
		if (this.duplex) {
			this.duplex.end(close);
			this.duplex = undefined;
		} else if (this.connected) {
			this.stopSpeaking();
			for (const response of this.responses.values()) {
				if (!response.done) this.saveSpeech(response);
			}
		}
		this.directChat = undefined;
		++this.session;
		clearInterval(this.timer);
		if (this.ws) {
			this.ws.onopen = null;
			this.ws.onclose = null;
			this.ws.onerror = null;
			this.ws.onmessage = null;
		}
		this.ws = undefined;
		this.stream?.getTracks().forEach((track) => track.stop());
		this.source?.disconnect();
		if (!draining) close();
		this.context = undefined;
		void this.standardContext?.close();
		this.standardContext = undefined;
		this.duplexFrameMs = undefined;
		this.audio = undefined;
		this.connected = this.connecting = this.speaking = this.working = this.approval = false;
		this.inputLevel = this.outputLevel = 0;
		this.playbackActive = false;
		this.responseRequested = false;
		this.cancelRequested = false;
		this.receivingSpeech = '';
		this.userSpeaking = false;
		this.activeResponse = '';
		this.pending = undefined;
		this.chatContext = '';
		this.sentSamples = 0;
		this.commands = [];
		this.speakingResponses.clear();
		this.interrupted.clear();
		this.responses.clear();
		this.inputs.clear();
		this.calls.clear();
		this.animationCalls.clear();
		this.clears.clear();
		this.clearId = 0;
		this.options.change();
	}
}
