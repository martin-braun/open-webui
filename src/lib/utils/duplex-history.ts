import { v4 as uuidv4 } from 'uuid';

export type DuplexGraph = { currentId: string | null; messages: Record<string, any> };
export type DuplexChat = {
	graph: DuplexGraph;
	anchor: string | null;
	messages: { role: string; content: string }[];
	changed: () => void;
	save: (ids: string[]) => Promise<void>;
};

type TextPart = { text: string; final: boolean };
type SpeechItem = {
	id: string;
	voice: Record<string, any>;
	text: Map<number, TextPart>;
	transcript: Map<number, TextPart>;
};

export function duplexHistory(messages: { role: string; content: string }[]) {
	let budget = 64000;
	return messages.slice(-100).reverse().flatMap(({ role, content }) => {
		if (!['assistant', 'user'].includes(role) || !content.trim() || !budget) return [];
		const text = content.slice(0, Math.min(budget, 32000));
		budget -= text.length;
		return [{ role, content: text }];
	}).reverse();
}

function joined(parts: Map<number, TextPart>) {
	return [...parts].sort(([a], [b]) => a - b).map(([, part]) => part.text).join('');
}

// Message graph position is reserved synchronously. Inference, playback and
// subsequent reservations never await this writer or a transcription callback.
export class DuplexHistory {
	private items = new Map<string, SpeechItem>();
	private inputs = new Map<string, string>();
	private outputs = new Map<string, string>();
	private provisional = new Map<string, SpeechItem>();
	private early = new Map<string, any>();
	private interrupted = new Set<string>();
	private dirty = new Set<string>();
	private covered = new Set<string>();
	private tail: string | null;
	private timer?: ReturnType<typeof setTimeout>;
	private saving = false;
	private closed = false;
	private failed = false;

	constructor(
		private chat: DuplexChat,
		private callId: string,
		private sessionId: string,
		private model: string,
		private saved: (event: any) => void,
		private error: () => void
	) {
		this.tail = chat.anchor;
	}

	private reserve(itemId: string | undefined, role: 'assistant' | 'user', previous?: string, slot?: string) {
		const pending = slot && this.provisional.get(slot);
		const existing = itemId && this.items.get(itemId);
		if (existing) {
			if (pending || this.chat.graph.messages[existing.id]?.role !== role)
				throw new Error('Conflicting Duplex item identity');
			return existing;
		}
		// A text delta can precede output_item.added. Promote its original UUID
		// in place when the provider supplies the item ID for that response slot.
		if (slot && pending) {
			if (itemId) {
				this.provisional.delete(slot);
				pending.voice.item_id = itemId;
				this.items.set(itemId, pending);
			}
			return pending;
		}
		if ((!itemId && !slot) || this.items.size + this.provisional.size >= 8192)
			throw new Error('Invalid Duplex conversation item');
		const graph = this.chat.graph;
		// Keep the call anchored to its branch even if the viewer selects another.
		// Native previous_item_id can point to maintenance items, not graph parents.
		const parentId = this.tail;
		const id = uuidv4();
		const voice = {
			duplex: true, model: this.model, call_id: this.callId, session_id: this.sessionId,
			item_id: itemId, previous_item_id: previous
		};
		const item: SpeechItem = { id, voice, text: new Map(), transcript: new Map() };
		if (itemId) this.items.set(itemId, item);
		else this.provisional.set(slot!, item);
		if (parentId) {
			// The server rebuilds child links from parentId. Never overwrite an
			// existing parent with a stale snapshot just to append this child.
			const parent = graph.messages[parentId];
			graph.messages[parentId] = { ...parent, childrenIds: [...(parent.childrenIds ?? []), id] };
		}
		// done=false belongs to backend completion streams, which reject history patches.
		graph.messages[id] = {
			id, role, parentId, childrenIds: [], content: '', done: true, meta: { voice },
			timestamp: Math.floor(Date.now() / 1000),
			...(role === 'assistant' ? { model: this.model, modelName: this.model, modelIdx: 0 } : {})
		};
		if (graph.currentId === parentId) graph.currentId = id;
		this.tail = id;
		return item;
	}

	private render(item: SpeechItem, content: string, immediate = false) {
		const messages = this.chat.graph.messages;
		const current = messages[item.id];
		if (!current || current.meta?.voice?.call_id !== this.callId) return;
		messages[item.id] = { ...current, content, meta: { ...current.meta, voice: { ...item.voice } } };
		this.chat.changed();
		this.dirty.add(item.id);
		// The active writer drains changes made during its await, including end().
		if (this.saving || this.closed) return;
		if (immediate) clearTimeout(this.timer);
		if (immediate || !this.timer) this.timer = setTimeout(() => void this.flush(), immediate ? 0 : 250);
	}

	private async flush() {
		this.timer = undefined;
		if (this.saving || this.failed) return;
		this.saving = true;
		try {
			while (this.dirty.size) {
				const ids = [...this.dirty];
				this.dirty.clear();
				const saved = ids.map((id) => this.chat.graph.messages[id]).filter((message) =>
					message?.meta?.voice?.call_id === this.callId && message.role === 'user' &&
					message.meta.voice.transcription === 'completed' && !this.covered.has(message.id)
				);
				await this.chat.save(ids);
				if (this.closed) continue;
				for (const message of saved) {
					if (this.chat.graph.messages[message.id]?.content !== message.content) continue;
					this.covered.add(message.id);
					this.saved({
						type: 'bridge.duplex.saved', call_id: this.callId, message_id: message.id,
						item_id: message.meta.voice.input_item_id, transcript: message.content
					});
				}
			}
		} catch {
			this.failed = true;
			this.error();
		} finally {
			this.saving = false;
		}
	}

	commit(event: any) {
		const id = event.item_id;
		if (this.items.has(id)) return;
		const item = this.reserve(id, 'user', event.previous_item_id);
		Object.assign(item.voice, {
			input_item_id: id, input_order: event.bridge_input_order, transcription: 'pending'
		});
		this.render(item, '', true);
		const early = this.early.get(id);
		if (early) {
			this.early.delete(id);
			this.transcription(early);
		}
	}

	transcription(event: any) {
		if (event.type.endsWith('.delta')) return;
		const item = this.items.get(event.item_id);
		if (!item) {
			this.early.set(event.item_id, event);
			return;
		}
		if (item.voice.transcription !== 'pending') return;
		if (event.type.endsWith('.failed')) item.voice.transcription = 'failed';
		else if (event.complete) item.voice.transcription = 'completed';
		else item.voice.transcription = event.transcript ? 'unavailable' : 'empty';
		// A partial multipart transcript must not become speech in a future call.
		this.render(item, item.voice.transcription === 'completed' ? event.transcript : '', true);
	}

	created(response: any) {
		this.inputs.set(response.id, response.metadata.input_item_id);
	}

	assistant(event: any) {
		const snapshot = event.item;
		if (snapshot && (snapshot.type !== 'message' || snapshot.role !== 'assistant')) return;
		const rid = event.response_id ?? snapshot?.response_id;
		const key = rid ? `${rid}:${event.output_index ?? 0}` : undefined;
		const iid = snapshot?.id ?? event.item_id ?? (key && this.outputs.get(key));
		if (key && iid) this.outputs.set(key, iid);
		const known = this.items.has(iid);
		const item = this.reserve(iid, 'assistant', event.previous_item_id, key);
		item.voice.previous_item_id ??= event.previous_item_id;
		if (known && item.voice.response_id === rid &&
			['response.audio.delta', 'response.output_audio.delta'].includes(event.type))
			return;
		if (rid) {
			if (item.voice.response_id && item.voice.response_id !== rid) throw new Error('Conflicting Duplex response');
			item.voice.response_id = rid;
			item.voice.input_item_id = this.inputs.get(rid);
			item.voice.output_index = event.output_index ?? item.voice.output_index;
		}
		const part = (index: number, text: string, transcript: boolean, final: boolean, delta = false) => {
			const parts = transcript ? item.transcript : item.text;
			const previous = parts.get(index);
			if (previous?.final && !final) return;
			// Late snapshots may contain only an earlier prefix of interrupted speech.
			if (previous && !delta && previous.text.startsWith(text) && previous.text.length > text.length) {
				previous.final ||= final;
				return;
			}
			if (!text && !final) return;
			parts.set(index, {
				text: delta ? (previous?.text ?? '') + text : text || previous?.text || '', final
			});
		};
		const final = event.type.endsWith('.done') || snapshot?.status === 'completed';
		if (snapshot) {
			snapshot.content?.forEach((content: any, index: number) => {
				if (typeof content.text === 'string') part(index, content.text, false, final);
				if (typeof content.transcript === 'string') part(index, content.transcript, true, final);
			});
		} else if (event.type.includes('text') || event.type.includes('transcript')) {
			part(event.content_index ?? 0, event.delta ?? event.text ?? event.transcript ?? '',
				event.type.includes('transcript'), final, event.type.endsWith('.delta'));
		}
		this.renderAssistant(item, final);
	}

	private renderAssistant(item: SpeechItem, final: boolean) {
		const voice = item.voice;
		const text = joined(item.text) || joined(item.transcript);
		voice.speech = [{
			item_id: voice.item_id, response_id: voice.response_id, transcript: text,
			interrupted: this.interrupted.has(voice.response_id), model: this.model
		}];
		this.render(item, text, final);
	}

	interrupt(responseId: string) {
		this.interrupted.add(responseId);
		for (const item of [...this.items.values(), ...this.provisional.values()]) {
			if (item.voice.response_id === responseId) this.renderAssistant(item, true);
		}
	}

	end() {
		this.closed = true;
		for (const item of this.items.values()) {
			if (item.voice.transcription === 'pending') {
				item.voice.transcription = 'unavailable';
				this.render(item, '', true);
			}
		}
		clearTimeout(this.timer);
		if (!this.saving) void this.flush();
	}
}
