import { v4 as uuidv4 } from 'uuid';

export type DuplexGraph = { currentId: string | null; messages: Record<string, any> };
export type DuplexChat = {
	graph: DuplexGraph;
	anchor: string | null;
	messages: { role: string; content: string }[];
	changed: () => void;
	save: (takeChanges: () => string[], callId: string) => Promise<void>;
};

type TextPart = { text: string; final: boolean };
type SpeechItem = {
	id: string;
	role: 'assistant' | 'user';
	order: number;
	hidden: boolean;
	hiddenParts: Set<number>;
	voice: Record<string, any>;
	text: Map<number, TextPart>;
	transcript: Map<number, TextPart>;
};

const excludedFlags = ['pending', 'failed', 'incomplete', 'in_progress', 'inProgress', 'error'];

// Live deltas need not be completed to be public.
function hidden(entry: any) {
	return [entry, entry?.meta, entry?.metadata].some((fields) => fields && (
		fields.private || fields.hidden || fields.internal || fields.draft ||
		fields.visible === false || fields.public === false || fields.status === 'draft' ||
		(fields.visibility != null && fields.visibility !== 'public')
	));
}

const publicParts = new Set([
	'text', 'output_text', 'audio', 'output_audio', 'audio_transcript', 'output_audio_transcript'
]);

function excludedPart(part: any) {
	return hidden(part) || (part?.type != null && !publicParts.has(part.type));
}

function isPublicHistoryEntry(entry: any) {
	if (hidden(entry)) return false;
	for (const fields of [entry, entry?.meta, entry?.metadata]) {
		if (!fields) continue;
		if (
			excludedFlags.some((flag) => fields[flag]) ||
			fields.done === false ||
			(fields.status != null && !['completed', 'complete', 'done', 'final'].includes(fields.status))
		) return false;
	}
	return true;
}

function withoutDetails(text: string) {
	let depth = 0;
	let start = 0;
	let result = '';
	// An unclosed block hides the rest, even across content parts and code fences.
	for (const tag of text.matchAll(/<\/?details\b(?:[^>"']|"[^"]*"|'[^']*')*>?/gi)) {
		if (!depth) result += text.slice(start, tag.index);
		if (tag[0].startsWith('</')) depth = Math.max(0, depth - 1);
		else depth++;
		start = tag.index + tag[0].length;
	}
	return (depth ? result : result + text.slice(start)).trim();
}

export function publicDuplexMessages(messages: any[]) {
	return messages.flatMap((message) => {
		if (!['assistant', 'user'].includes(message?.role) || !isPublicHistoryEntry(message)) return [];
		if (message.type && !['message', 'text'].includes(message.type)) return [];
		if (message.bridgeCancelled || message.bridgeStopping) return [];
		const voice = message.meta?.voice;
		if (
			message.role === 'user' &&
			voice?.transcription !== undefined &&
			voice.transcription !== 'completed'
		) return [];
		if (
			voice?.status !== undefined &&
			!['completed', 'interrupted', 'cancelled', 'canceled'].includes(voice.status)
		) return [];

		let hasStructuredText = false;
		const lines: string[] = [];
		for (const item of Array.isArray(message.output) ? message.output : []) {
			if (item?.type !== 'message') continue;
			const parts = typeof item.content === 'string' ? [{ text: item.content }] : item.content;
			if (!Array.isArray(parts)) continue;
			const eligible = isPublicHistoryEntry(item) && (!item.role || item.role === message.role);
			let line = '';
			for (const part of parts) {
				if (part?.text == null || part.text === '') continue;
				// The backend can flatten even excluded parts into message.content.
				hasStructuredText = true;
				if (!eligible || typeof part.text !== 'string' || !isPublicHistoryEntry(part)) continue;
				if (part.type && !['text', 'input_text', 'output_text'].includes(part.type)) continue;
				line += part.text;
			}
			if (line.trim()) lines.push(line);
		}
		const text = hasStructuredText ? lines.join('\n') : message.content;
		const content = typeof text === 'string' ? withoutDetails(text) : '';
		return content ? [{ role: message.role, content }] : [];
	});
}

export function duplexHistory(messages: { role: string; content: string }[]) {
	let budget = 64000;
	return messages.slice(-100).reverse().flatMap(({ role, content }) => {
		if (!['assistant', 'user'].includes(role) || !content.trim() || !budget) return [];
		const text = content.slice(0, Math.min(budget, 32000));
		budget -= text.length;
		return [{ role, content: text }];
	}).reverse();
}

function joined(item: SpeechItem) {
	const indices = new Set([...item.text.keys(), ...item.transcript.keys()]);
	return [...indices].sort((a, b) => a - b)
		.map((index) => {
			const text = item.text.get(index)?.text;
			return text?.trim() ? text : item.transcript.get(index)?.text ?? '';
		})
		.join('');
}

// Commits and response creation share a clock. Only visible items enter the graph.
export class DuplexHistory {
	private items = new Map<string, SpeechItem>();
	private inputs = new Map<string, string>();
	private outputs = new Map<string, string>();
	private responseOrder = new Map<string, number>();
	private hiddenResponses = new Set<string>();
	private timeline: SpeechItem[] = [];
	private sequence = 0;
	private provisional = new Map<string, SpeechItem>();
	private early = new Map<string, any>();
	private interrupted = new Set<string>();
	private terminalStatus = new Map<string, string>();
	private dirty = new Set<string>();
	private timer?: ReturnType<typeof setTimeout>;
	private saving = false;
	private closed = false;
	private failed = false;

	constructor(
		private chat: DuplexChat,
		private callId: string,
		private sessionId: string,
		private model: string,
		private error: () => void
	) {}

	private reserve(itemId: string | undefined, role: 'assistant' | 'user', previous?: string, slot?: string) {
		const pending = slot && this.provisional.get(slot);
		const existing = itemId && this.items.get(itemId);
		if (pending && existing && itemId && existing.role === role && existing.voice.output_index == null &&
			!this.chat.graph.messages[existing.id]) {
			// An ID-only snapshot can precede the event linking that ID to its
			// provisional slot. Keep the preview UUID and apply the snapshot to it.
			pending.hidden ||= existing.hidden;
			for (const index of existing.hiddenParts) {
				pending.hiddenParts.add(index);
				pending.text.delete(index);
				pending.transcript.delete(index);
			}
			for (const [index, part] of existing.text) {
				if (!pending.hiddenParts.has(index)) pending.text.set(index, part);
			}
			for (const [index, part] of existing.transcript) {
				if (!pending.hiddenParts.has(index)) pending.transcript.set(index, part);
			}
			this.items.delete(itemId);
		} else if (existing) {
			if (pending || existing.role !== role)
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
		const voice = {
			duplex: true, model: this.model, call_id: this.callId, session_id: this.sessionId,
			item_id: itemId, previous_item_id: previous
		};
		const item: SpeechItem = {
			id: uuidv4(), role, order: ++this.sequence, voice, hidden: false,
			hiddenParts: new Set(), text: new Map(), transcript: new Map()
		};
		if (itemId) this.items.set(itemId, item);
		else this.provisional.set(slot!, item);
		return item;
	}

	private insert(item: SpeechItem) {
		const graph = this.chat.graph;
		const { id, role, voice } = item;
		let position = this.timeline.length;
		while (position) {
			const before = this.timeline[position - 1];
			if (before.order < item.order || (before.order === item.order &&
				before.voice.output_index <= voice.output_index)) break;
			position--;
		}
		const parentId = this.timeline[position - 1]?.id ?? this.chat.anchor;
		const next = this.timeline[position];
		const successor = next && graph.messages[next.id];
		if (next && (successor?.id !== next.id || successor.meta?.voice?.call_id !== this.callId ||
			successor.parentId !== parentId)) throw new Error('Duplex conversation branch changed');
		if (parentId) {
			// Patch only the local link. The server rebuilds children from parentId.
			const parent = graph.messages[parentId];
			const children = parent.childrenIds ?? [];
			const childrenIds = next && children.includes(next.id)
				? children.map((child: string) => child === next.id ? id : child)
				: [...children, id];
			graph.messages[parentId] = { ...parent, childrenIds };
		}
		if (next) {
			graph.messages[next.id] = { ...successor, parentId: id };
			this.dirty.add(next.id);
		}
		// done=false belongs to backend completion streams, which reject history patches.
		graph.messages[id] = {
			id, role, parentId, childrenIds: next ? [next.id] : [], content: '', done: true, meta: { voice },
			timestamp: Math.floor(Date.now() / 1000),
			...(role === 'assistant' ? { model: this.model, modelName: this.model, modelIdx: 0 } : {})
		};
		if (!next && graph.currentId === parentId) graph.currentId = id;
		this.timeline.splice(position, 0, item);
	}

	private render(item: SpeechItem, content: string, immediate = false) {
		const messages = this.chat.graph.messages;
		if (!messages[item.id] && !this.timeline.includes(item)) {
			// Chat creation can serialize the entire graph, not just dirty messages.
			if (item.role === 'assistant' && (!item.voice.item_id || !this.responseOrder.has(item.voice.response_id) ||
				item.voice.output_index == null || !content.trim())) return;
			this.insert(item);
		}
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
				// Capture IDs with their latest graph values after any queued write or
				// chat creation. A late parent and its successor must travel together.
				await this.chat.save(() => {
					const ids = [...this.dirty];
					this.dirty.clear();
					return ids;
				}, this.callId);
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

	created(event: any) {
		const response = event.response;
		this.inputs.set(response.id, response.metadata.input_item_id);
		this.responseOrder.set(response.id, ++this.sequence);
		if (hidden(response) || hidden(event) || hidden(event.event)) this.hiddenResponses.add(response.id);
		response.output?.forEach((item: any, position: number) => {
			this.assistant({ type: event.type, response_id: response.id, item, output_index: item.output_index ?? position });
		});
	}

	assistant(event: any) {
		const snapshot = event.item;
		if (snapshot && (snapshot.type !== 'message' || snapshot.role !== 'assistant') && !hidden(snapshot)) return;
		const itemId = snapshot?.id ?? event.item_id;
		if (event.item_id != null && event.item_id !== itemId) throw new Error('Conflicting Duplex item identity');
		const existing = this.items.get(itemId);
		const rid = event.response_id ?? snapshot?.response_id ?? existing?.voice.response_id;
		const index = event.output_index ?? snapshot?.output_index ?? existing?.voice.output_index;
		const key = rid && (index != null || !event.type.startsWith('conversation.'))
			? `${rid}:${index ?? 0}` : undefined;
		const bound = key && this.outputs.get(key);
		if ((bound && itemId && bound !== itemId) ||
			(existing?.voice.output_index != null && existing.voice.output_index !== index) ||
			(existing?.voice.response_id && existing.voice.response_id !== rid))
			throw new Error('Conflicting Duplex output ownership');
		const iid = itemId ?? bound;
		if (key && iid) this.outputs.set(key, iid);
		const item = this.reserve(iid, 'assistant', event.previous_item_id, key);
		item.voice.previous_item_id ??= event.previous_item_id;
		if (rid) {
			if (item.voice.response_id && item.voice.response_id !== rid) throw new Error('Conflicting Duplex response');
			item.voice.response_id = rid;
			item.voice.input_item_id = this.inputs.get(rid);
			item.voice.output_index = key ? index ?? 0 : undefined;
			item.order = this.responseOrder.get(rid) ?? item.order;
		}
		const contentIndex = event.content_index ?? 0;
		const suppress = (index: number) => {
			// A later snapshot can revoke both representations of a preview.
			item.hiddenParts.add(index);
			item.text.delete(index);
			item.transcript.delete(index);
		};
		const restricted = hidden(event) || hidden(event.event);
		if (hidden(snapshot) || (snapshot && restricted) || this.hiddenResponses.has(rid))
			item.hidden = true;
		if (item.hidden) {
			this.renderAssistant(item, true);
			return false;
		}
		if (restricted || [event.part, event.content_part, event.content, event.delta].some(excludedPart))
			suppress(contentIndex);
		if (event.type === 'response.audio.delta' || event.type === 'response.output_audio.delta') {
			if (item.hiddenParts.has(contentIndex) || (item.text.size + item.transcript.size &&
				(item !== existing || !this.chat.graph.messages[item.id])))
				this.renderAssistant(item, true);
			return !!key && this.responseOrder.has(rid) && !item.hiddenParts.has(contentIndex);
		}
		const part = (index: number, text: string, transcript: boolean, final: boolean, delta = false) => {
			if (item.hiddenParts.has(index) || typeof text !== 'string') return;
			// Stop can race a delta already on the wire. Still apply revocations and finals.
			if (event.type.endsWith('.delta') && this.interrupted.has(rid)) return;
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
		const single = event.part ?? event.content_part;
		if (snapshot || single) {
			const contents = snapshot ? snapshot.content : [single];
			contents?.forEach((content: any, position: number) => {
				const index = snapshot ? content?.content_index ?? position : contentIndex;
				if (!content || typeof content !== 'object') return;
				if (excludedPart(content)) return suppress(index);
				if (typeof content.text === 'string') part(index, content.text, false, final);
				if (typeof content.transcript === 'string') part(index, content.transcript, true, final);
			});
		} else if (event.type.includes('text') || event.type.includes('transcript')) {
			part(event.content_index ?? 0, event.delta ?? event.text ?? event.transcript ?? '',
				event.type.includes('transcript'), final, event.type.endsWith('.delta'));
		}
		this.renderAssistant(item, final || item.hiddenParts.size > 0);
	}

	private renderAssistant(item: SpeechItem, final: boolean) {
		const voice = item.voice;
		// Item text can finish before generation, or arrive after response.done.
		const interrupted = this.interrupted.has(voice.response_id);
		if (item.hidden || this.hiddenResponses.has(voice.response_id)) {
			item.hidden = true;
			item.text.clear();
			item.transcript.clear();
		}
		const fallback = interrupted ? 'interrupted' : this.closed ? 'incomplete' : 'in_progress';
		voice.status = this.terminalStatus.get(voice.response_id) ?? fallback;
		const text = joined(item);
		voice.speech = [{
			item_id: voice.item_id, response_id: voice.response_id, transcript: text,
			interrupted, model: this.model
		}];
		this.render(item, text, final);
	}

	finish(event: any) {
		const { id: responseId, status, output } = event.response;
		if (hidden(event) || hidden(event.event) || hidden(event.response)) this.hiddenResponses.add(responseId);
		this.terminalStatus.set(responseId, status);
		output.forEach((item: any, position: number) => {
			this.assistant({ type: event.type, response_id: responseId, item, output_index: item.output_index ?? position });
		});
		this.refreshResponse(responseId);
	}

	interrupt(responseId: string) {
		this.interrupted.add(responseId);
		this.refreshResponse(responseId);
	}

	private refreshResponse(responseId: string) {
		for (const item of [...this.items.values(), ...this.provisional.values()]) {
			if (item.voice.response_id === responseId) this.renderAssistant(item, true);
		}
	}

	end() {
		this.closed = true;
		for (const item of [...this.items.values(), ...this.provisional.values()]) {
			if (item.voice.transcription === 'pending') {
				item.voice.transcription = 'unavailable';
				this.render(item, '', true);
			} else if (item.voice.status === 'in_progress') {
				this.renderAssistant(item, true);
			}
		}
		clearTimeout(this.timer);
		if (!this.saving) void this.flush();
	}
}
