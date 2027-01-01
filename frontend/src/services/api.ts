import type { ChatMessage, ChatResponse, SessionSummary } from "../types/api";

const BASE = "";

async function parse<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = (data as { detail?: string }).detail || res.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data as T;
}

export const api = {
  status: () => fetch(`${BASE}/api/system/status`).then(parse<Record<string, unknown>>),
  sessions: () => fetch(`${BASE}/api/sessions`).then(parse<{ count: number; max: number; sessions: SessionSummary[] }>),
  createSession: (title?: string) =>
    fetch(`${BASE}/api/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    }).then(parse<SessionSummary>),
  renameSession: (id: string, title: string) =>
    fetch(`${BASE}/api/sessions/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    }).then(parse<SessionSummary>),
  deleteSession: (id: string) => fetch(`${BASE}/api/sessions/${id}`, { method: "DELETE" }).then(parse<{ status: string }>),
  clearSession: (id: string) => fetch(`${BASE}/api/sessions/${id}/clear`, { method: "POST" }).then(parse<SessionSummary>),
  getSession: (id: string) =>
    fetch(`${BASE}/api/sessions/${id}`).then(
      parse<SessionSummary & { messages: ChatMessage[] }>,
    ),
  chat: (session_id: string, message: string) =>
    fetch(`${BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id, message }),
    }).then(parse<ChatResponse>),
  chatStream: async function* (session_id: string, message: string): AsyncGenerator<ChatStreamEvent> {
    const res = await fetch(`${BASE}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ session_id, message }),
    });
    if (!res.ok || !res.body) {
      const data = await res.json().catch(() => ({}));
      const detail = (data as { detail?: string }).detail || res.statusText;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const chunks = buf.split("\n\n");
      buf = chunks.pop() || "";
      for (const chunk of chunks) {
        const line = chunk.split("\n").find((entry) => entry.startsWith("data: "));
        if (!line) continue;
        yield JSON.parse(line.slice(6)) as ChatStreamEvent;
      }
    }
  },
};

export type ChatStreamEvent =
  | { type: "status"; text: string }
  | { type: "done"; payload: ChatResponse }
  | { type: "error"; detail?: string; status?: number };
