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
};
