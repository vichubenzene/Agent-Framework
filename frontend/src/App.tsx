import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import Markdown from "react-markdown";
import { Insights } from "./components/Insights";
import { RecommendationCarousel } from "./components/RecommendationCarousel";
import { Workflow } from "./components/Workflow";
import { api } from "./services/api";
import type { ChatMessage, ChatResponse, SessionSummary } from "./types/api";

const SUGGESTIONS = [
  "Create an invoice for $50",
  "What invoice APIs are available?",
  "How does PayPal invoicing work?",
  "Create and send an invoice for $50 to a customer",
  "Search open customer disputes",
];

export default function App() {
  const [dark, setDark] = useState(false);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [maxSessions, setMaxSessions] = useState(5);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [insightsOpen, setInsightsOpen] = useState(true);
  const [lastResponse, setLastResponse] = useState<ChatResponse | undefined>();
  const [status, setStatus] = useState<Record<string, unknown>>({});
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    void bootstrap();
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function bootstrap() {
    try {
      setStatus(await api.status());
      const listed = await api.sessions();
      setMaxSessions(listed.max);
      setSessions(listed.sessions);
      if (listed.sessions.length) {
        setActiveId(listed.sessions[0].id);
      } else {
        const created = await api.createSession();
        setSessions([created]);
        setActiveId(created.id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to reach backend");
    }
  }

  async function refreshSessions() {
    const listed = await api.sessions();
    setSessions(listed.sessions);
    setMaxSessions(listed.max);
  }

  async function newChat() {
    setError(null);
    try {
      const created = await api.createSession();
      await refreshSessions();
      setActiveId(created.id);
      setMessages([]);
      setLastResponse(undefined);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cannot create chat");
    }
  }

  async function send(text?: string) {
    const content = (text ?? input).trim();
    if (!content || !activeId || loading) return;
    setInput("");
    setError(null);
    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", content };
    setMessages((m) => [...m, userMsg]);
    setLoading(true);
    try {
      const payload = await api.chat(activeId, content);
      setLastResponse(payload);
      setMessages((m) => [
        ...m,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: payload.answer_summary || payload.clarification_question || "Recommendation ready.",
          payload,
        },
      ]);
      await refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Chat failed");
    } finally {
      setLoading(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void send();
  }

  const sessionCount = sessions.length;

  return (
    <div className="flex min-h-screen bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-50">
      <aside className="flex w-72 shrink-0 flex-col border-r border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
        <div className="flex items-center gap-2 px-4 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-zinc-900 text-sm font-bold text-white dark:bg-white dark:text-zinc-900">
            AR
          </div>
          <div>
            <div className="font-semibold">Agentic Recommender</div>
            <div className="text-xs text-zinc-500">Local Qwen3 · hybrid retrieval</div>
          </div>
        </div>
        <button
          className="mx-3 rounded-xl bg-zinc-900 px-3 py-2 text-sm font-medium text-white dark:bg-white dark:text-zinc-900"
          onClick={() => void newChat()}
        >
          New chat
        </button>
        <p className="px-4 pt-3 text-xs text-zinc-500">
          Sessions {sessionCount}/{maxSessions}
        </p>
        <nav className="mt-2 flex-1 space-y-1 overflow-y-auto px-2">
          {sessions.map((s) => (
            <div
              key={s.id}
              className={`group flex items-center rounded-xl px-2 py-2 ${s.id === activeId ? "bg-zinc-100 dark:bg-zinc-800" : ""}`}
            >
              <button
                className="flex-1 truncate text-left text-sm"
                onClick={() => {
                  setActiveId(s.id);
                  setMessages([]);
                  setLastResponse(undefined);
                }}
              >
                {s.title}
              </button>
              <button
                className="hidden text-xs text-zinc-500 group-hover:inline"
                onClick={async () => {
                  const title = prompt("Rename chat", s.title);
                  if (!title) return;
                  await api.renameSession(s.id, title);
                  await refreshSessions();
                }}
              >
                Rename
              </button>
              <button
                className="ml-1 hidden text-xs text-rose-600 group-hover:inline"
                onClick={async () => {
                  await api.deleteSession(s.id);
                  await refreshSessions();
                  if (activeId === s.id) {
                    setActiveId(null);
                    setMessages([]);
                  }
                }}
              >
                Delete
              </button>
            </div>
          ))}
        </nav>
        <button className="m-3 rounded-lg border border-zinc-200 px-3 py-2 text-sm dark:border-zinc-700" onClick={() => setDark(!dark)}>
          {dark ? "Light theme" : "Dark theme"}
        </button>
      </aside>
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-zinc-200 px-6 py-3 dark:border-zinc-800">
          <div>
            <div className="text-sm font-medium">API recommendation mode — no external API operations are executed.</div>
            <div className="text-xs text-zinc-500">
              Tools: {String(status.tool_count ?? "—")} · Retrieval: {String(status.retrieval_mode ?? "—")} · LLM:{" "}
              {String(status.ollama_model ?? "qwen3")}
            </div>
          </div>
          <button
            className="text-sm text-zinc-500"
            onClick={async () => {
              if (!activeId) return;
              await api.clearSession(activeId);
              setMessages([]);
              setLastResponse(undefined);
            }}
          >
            Clear conversation
          </button>
        </header>
        <div className="flex min-h-0 flex-1">
          <section className="flex min-w-0 flex-1 flex-col">
            <div className="flex-1 space-y-4 overflow-y-auto px-6 py-6">
              {!messages.length && !loading ? (
                <div className="mx-auto max-w-2xl">
                  <h1 className="text-2xl font-semibold">Recommend the right API, even at 1,000 tools</h1>
                  <p className="mt-2 text-zinc-600 dark:text-zinc-400">
                    Hybrid search shortlists a handful of schemas for the local Qwen model. Results are documented or
                    illustrative — never live PayPal executions.
                  </p>
                  <div className="mt-4 flex flex-wrap gap-2">
                    {SUGGESTIONS.map((q) => (
                      <button
                        key={q}
                        className="rounded-full border border-zinc-200 px-3 py-1 text-sm dark:border-zinc-700"
                        onClick={() => void send(q)}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
              {messages.map((m) => (
                <div key={m.id} className={`mx-auto w-full min-w-0 max-w-3xl ${m.role === "user" ? "text-right" : ""}`}>
                  <div
                    className={`inline-block rounded-2xl px-4 py-3 text-left ${
                      m.role === "user"
                        ? "bg-zinc-900 text-white dark:bg-white dark:text-zinc-900"
                        : "bg-white shadow-sm dark:bg-zinc-900"
                    }`}
                  >
                    {m.role === "assistant" ? (
                      <div className="prose-chat text-sm">
                        <Markdown>{m.content}</Markdown>
                      </div>
                    ) : (
                      <div className="whitespace-pre-wrap text-sm">{m.content}</div>
                    )}
                  </div>
                  {m.payload?.recommended_apis?.length ? (
                    <RecommendationCarousel apis={m.payload.recommended_apis} />
                  ) : null}
                  {m.payload?.multi_step_plan?.length ? (
                    <div className="mt-3 text-left">
                      <h4 className="mb-2 text-sm font-medium">Multi-step plan (not executed)</h4>
                      <Workflow steps={m.payload.multi_step_plan} />
                    </div>
                  ) : null}
                  {m.payload?.knowledge_hits?.length ? (
                    <div className="mt-3 rounded-xl bg-white p-3 text-left text-sm dark:bg-zinc-900">
                      {m.payload.knowledge_hits.map((hit, i) => (
                        <p key={i} className="mb-2">
                          <span className="font-medium">{hit.document_name}</span>
                          {hit.page ? ` p.${hit.page}` : ""}: {hit.excerpt}
                        </p>
                      ))}
                    </div>
                  ) : null}
                </div>
              ))}
              {loading ? <p className="mx-auto max-w-3xl text-sm text-zinc-500">Selecting tools…</p> : null}
              {error ? <p className="mx-auto max-w-3xl text-sm text-rose-600">{error}</p> : null}
              <div ref={endRef} />
            </div>
            <form onSubmit={onSubmit} className="border-t border-zinc-200 p-4 dark:border-zinc-800">
              <div className="mx-auto flex max-w-3xl items-end gap-2">
                <textarea
                  className="min-h-[52px] flex-1 resize-none rounded-2xl border border-zinc-200 bg-white px-4 py-3 text-sm dark:border-zinc-700 dark:bg-zinc-900"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask for an API, a workflow, or a docs question"
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      void send();
                    }
                  }}
                />
                <button
                  type="submit"
                  disabled={loading}
                  className="rounded-2xl bg-zinc-900 px-4 py-3 text-sm font-medium text-white disabled:opacity-50 dark:bg-white dark:text-zinc-900"
                >
                  Send
                </button>
              </div>
            </form>
          </section>
          <aside className="hidden w-80 shrink-0 border-l border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900 lg:block">
            <button className="mb-3 text-sm font-medium" onClick={() => setInsightsOpen(!insightsOpen)}>
              Retrieval insights {insightsOpen ? "▾" : "▸"}
            </button>
            {insightsOpen ? <Insights data={lastResponse} /> : null}
          </aside>
        </div>
      </main>
    </div>
  );
}
