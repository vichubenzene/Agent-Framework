import { FormEvent, useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import { Insights } from "./components/Insights";
import { RecommendationCarousel } from "./components/RecommendationCarousel";
import { Workflow } from "./components/Workflow";
import { api } from "./services/api";
import type { ChatMessage, ChatResponse, SessionSummary } from "./types/api";

const SUGGESTIONS = [
  "Create an invoice for $50",
  "Create and send an invoice for $50",
  "How does invoicing work?",
  "What tools are available for invoices?",
  "How many registered tools are loaded?",
];

export default function App() {
  const [dark, setDark] = useState(true);
  const [activity, setActivity] = useState<string[]>([]);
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
    if (!activeId) return;
    void loadSession(activeId);
  }, [activeId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading, activity]);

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

  async function loadSession(id: string) {
    try {
      const session = await api.getSession(id);
      const loaded = (session.messages || []).map((m, i) => ({
        id: `${id}-${i}`,
        role: m.role === "assistant" ? "assistant" : "user",
        content: m.content,
        payload: m.payload,
      })) as ChatMessage[];
      setMessages(loaded);
      const last = [...loaded].reverse().find((m) => m.role === "assistant" && m.payload);
      setLastResponse(last?.payload || undefined);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load chat");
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
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cannot create chat");
    }
  }

  async function send(text?: string) {
    const content = (text ?? input).trim();
    if (!content || !activeId || loading) return;
    setInput("");
    setError(null);
    setMessages((m) => [...m, { id: crypto.randomUUID(), role: "user", content }]);
    setActivity([]);
    setLoading(true);
    try {
      let payload: ChatResponse | undefined;
      for await (const event of api.chatStream(activeId, content)) {
        if (event.type === "status" && event.text) {
          setActivity((lines) => [...lines, event.text]);
        } else if (event.type === "error") {
          throw new Error(event.detail || "Chat failed");
        } else if (event.type === "done") {
          payload = event.payload;
        }
      }
      if (!payload) throw new Error("The agent did not return a response.");
      setLastResponse(payload);
      setMessages((m) => [
        ...m,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: payload.answer_summary || payload.clarification_question || "Ready.",
          payload,
        },
      ]);
      await refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Chat failed");
    } finally {
      setLoading(false);
      setActivity([]);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void send();
  }

  return (
    <div className="flex min-h-screen bg-zinc-50 text-zinc-900 dark:bg-zinc-950 dark:text-zinc-50">
      <aside className="flex w-72 shrink-0 flex-col border-r border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
        <div className="px-4 py-4">
          <div className="font-semibold">Agent Framework</div>
          <div className="text-xs text-zinc-500">Local Qwen · hybrid retrieval</div>
        </div>
        <button
          className="mx-3 rounded-xl bg-zinc-900 px-3 py-2 text-sm font-medium text-white dark:bg-white dark:text-zinc-900"
          onClick={() => void newChat()}
        >
          New chat
        </button>
        <p className="px-4 pt-3 text-xs text-zinc-500">
          Sessions {sessions.length}/{maxSessions}
        </p>
        <nav className="mt-2 flex-1 space-y-1 overflow-y-auto px-2">
          {sessions.map((s) => (
            <div
              key={s.id}
              className={`group flex items-center rounded-xl px-2 py-2 ${s.id === activeId ? "bg-zinc-100 dark:bg-zinc-800" : ""}`}
            >
              <button className="flex-1 truncate text-left text-sm" onClick={() => setActiveId(s.id)}>
                {s.title}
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
          <div className="text-xs text-zinc-500">
            Tools {String(status.tool_count ?? "—")} · {String(status.retrieval_mode ?? "—")} ·{" "}
            {String(status.ollama_model ?? "qwen3")}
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
            Clear
          </button>
        </header>
        <div className="flex min-h-0 flex-1">
          <section className="flex min-w-0 flex-1 flex-col">
            <div className="flex-1 space-y-4 overflow-y-auto px-6 py-6">
              {!messages.length && !loading ? (
                <div className="mx-auto max-w-2xl">
                  <h1 className="text-2xl font-semibold">Find the right API without dumping the catalog</h1>
                  <p className="mt-2 text-zinc-600 dark:text-zinc-400">
                    Hybrid search shortlists tools, then the agent recommends or plans calls. Responses are from specs, not live
                    APIs.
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
                    className={`inline-block max-w-full rounded-2xl px-4 py-3 text-left ${
                      m.role === "user" ? "bg-zinc-900 text-white dark:bg-white dark:text-zinc-900" : "bg-white shadow-sm dark:bg-zinc-900"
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
                  {m.payload?.clarification_question ? (
                    <p className="mt-2 text-left text-sm text-amber-700">{m.payload.clarification_question}</p>
                  ) : null}
                  {m.payload?.multi_step_plan?.length ? <Workflow steps={m.payload.multi_step_plan} /> : null}
                  {!m.payload?.multi_step_plan?.length && m.payload?.recommended_apis?.length ? (
                    <RecommendationCarousel apis={m.payload.recommended_apis} />
                  ) : null}
                  {m.payload?.system_search ? <SystemSearchView data={m.payload.system_search} /> : null}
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
              {loading ? (
                <div className="mx-auto w-full max-w-3xl rounded-2xl border border-zinc-800 bg-zinc-900/80 px-4 py-3 font-mono text-xs leading-6 text-zinc-400">
                  {activity.length ? (
                    activity.map((line, i) => (
                      <p key={`${i}-${line}`} className={i === activity.length - 1 ? "text-zinc-100" : ""}>
                        {line}
                        {i === activity.length - 1 ? <ThinkingDots /> : null}
                      </p>
                    ))
                  ) : (
                    <p className="inline-flex items-center text-zinc-100">
                      Thinking
                      <ThinkingDots />
                    </p>
                  )}
                </div>
              ) : null}
              {error ? <p className="mx-auto max-w-3xl text-sm text-rose-600">{error}</p> : null}
              <div ref={endRef} />
            </div>
            <form onSubmit={onSubmit} className="border-t border-zinc-200 p-4 dark:border-zinc-800">
              <div className="mx-auto flex max-w-3xl items-end gap-2">
                <textarea
                  className="min-h-[52px] flex-1 resize-none rounded-2xl border border-zinc-200 bg-white px-4 py-3 text-sm dark:border-zinc-700 dark:bg-zinc-900"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask for an API, a plan, docs, or system status"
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
              Trace {insightsOpen ? "▾" : "▸"}
            </button>
            {insightsOpen ? <Insights data={lastResponse} /> : null}
          </aside>
        </div>
      </main>
    </div>
  );
}

function ThinkingDots() {
  return (
    <span className="thinking-dots" aria-hidden="true">
      <span />
      <span />
      <span />
    </span>
  );
}

function SystemSearchView({ data }: { data: unknown }) {
  const payload = data as { matches?: Array<Record<string, unknown>> };
  if (!payload?.matches?.length) return null;
  return (
    <div className="mt-3 rounded-xl bg-white p-3 text-left text-sm dark:bg-zinc-900">
      {payload.matches.map((match, i) => (
        <pre key={i} className="mb-2 max-h-48 overflow-auto rounded-lg bg-zinc-50 p-2 text-xs dark:bg-zinc-800">
          {JSON.stringify(match, null, 2)}
        </pre>
      ))}
    </div>
  );
}
