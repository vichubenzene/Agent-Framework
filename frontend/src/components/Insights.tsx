import type { ChatResponse } from "../types/api";

export function Insights({ data, llmMs }: { data?: ChatResponse; llmMs?: number }) {
  const r = data?.retrieved_candidates;
  if (!r) return <p className="text-sm text-zinc-500">No retrieval yet.</p>;
  const scores = Object.entries(r.ranking_scores || {}).slice(0, 8);
  return (
    <div className="space-y-2 text-sm">
      <Row k="Registered tools" v={String(r.total_registered_tools ?? "—")} />
      <Row k="Mode" v={r.retrieval_mode || "—"} />
      <Row k="Semantic candidates" v={String(r.semantic_candidates?.length ?? 0)} />
      <Row k="Keyword candidates" v={String(r.keyword_candidates?.length ?? 0)} />
      <Row k="Shortlist" v={(r.final_shortlist || []).join(", ") || "—"} />
      <Row k="Selected" v={(r.selected || []).join(", ") || "—"} />
      <Row k="Retrieval" v={`${(r.retrieval_latency_ms || 0).toFixed(1)} ms`} />
      <Row k="Embedding" v={`${(r.embedding_latency_ms || 0).toFixed(1)} ms`} />
      <Row k="Total" v={`${(data?.processing_time_ms || 0).toFixed(1)} ms`} />
      {llmMs ? <Row k="LLM (approx)" v={`${llmMs.toFixed(1)} ms`} /> : null}
      <div>
        <div className="text-xs uppercase text-zinc-500">Ranking scores (RRF, not probabilities)</div>
        <ul className="mt-1 space-y-1 font-mono text-xs">
          {scores.map(([id, score]) => (
            <li key={id}>
              {id}: {score.toFixed(4)}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex gap-2">
      <span className="w-40 shrink-0 text-zinc-500">{k}</span>
      <span className="break-all">{v}</span>
    </div>
  );
}
