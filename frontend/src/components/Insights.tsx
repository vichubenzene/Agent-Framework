import type { ChatResponse } from "../types/api";

export function Insights({ data }: { data?: ChatResponse }) {
  const r = data?.retrieved_candidates;
  if (!data) return <p className="text-sm text-zinc-500">No request yet.</p>;
  const scores = Object.entries(r?.ranking_scores || {}).slice(0, 6);
  return (
    <div className="space-y-2 text-sm">
      <Row k="Type" v={data.request_type || "—"} />
      <Row k="Mode" v={r?.retrieval_mode || "—"} />
      <Row k="Shortlist" v={(r?.final_shortlist || []).slice(0, 5).join(", ") || "—"} />
      <Row k="Retrieval" v={`${(r?.retrieval_latency_ms || 0).toFixed(0)} ms`} />
      {scores.length ? (
        <ul className="space-y-1 font-mono text-xs text-zinc-500">
          {scores.map(([id, score]) => (
            <li key={id}>
              {id}: {score.toFixed(3)}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex gap-2">
      <span className="w-24 shrink-0 text-zinc-500">{k}</span>
      <span className="break-all">{v}</span>
    </div>
  );
}
