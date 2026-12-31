import { useState } from "react";
import type { RecommendedApi } from "../types/api";
import { ApiCard } from "./ApiCard";

const RANK_LABELS = ["Highest match", "2nd match", "3rd match"];

export function RecommendationCarousel({ apis }: { apis: RecommendedApi[] }) {
  const items = apis.slice(0, 3);
  const [index, setIndex] = useState(0);
  if (!items.length) return null;

  const current = items[Math.min(index, items.length - 1)];
  const canPrev = index > 0;
  const canNext = index < items.length - 1;

  return (
    <div className="mt-3 min-w-0 max-w-full text-left">
      <div className="mb-2 flex items-center justify-between gap-2">
        <button
          type="button"
          aria-label="Higher match"
          disabled={!canPrev}
          onClick={() => setIndex((i) => Math.max(0, i - 1))}
          className="rounded-lg border border-zinc-200 px-3 py-1 text-sm disabled:opacity-30 dark:border-zinc-700"
        >
          ←
        </button>
        <div className="text-center text-xs font-medium text-zinc-500">
          {RANK_LABELS[index] || `Match ${index + 1}`} · {index + 1} of {items.length}
        </div>
        <button
          type="button"
          aria-label="Lower match"
          disabled={!canNext}
          onClick={() => setIndex((i) => Math.min(items.length - 1, i + 1))}
          className="rounded-lg border border-zinc-200 px-3 py-1 text-sm disabled:opacity-30 dark:border-zinc-700"
        >
          →
        </button>
      </div>
      <ApiCard key={current.tool_id} api={current} />
    </div>
  );
}
