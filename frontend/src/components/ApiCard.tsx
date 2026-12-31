import type { RecommendedApi } from "../types/api";
import { useState } from "react";
import { firstParagraph, htmlToPlain } from "../lib/specText";

const methodColor: Record<string, string> = {
  GET: "bg-emerald-600",
  POST: "bg-sky-600",
  PUT: "bg-amber-600",
  PATCH: "bg-orange-600",
  DELETE: "bg-rose-600",
};

function copy(text: string) {
  void navigator.clipboard.writeText(text);
}

export function ApiCard({ api }: { api: RecommendedApi }) {
  const [open, setOpen] = useState(false);
  const [showFull, setShowFull] = useState(false);
  const description = htmlToPlain(api.description || "");
  const preview = firstParagraph(description);
  const long = description.length > preview.length;
  return (
    <article className="min-w-0 overflow-hidden rounded-2xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-700 dark:bg-zinc-900">
      <div className="flex flex-wrap items-center gap-2">
        <span className={`rounded px-2 py-0.5 text-xs font-semibold text-white ${methodColor[api.http_method] || "bg-zinc-600"}`}>
          {api.http_method}
        </span>
        <h3 className="font-semibold">{api.api_name}</h3>
        <span className="text-xs text-zinc-500">{api.service}</span>
      </div>
      <p className="mt-2 break-all font-mono text-sm text-zinc-700 dark:text-zinc-300">{api.endpoint}</p>
      {description ? (
        <div className="mt-2 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
          <p className="whitespace-pre-wrap">{showFull ? description : preview}</p>
          {long ? (
            <button
              type="button"
              className="mt-1 text-xs font-medium text-sky-700 dark:text-sky-400"
              onClick={() => setShowFull((v) => !v)}
            >
              {showFull ? "Show less" : "Show full description"}
            </button>
          ) : null}
        </div>
      ) : null}
      <p className="mt-2 text-sm">
        <span className="font-medium">Why selected: </span>
        {api.selection_explanation}
      </p>
      <div className="mt-3 grid min-w-0 gap-2 text-sm">
        <RequiredParams required={api.required_parameters || []} missing={api.missing_parameters || []} />
        <Row label="Extracted" value={JSON.stringify(api.extracted_parameters || {}, null, 2)} mono />
        <Row label="Headers" value={JSON.stringify(api.headers || {}, null, 2)} mono copyable />
        <Row label="Body" value={JSON.stringify(api.request_body ?? {}, null, 2)} mono copyable />
        <Row
          label="Expected status"
          value={
            api.expected_status_code
              ? `${api.expected_status_code} (${api.response_source})`
              : "Not documented"
          }
        />
        <p className="text-xs text-zinc-500">{api.response_note}</p>
      </div>
      <div className="mt-3">
        <div className="mb-1 flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-wide text-zinc-500">Example cURL</span>
          <button className="text-xs text-sky-700 dark:text-sky-400" onClick={() => copy(api.example_curl)}>
            Copy
          </button>
        </div>
        <pre className="max-h-40 overflow-auto rounded-lg bg-zinc-950 p-3 text-xs text-zinc-100">{api.example_curl}</pre>
      </div>
      <button className="mt-3 text-sm text-zinc-500" onClick={() => setOpen(!open)}>
        {open ? "Hide" : "Show"} technical details
      </button>
      {open ? (
        <pre className="mt-2 max-h-56 overflow-auto rounded-lg bg-zinc-100 p-3 text-xs dark:bg-zinc-800">
          {JSON.stringify(
            {
              tool_id: api.tool_id,
              expected_response_body: api.expected_response_body,
              optional_parameters: api.optional_parameters,
              risk: api.risk,
            },
            null,
            2,
          )}
        </pre>
      ) : null}
    </article>
  );
}

function RequiredParams({ required, missing }: { required: string[]; missing: string[] }) {
  const missingSet = new Set(missing);
  const names = required.length ? required : missing;
  return (
    <div>
      <span className="text-xs font-medium uppercase tracking-wide text-zinc-500">Required</span>
      {!names.length ? (
        <p className="text-sm">none</p>
      ) : (
        <ul className="mt-1 flex flex-wrap gap-1.5">
          {names.map((name) => {
            const isMissing = missingSet.has(name);
            return (
              <li
                key={name}
                className="inline-flex max-w-full items-center gap-1 rounded-md bg-zinc-100 px-2 py-1 font-mono text-xs text-zinc-800 dark:bg-zinc-800 dark:text-zinc-200"
              >
                <span className="break-all">{name}</span>
                {isMissing ? <MissingHint /> : null}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function MissingHint() {
  return (
    <span className="group relative inline-flex shrink-0">
      <span
        className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-200"
        aria-label="Missing"
        title="Missing"
      >
        <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" aria-hidden="true">
          <circle cx="8" cy="8" r="6.25" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <path d="M8 5v4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          <circle cx="8" cy="11" r="0.8" fill="currentColor" />
        </svg>
      </span>
      <span className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 -translate-x-1/2 whitespace-nowrap rounded bg-amber-800 px-1.5 py-0.5 text-[10px] font-medium text-amber-50 opacity-0 shadow-sm transition-opacity group-hover:opacity-100 group-focus-within:opacity-100">
        Missing
      </span>
    </span>
  );
}

function Row({
  label,
  value,
  mono,
  copyable,
}: {
  label: string;
  value: string;
  mono?: boolean;
  copyable?: boolean;
}) {
  return (
    <div className="min-w-0">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wide text-zinc-500">{label}</span>
        {copyable ? (
          <button className="shrink-0 text-xs text-sky-700 dark:text-sky-400" onClick={() => copy(value)}>
            Copy
          </button>
        ) : null}
      </div>
      <pre
        className={`mt-1 max-h-48 overflow-auto rounded-lg bg-zinc-50 p-2 dark:bg-zinc-800 ${
          mono ? "whitespace-pre font-mono text-xs" : "whitespace-pre-wrap text-sm"
        }`}
      >
        {value}
      </pre>
    </div>
  );
}
