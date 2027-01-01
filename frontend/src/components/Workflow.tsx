import type { PlanStep } from "../types/api";

export function Workflow({ steps }: { steps: PlanStep[] }) {
  if (!steps?.length) return null;
  return (
    <ol className="mt-3 space-y-3 text-left">
      {steps.map((step) => (
        <li key={step.step} className="min-w-0 rounded-2xl border border-zinc-200 p-4 dark:border-zinc-700">
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex h-7 w-7 items-center justify-center rounded-full bg-zinc-900 text-xs text-white dark:bg-white dark:text-zinc-900">
              {step.step}
            </span>
            <strong>{step.api_name}</strong>
            <span className="text-xs font-semibold text-zinc-500">{step.http_method}</span>
          </div>
          <p className="mt-1 break-all font-mono text-xs">{step.endpoint}</p>
          {step.depends_on?.length ? (
            <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-400">
              Depends on step {step.depends_on.join(", ")}
              {step.output_ref ? ` (${step.output_ref})` : ""}
            </p>
          ) : null}
          {step.request_body ? (
            <pre className="mt-2 max-h-40 overflow-auto rounded-lg bg-zinc-50 p-2 font-mono text-xs dark:bg-zinc-800">
              {JSON.stringify(step.request_body, null, 2)}
            </pre>
          ) : null}
          {step.expected_status_code ? (
            <p className="mt-2 text-sm">Expected status {step.expected_status_code} (from spec, not executed)</p>
          ) : null}
          {step.missing_parameters?.length ? (
            <p className="mt-1 text-sm text-amber-700">Missing: {step.missing_parameters.join(", ")}</p>
          ) : null}
        </li>
      ))}
    </ol>
  );
}
