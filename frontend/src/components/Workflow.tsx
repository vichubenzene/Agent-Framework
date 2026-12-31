import type { PlanStep } from "../types/api";

export function Workflow({ steps }: { steps: PlanStep[] }) {
  if (!steps?.length) return null;
  return (
    <ol className="space-y-3">
      {steps.map((step) => (
        <li key={step.step} className="rounded-2xl border border-zinc-200 p-4 dark:border-zinc-700">
          <div className="flex items-center gap-2">
            <span className="flex h-7 w-7 items-center justify-center rounded-full bg-zinc-900 text-xs text-white dark:bg-white dark:text-zinc-900">
              {step.step}
            </span>
            <strong>{step.api_name}</strong>
            <span className="text-xs text-zinc-500">{step.http_method}</span>
            <span className={`ml-auto text-xs ${step.ready ? "text-emerald-600" : "text-amber-600"}`}>
              {step.ready ? "Ready (not executed)" : "Not ready"}
            </span>
          </div>
          <p className="mt-1 font-mono text-xs">{step.endpoint}</p>
          {step.depends_on?.length ? (
            <p className="mt-2 text-sm">
              Depends on step {step.depends_on.join(", ")} via {step.output_ref}
            </p>
          ) : null}
          <p className="mt-1 text-sm text-zinc-600 dark:text-zinc-400">{step.expected_output}</p>
          {step.missing_parameters?.length ? (
            <p className="text-sm text-amber-700">Missing: {step.missing_parameters.join(", ")}</p>
          ) : null}
        </li>
      ))}
    </ol>
  );
}
