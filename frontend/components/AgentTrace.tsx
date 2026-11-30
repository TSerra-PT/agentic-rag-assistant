"use client";

import { useState } from "react";

import type { AgentStep } from "@/lib/api";

export function AgentTrace({ steps, live }: { steps: AgentStep[]; live?: boolean }) {
  const [open, setOpen] = useState(true);

  if (steps.length === 0) return null;
  const searches = steps.filter((step) => step.kind === "tool_call").length;

  return (
    <div className="mt-3 border border-line bg-paper-2/70">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        className="flex w-full items-center justify-between px-3 py-2 text-left font-mono text-[11px] uppercase tracking-[0.14em] text-mute"
        aria-expanded={open}
      >
        <span>
          {open ? "▾" : "▸"} Agent trace · {searches} search{searches === 1 ? "" : "es"}
        </span>
        <span>{live ? "running" : "done"}</span>
      </button>
      {open ? (
        <ol className="space-y-2 border-t border-line px-3 py-3">
          {steps.map((step, index) => (
            <li key={`${step.kind}-${index}`} className="font-mono text-xs leading-relaxed text-ink">
              {step.kind === "tool_call" ? (
                <>
                  <span className="text-moss">{step.tool_name}</span>
                  <span className="text-mute"> query=</span>
                  <span>{JSON.stringify(step.arguments?.query ?? step.arguments ?? "")}</span>
                </>
              ) : (
                <span className="text-mute">{step.summary || "No passages."}</span>
              )}
            </li>
          ))}
        </ol>
      ) : null}
    </div>
  );
}
