"use client";

import type { Citation } from "@/lib/api";

export function Sources({ citations, active }: { citations: Citation[]; active: number | null }) {
  if (citations.length === 0) return null;
  return (
    <section className="mt-4">
      <h3 className="font-mono text-[11px] uppercase tracking-[0.16em] text-mute">Sources</h3>
      <ol className="mt-2 space-y-2">
        {citations.map((citation) => (
          <li
            key={citation.chunk_id}
            id={`source-${citation.index}`}
            className={`border-l-2 bg-card px-3 py-2 ${active === citation.index ? "border-moss" : "border-line"}`}
          >
            <p className="font-mono text-[11px] text-moss">
              {citation.index} · {citation.document_title}
              {citation.heading ? ` · ${citation.heading}` : ""} · {citation.score.toFixed(2)}
            </p>
            <p className="mt-1 line-clamp-4 text-sm leading-6 text-ink/80">{citation.content}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
