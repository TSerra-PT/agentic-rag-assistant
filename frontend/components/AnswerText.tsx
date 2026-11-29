"use client";

import { splitAnswer } from "@/lib/citations";

export function AnswerText({ text, onCite }: { text: string; onCite: (index: number) => void }) {
  const parts = splitAnswer(text);
  return (
    <p className="whitespace-pre-wrap text-[15.5px] leading-7 text-ink">
      {parts.map((part, index) =>
        part.type === "text" ? (
          <span key={index}>{part.text}</span>
        ) : (
          <button
            key={index}
            type="button"
            onClick={() => onCite(part.index)}
            className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center bg-moss/15 px-1 align-super font-mono text-[10px] text-moss hover:bg-moss hover:text-paper"
          >
            {part.index}
          </button>
        ),
      )}
    </p>
  );
}
