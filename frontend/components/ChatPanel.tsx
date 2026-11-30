"use client";

import { useEffect, useRef, useState } from "react";

import type { AgentStep, Citation } from "@/lib/api";
import { AgentTrace } from "@/components/AgentTrace";
import { AnswerText } from "@/components/AnswerText";
import { Sources } from "@/components/Sources";

export type Turn = {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  steps: AgentStep[];
  pending?: boolean;
};

const PROMPTS = [
  "What is the rate limit on the Harbor search API?",
  "How does a client authenticate to the Harbor search API?",
  "What chunk overlap do the indexing guidelines recommend?",
  "What caused the indexer to fall behind on 12 March?",
  "How long does a Harbor collection retain documents by default?",
];

export function ChatPanel({
  turns,
  busy,
  error,
  hasDocuments,
  onSend,
  onNewChat,
}: {
  turns: Turn[];
  busy: boolean;
  error: string | null;
  hasDocuments: boolean;
  onSend: (text: string) => void;
  onNewChat: () => void;
}) {
  const [draft, setDraft] = useState("");
  const [activeCite, setActiveCite] = useState<number | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  function submit() {
    const text = draft.trim();
    if (!text || busy) return;
    setDraft("");
    onSend(text);
  }

  return (
    <section className="flex min-h-0 flex-col">
      <div className="flex items-center justify-between border-b border-line px-4 py-3 sm:px-6">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-mute">Conversation</p>
          <h2 className="font-serif text-xl tracking-tight">Ask the library</h2>
        </div>
        <button type="button" onClick={onNewChat} className="text-sm text-mute hover:text-ink">
          New chat
        </button>
      </div>
      <div className="min-h-0 flex-1 space-y-6 overflow-y-auto px-4 py-6 sm:px-8">
        {turns.length === 0 ? (
          <div className="max-w-2xl">
            <p className="font-serif text-3xl leading-tight tracking-tight">
              The agent searches only when the question depends on a document.
            </p>
            <p className="mt-3 max-w-xl text-sm leading-6 text-mute">
              {hasDocuments
                ? "A greeting is answered directly. A question about the library becomes a search, then a cited answer. Open the trace to see the tool call."
                : "Index the sample library first. Then ask about the Harbor API, the indexing guidelines, or the March incident."}
            </p>
            <div className="mt-5 flex flex-col gap-2">
              {PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  disabled={busy}
                  onClick={() => onSend(prompt)}
                  className="border border-line bg-card px-3 py-2 text-left text-sm hover:border-moss disabled:opacity-60"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          turns.map((turn) =>
            turn.role === "user" ? (
              <div key={turn.id} className="ml-auto max-w-2xl bg-ink px-4 py-3 text-paper">
                <p className="whitespace-pre-wrap text-[15px] leading-6">{turn.content}</p>
              </div>
            ) : (
              <article key={turn.id} className="max-w-2xl border-l-2 border-moss pl-4" aria-live="polite">
                <AgentTrace steps={turn.steps} live={turn.pending} />
                <div className="mt-3">
                  {turn.content ? (
                    <AnswerText
                      text={turn.content}
                      onCite={(index) => {
                        setActiveCite(index);
                        document.getElementById(`source-${index}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
                      }}
                    />
                  ) : (
                    <p className="text-sm text-mute">{turn.pending ? "Deciding whether to retrieve…" : ""}</p>
                  )}
                  {turn.pending ? (
                    <span className="mt-2 inline-block h-4 w-1.5 animate-pulse bg-moss align-middle" aria-hidden />
                  ) : null}
                </div>
                <Sources citations={turn.citations} active={activeCite} />
              </article>
            ),
          )
        )}
        <div ref={bottomRef} />
      </div>
      <form
        className="border-t border-line px-4 py-4 sm:px-6"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        {error ? <p className="mb-2 text-sm text-clay">{error}</p> : null}
        <div className="flex items-end gap-2">
          <label className="min-w-0 flex-1">
            <span className="sr-only">Question</span>
            <textarea
              value={draft}
              rows={2}
              placeholder="Ask about the documents…"
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  submit();
                }
              }}
              className="w-full resize-none border border-line bg-card px-3 py-2 text-sm leading-6 outline-none focus:border-moss"
            />
          </label>
          <button
            type="submit"
            disabled={busy || !draft.trim()}
            className="bg-moss px-4 py-2 text-sm text-paper disabled:opacity-50"
          >
            {busy ? "Answering" : "Send"}
          </button>
        </div>
        <p className="mt-2 font-mono text-[11px] text-mute">Enter to send · Shift+Enter for a new line</p>
      </form>
    </section>
  );
}
