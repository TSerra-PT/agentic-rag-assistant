"use client";

import { useRef, useState } from "react";

import type { Document } from "@/lib/api";
import { formatBytes } from "@/lib/format";

export function Library({
  documents,
  loading,
  busy,
  note,
  error,
  onUpload,
  onIndexSamples,
  onDelete,
}: {
  documents: Document[];
  loading: boolean;
  busy: boolean;
  note: string | null;
  error: string | null;
  onUpload: (files: FileList | File[]) => void;
  onIndexSamples: () => void;
  onDelete: (document: Document) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  return (
    <aside className="flex min-h-0 flex-col bg-paper-2/50">
      <div className="border-b border-line px-4 py-4">
        <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-mute">Library</p>
        <h2 className="mt-1 font-serif text-2xl tracking-tight">Documents</h2>
        <p className="mt-1 text-sm leading-6 text-mute">PDF, Markdown, or plain text. Up to 5 MB.</p>
      </div>
      <div className="space-y-3 overflow-y-auto px-4 py-4">
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (event.dataTransfer.files.length) onUpload(event.dataTransfer.files);
          }}
          className={`w-full border border-dashed px-3 py-5 text-sm ${
            dragging ? "border-moss bg-card" : "border-ink/25 bg-card/60"
          }`}
        >
          Drop files here, or click to upload
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.md,.markdown,.txt,text/plain,text/markdown,application/pdf"
            multiple
            className="sr-only"
            onChange={(event) => {
              if (event.target.files?.length) onUpload(event.target.files);
              event.target.value = "";
            }}
          />
        </button>
        <button
          type="button"
          onClick={onIndexSamples}
          disabled={busy}
          className="w-full bg-ink px-3 py-2 text-sm text-paper disabled:opacity-60"
        >
          {busy ? "Indexing…" : "Index the sample library"}
        </button>
        {note ? <p className="text-sm text-moss-deep">{note}</p> : null}
        {error ? <p className="text-sm text-clay">{error}</p> : null}
        {loading ? <p className="text-sm text-mute">Loading the library…</p> : null}
        <ul className="space-y-2">
          {documents.map((document) => (
            <li key={document.id} className="border border-line bg-card px-3 py-2">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="truncate font-medium">{document.title}</p>
                  <p className="truncate font-mono text-[11px] text-mute">{document.filename}</p>
                </div>
                <button
                  type="button"
                  onClick={() => onDelete(document)}
                  className="shrink-0 text-xs text-mute hover:text-clay"
                >
                  Remove
                </button>
              </div>
              <p className="mt-1 font-mono text-[11px] text-mute">
                {document.chunk_count} {document.chunk_count === 1 ? "passage" : "passages"} ·{" "}
                {formatBytes(document.byte_size)}
              </p>
            </li>
          ))}
        </ul>
        {!loading && documents.length === 0 ? (
          <p className="text-sm leading-6 text-mute">
            The library is empty. Index the sample set to try the Harbor API guide, the indexing notes, and the March
            incident.
          </p>
        ) : null}
      </div>
    </aside>
  );
}
