"use client";

import { useEffect, useState, type Dispatch, type SetStateAction } from "react";

import { ChatPanel, type Turn } from "@/components/ChatPanel";
import { Library } from "@/components/Library";
import {
  ApiError,
  API_URL,
  deleteDocument,
  getConversation,
  getHealth,
  indexSamples,
  listDocuments,
  streamChat,
  uploadDocument,
  type AgentStep,
  type Document,
  type Health,
  type StreamEvent,
} from "@/lib/api";

const STORAGE_KEY = "ara.conversation";

export function Workspace() {
  const [documents, setDocuments] = useState<Document[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [libraryLoading, setLibraryLoading] = useState(true);
  const [libraryBusy, setLibraryBusy] = useState(false);
  const [libraryNote, setLibraryNote] = useState<string | null>(null);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [chatBusy, setChatBusy] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    listDocuments()
      .then((docs) => {
        if (!cancelled) setDocuments(docs);
      })
      .catch((error: unknown) => {
        if (!cancelled) setApiError(error instanceof Error ? error.message : `Can't reach ${API_URL}`);
      })
      .finally(() => {
        if (!cancelled) setLibraryLoading(false);
      });
    getHealth()
      .then((status) => {
        if (!cancelled) setHealth(status);
      })
      .catch(() => {
        if (!cancelled) setApiError((current) => current ?? `Can't reach ${API_URL}`);
      });
    const saved = window.sessionStorage.getItem(STORAGE_KEY);
    if (saved) {
      getConversation(saved)
        .then((conversation) => {
          if (cancelled) return;
          setConversationId(conversation.id);
          setTurns(
            conversation.messages.map((message) => ({
              id: message.id,
              role: message.role,
              content: message.content,
              citations: message.citations,
              steps: message.agent_steps,
            })),
          );
        })
        .catch(() => window.sessionStorage.removeItem(STORAGE_KEY));
    }
    return () => {
      cancelled = true;
    };
  }, []);

  async function onUpload(files: FileList | File[]) {
    setLibraryError(null);
    setLibraryNote(null);
    setLibraryBusy(true);
    try {
      for (const file of Array.from(files)) {
        const { document, created } = await uploadDocument(file);
        setDocuments((current) => upsert(current, document));
        if (!created) setLibraryNote(`${file.name} was already in the library.`);
      }
    } catch (error) {
      setLibraryError(error instanceof ApiError ? error.message : "Upload failed.");
    } finally {
      setLibraryBusy(false);
    }
  }

  async function onIndexSamples() {
    setLibraryError(null);
    setLibraryNote(null);
    setLibraryBusy(true);
    try {
      await indexSamples();
      setDocuments(await listDocuments());
      setLibraryNote("Sample library indexed.");
    } catch (error) {
      setLibraryError(error instanceof ApiError ? error.message : "Could not index the samples.");
    } finally {
      setLibraryBusy(false);
    }
  }

  async function onDelete(document: Document) {
    setLibraryError(null);
    try {
      await deleteDocument(document.id);
      setDocuments((current) => current.filter((item) => item.id !== document.id));
    } catch (error) {
      setLibraryError(error instanceof ApiError ? error.message : "Could not remove that document.");
    }
  }

  function onNewChat() {
    setConversationId(null);
    setTurns([]);
    setChatError(null);
    window.sessionStorage.removeItem(STORAGE_KEY);
  }

  async function onSend(text: string) {
    if (chatBusy) return;
    setChatBusy(true);
    setChatError(null);
    const assistantId = crypto.randomUUID();
    setTurns((current) => [
      ...current,
      { id: crypto.randomUUID(), role: "user", content: text, citations: [], steps: [] },
      { id: assistantId, role: "assistant", content: "", citations: [], steps: [], pending: true },
    ]);
    try {
      await streamChat({ message: text, conversation_id: conversationId }, (event) => {
        applyEvent(assistantId, event, setTurns, setConversationId);
      });
      setTurns((current) => current.map((turn) => (turn.id === assistantId ? { ...turn, pending: false } : turn)));
    } catch (error) {
      const message = error instanceof Error ? error.message : "The assistant failed while answering.";
      setChatError(message);
      setTurns((current) => current.map((turn) => (turn.id === assistantId ? { ...turn, pending: false } : turn)));
    } finally {
      setChatBusy(false);
    }
  }

  return (
    <div className="flex h-dvh flex-col">
      <header className="flex items-center justify-between gap-4 border-b border-line px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <span className="grid h-9 w-9 place-items-center bg-ink font-serif text-lg text-paper" aria-hidden>
            A
          </span>
          <div>
            <p className="font-serif text-xl leading-none tracking-tight sm:text-2xl">Agentic RAG Assistant</p>
            <p className="mt-1 text-[11px] uppercase tracking-[0.16em] text-mute">
              Retrieve only when the question needs it
            </p>
          </div>
        </div>
        <p className="text-right font-mono text-[11px] uppercase tracking-[0.14em] text-moss">
          {health ? `${health.llm_provider} · ${health.embedding_dimensions}d` : "offline"}
        </p>
      </header>
      {apiError ? (
        <p className="border-b border-line bg-clay/10 px-4 py-2 text-sm text-clay">
          {apiError}. Start the API on {API_URL} and refresh.
        </p>
      ) : null}
      <div className="grid min-h-0 flex-1 grid-rows-[minmax(0,38vh)_minmax(0,1fr)] lg:grid-cols-[20.5rem_minmax(0,1fr)] lg:grid-rows-1">
        <Library
          documents={documents}
          loading={libraryLoading}
          busy={libraryBusy}
          note={libraryNote}
          error={libraryError}
          onUpload={onUpload}
          onIndexSamples={() => void onIndexSamples()}
          onDelete={(document) => void onDelete(document)}
        />
        <ChatPanel
          turns={turns}
          busy={chatBusy}
          error={chatError}
          hasDocuments={documents.length > 0}
          onSend={(text) => void onSend(text)}
          onNewChat={onNewChat}
        />
      </div>
    </div>
  );
}

function upsert(documents: Document[], document: Document): Document[] {
  const index = documents.findIndex((item) => item.id === document.id);
  if (index === -1) return [document, ...documents];
  const next = documents.slice();
  next[index] = document;
  return next;
}

function applyEvent(
  assistantId: string,
  event: StreamEvent,
  setTurns: Dispatch<SetStateAction<Turn[]>>,
  setConversationId: (id: string) => void,
) {
  if (event.type === "tool_call" || event.type === "tool_result") {
    const step: AgentStep = {
      kind: event.type,
      tool_name: event.tool_name ?? "search_documents",
      arguments: event.arguments,
      summary: event.summary,
      chunk_indexes: event.chunk_indexes ?? [],
    };
    setTurns((current) =>
      current.map((turn) => (turn.id === assistantId ? { ...turn, steps: [...turn.steps, step] } : turn)),
    );
    return;
  }
  if (event.type === "token" && event.text) {
    const text = event.text;
    setTurns((current) =>
      current.map((turn) => (turn.id === assistantId ? { ...turn, content: turn.content + text } : turn)),
    );
    return;
  }
  if (event.type === "done") {
    if (event.conversation_id) {
      setConversationId(event.conversation_id);
      window.sessionStorage.setItem(STORAGE_KEY, event.conversation_id);
    }
    setTurns((current) =>
      current.map((turn) =>
        turn.id === assistantId
          ? {
              ...turn,
              content: event.answer ?? turn.content,
              citations: event.citations ?? [],
              steps: event.agent_steps ?? turn.steps,
              pending: false,
            }
          : turn,
      ),
    );
    return;
  }
  if (event.type === "error") {
    throw new Error(event.detail ?? "The assistant failed while answering.");
  }
}
