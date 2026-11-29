import type { components } from "./api-types";
import { consumeSseBuffer } from "./sse";

export type Document = components["schemas"]["DocumentOut"];
export type Health = components["schemas"]["HealthOut"];
export type Citation = components["schemas"]["CitationOut"];
export type AgentStep = components["schemas"]["AgentStepOut"];
export type Message = components["schemas"]["MessageOut"];
export type Conversation = components["schemas"]["ConversationOut"];
export type ChatRequest = components["schemas"]["ChatRequest"];
export type StreamEvent = Partial<components["schemas"]["ChatStreamEvent"]> & {
  type: components["schemas"]["ChatStreamEvent"]["type"];
};

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = body.detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        const messages = detail
          .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : ""))
          .filter(Boolean);
        if (messages.length) return messages.join(" ");
      }
    }
  } catch {
    // The body was not JSON.
  }
  return `Request failed (${response.status})`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init });
  if (!response.ok) throw new ApiError(await readError(response), response.status);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function getHealth(): Promise<Health> {
  return request<Health>("/api/health");
}

export function listDocuments(): Promise<Document[]> {
  return request<Document[]>("/api/documents");
}

export function indexSamples(): Promise<Document[]> {
  return request<{ documents: Document[] }>("/api/documents/samples", { method: "POST" }).then(
    (body) => body.documents,
  );
}

export async function uploadDocument(file: File): Promise<{ document: Document; created: boolean }> {
  const body = new FormData();
  body.append("file", file);
  const response = await fetch(`${API_URL}/api/documents`, { method: "POST", body });
  if (!response.ok) throw new ApiError(await readError(response), response.status);
  return { document: (await response.json()) as Document, created: response.status === 201 };
}

export function deleteDocument(id: string): Promise<void> {
  return request<void>(`/api/documents/${id}`, { method: "DELETE" });
}

export function getConversation(id: string): Promise<Conversation> {
  return request<Conversation>(`/api/conversations/${id}`);
}

export async function streamChat(
  chatRequest: ChatRequest,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(chatRequest),
    signal,
  });
  if (!response.ok || !response.body) {
    throw new ApiError(response.status ? await readError(response) : "The API did not return a stream.", response.status);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const emit = (chunk: string) => {
    const consumed = consumeSseBuffer(chunk);
    buffer = consumed.rest;
    for (const message of consumed.messages) {
      onEvent(JSON.parse(message.data) as StreamEvent);
    }
  };
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    emit(buffer);
  }
  buffer += decoder.decode();
  if (buffer.trim()) emit(`${buffer}\n\n`);
}
