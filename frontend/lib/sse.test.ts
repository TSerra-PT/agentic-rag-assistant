import { describe, expect, it } from "vitest";

import { consumeSseBuffer } from "./sse";

describe("consumeSseBuffer", () => {
  it("parses complete events and keeps an incomplete tail", () => {
    const buffer = 'event: token\ndata: {"text":"Hi"}\n\nevent: token\ndata: {"text":';
    const { messages, rest } = consumeSseBuffer(buffer);
    expect(messages).toEqual([{ event: "token", data: '{"text":"Hi"}' }]);
    expect(rest).toBe('event: token\ndata: {"text":');
  });

  it("joins multi-line data fields", () => {
    const { messages, rest } = consumeSseBuffer("event: done\ndata: {\ndata: \"a\": 1}\n\n");
    expect(messages).toEqual([{ event: "done", data: '{\n"a": 1}' }]);
    expect(rest).toBe("");
  });
});
