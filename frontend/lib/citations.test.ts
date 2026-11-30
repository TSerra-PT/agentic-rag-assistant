import { describe, expect, it } from "vitest";

import { splitAnswer } from "./citations";

describe("splitAnswer", () => {
  it("keeps prose and turns bracketed numbers into citation parts", () => {
    expect(splitAnswer("The limit is 60 per minute [1]. See also [2].")).toEqual([
      { type: "text", text: "The limit is 60 per minute " },
      { type: "citation", index: 1 },
      { type: "text", text: ". See also " },
      { type: "citation", index: 2 },
      { type: "text", text: "." },
    ]);
  });

  it("returns a single text part when nothing is cited", () => {
    expect(splitAnswer("Hello there.")).toEqual([{ type: "text", text: "Hello there." }]);
  });
});
