export type AnswerPart = { type: "text"; text: string } | { type: "citation"; index: number };

const MARKER = /(\[\d+\])/g;

/** Split an answer into prose and [n] citation markers. */
export function splitAnswer(text: string): AnswerPart[] {
  return text
    .split(MARKER)
    .filter((part) => part.length > 0)
    .map((part) => {
      const match = part.match(/^\[(\d+)\]$/);
      if (!match) return { type: "text", text: part };
      return { type: "citation", index: Number(match[1]) };
    });
}
