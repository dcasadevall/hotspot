/**
 * The analyst: deciding what is worth making interactive.
 *
 * This is the only stage where the model is asked to *judge* rather than
 * measure, and it is the stage that sets the ceiling on everything after it.
 * Detection and segmentation can only find what they are told to look for, so
 * a vague target object ("the process", "astrolabe let") wastes two model calls
 * and produces nothing.
 *
 * The prompt therefore spends most of its length on what a *bad* answer looks
 * like. Telling a model what to avoid is worth more here than telling it what
 * to do, because the failure mode is not refusal — it is confident nonsense
 * that passes a schema check.
 */

import type { HotspotCandidate, TextAnalyst } from "./capabilities.js";

const API = "https://api.replicate.com/v1/predictions";

const SYSTEM = `You pick objects in an illustrated lesson that a reader should be able to click.

You are given a passage. Return the physical objects it mentions that a vision model could find in an accompanying picture.

Rules, in order of importance:
1. targetObject must be a CONCRETE, VISIBLE THING. A vision model will be asked to find it by name.
   Good: "brass astrolabe", "nautical chart", "flywheel", "glass specimen jar".
   Bad: "latitude", "the process", "navigation", "astrolabe let", "measuring" — these are not things
   you can point at. Never return a verb, an abstraction, or a fragment of a sentence.
2. Prefer one or two words, plus an adjective only when it helps identify the object visually
   ("brass compass", not "trusty compass").
3. The object must plausibly appear in a picture illustrating the passage. Do not invent objects the
   passage never mentions.
4. explainer is one sentence a curious reader would want on clicking it. Teach, do not restate.
5. phrase is the exact sentence from the passage that motivated this object.

Return ONLY a JSON array, no prose, no code fence:
[{"targetObject":"...","phrase":"...","explainer":"...","confidence":0.0}]

confidence is your own 0..1 estimate that this object is genuinely visible in such a picture.`;

interface Prediction {
  id: string;
  status: string;
  output?: unknown;
  error?: string;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Llama 3 on Replicate, so the whole pipeline needs exactly one credential. */
export class LlamaTextAnalyst implements TextAnalyst {
  readonly id = "replicate:llama-3-8b-instruct";

  constructor(
    private readonly token: string,
    private readonly version = "5a6809ca6288247d06daf6365557e5e429063f32a21146b2a807c682652136b8",
  ) {}

  async propose({
    text,
    maxCandidates,
  }: {
    text: string;
    maxCandidates: number;
  }): Promise<HotspotCandidate[]> {
    const created = await fetch(API, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.token}`,
        "Content-Type": "application/json",
        Prefer: "wait",
      },
      body: JSON.stringify({
        version: this.version,
        input: {
          system_prompt: SYSTEM,
          prompt: `Passage:\n${text}\n\nReturn at most ${maxCandidates} objects as JSON.`,
          max_tokens: 800,
          // Low but not zero: this is a judgement call, and a little variety
          // across candidates beats the same safe answer every time.
          temperature: 0.3,
        },
      }),
    });

    if (!created.ok) {
      throw new Error(`analyst request failed: ${created.status} ${await created.text()}`);
    }

    let prediction = (await created.json()) as Prediction;
    const deadline = Date.now() + 120_000;
    while (prediction.status === "starting" || prediction.status === "processing") {
      if (Date.now() > deadline) throw new Error("analyst timed out");
      await sleep(1000);
      prediction = (await (
        await fetch(`${API}/${prediction.id}`, {
          headers: { Authorization: `Bearer ${this.token}` },
        })
      ).json()) as Prediction;
    }

    if (prediction.status !== "succeeded") {
      throw new Error(`analyst failed: ${prediction.error ?? prediction.status}`);
    }

    // Llama streams tokens, so the output arrives as an array of fragments.
    const raw = Array.isArray(prediction.output)
      ? prediction.output.join("")
      : String(prediction.output ?? "");

    return parseCandidates(raw, maxCandidates);
  }
}

/**
 * Pulls candidates out of whatever the model actually said.
 *
 * Instruction-tuned models add prose around JSON no matter how firmly you ask
 * them not to, so the array is located rather than assumed, and anything that
 * fails validation is dropped instead of being passed downstream to waste a
 * detection call.
 */
export function parseCandidates(raw: string, limit: number): HotspotCandidate[] {
  const start = raw.indexOf("[");
  const end = raw.lastIndexOf("]");
  if (start === -1 || end <= start) return [];

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw.slice(start, end + 1));
  } catch {
    return [];
  }
  if (!Array.isArray(parsed)) return [];

  const candidates: HotspotCandidate[] = [];
  for (const item of parsed) {
    if (typeof item !== "object" || item === null) continue;
    const row = item as Record<string, unknown>;

    const targetObject = typeof row.targetObject === "string" ? row.targetObject.trim() : "";
    const explainer = typeof row.explainer === "string" ? row.explainer.trim() : "";
    if (!targetObject || !explainer) continue;
    if (!isLocatable(targetObject)) continue;

    candidates.push({
      targetObject: targetObject.toLowerCase(),
      phrase: typeof row.phrase === "string" ? row.phrase.trim() : "",
      explainer,
      confidence:
        typeof row.confidence === "number" && row.confidence >= 0 && row.confidence <= 1
          ? row.confidence
          : 0.5,
    });
    if (candidates.length >= limit) break;
  }

  return candidates.sort((a, b) => b.confidence - a.confidence);
}

/**
 * A cheap filter for the failure mode that actually happens: a target that is
 * a verb phrase or an abstraction rather than a thing.
 *
 * It cannot know what is visible in a picture — that is detection's job — but
 * it costs nothing and spares a model call for the obvious cases.
 */
function isLocatable(target: string): boolean {
  const words = target.split(/\s+/);
  if (words.length === 0 || words.length > 4) return false;
  if (target.length < 3) return false;

  // Verb-ish endings and abstractions, the two things the model reaches for
  // when the passage has no good concrete noun.
  // Suffixes, not standalone words: "navigation" and "measuring" are the
  // abstractions that actually come back, and `\b(tion)\b` never matches them.
  // Nouns that legitimately end this way ("engine", "piston") are protected by
  // the allow-list below.
  const concreteExceptions =
    /\b(engine|machine|turbine|piston|spring|ring|string|wing|lightning|ceiling|building|painting|drawing|carving|instrument|equipment|ornament|filament|segment|sediment)\b/i;
  if (concreteExceptions.test(target)) return true;

  const abstractSuffix = /(ing|tion|sion|ness|ity|ism|ance|ence|ment|logy|ship)$/i;
  const abstractWord =
    /\b(let|was|were|is|are|had|has|being|process|concept|idea|method|technique|principle|theory|latitude|longitude)\b/i;

  // Test the last word: "brass compass" is fine, "careful measuring" is not.
  const last = words[words.length - 1];
  return !abstractSuffix.test(last) && !abstractWord.test(target);
}
