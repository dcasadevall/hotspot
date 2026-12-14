import assert from "node:assert/strict";
import { test } from "node:test";
import { parseCandidates } from "../dist/src/providers/llm-analyst.js";

test("parses a clean JSON array", () => {
  const out = parseCandidates(
    '[{"targetObject":"brass astrolabe","phrase":"The astrolabe measured latitude.","explainer":"It measures the angle to a star.","confidence":0.9}]',
    5,
  );
  assert.equal(out.length, 1);
  assert.equal(out[0].targetObject, "brass astrolabe");
  assert.equal(out[0].confidence, 0.9);
});

// Instruction-tuned models wrap JSON in prose no matter how firmly you ask.
test("finds the array inside surrounding prose", () => {
  const out = parseCandidates(
    'Sure! Here are the objects:\n\n[{"targetObject":"compass","explainer":"Points north.","confidence":0.8}]\n\nLet me know if you need more.',
    5,
  );
  assert.equal(out.length, 1);
  assert.equal(out[0].targetObject, "compass");
});

test("drops verb phrases and abstractions", () => {
  const out = parseCandidates(
    JSON.stringify([
      { targetObject: "astrolabe let", explainer: "x", confidence: 0.9 },
      { targetObject: "navigation", explainer: "x", confidence: 0.9 },
      { targetObject: "measuring", explainer: "x", confidence: 0.9 },
      { targetObject: "the process", explainer: "x", confidence: 0.9 },
      { targetObject: "brass compass", explainer: "Points north.", confidence: 0.7 },
    ]),
    5,
  );
  assert.deepEqual(out.map((c) => c.targetObject), ["brass compass"]);
});

test("drops entries missing a target or an explainer", () => {
  const out = parseCandidates(
    JSON.stringify([
      { targetObject: "", explainer: "x", confidence: 0.9 },
      { targetObject: "sextant", explainer: "", confidence: 0.9 },
      { targetObject: "sextant", explainer: "Measures angles.", confidence: 0.9 },
    ]),
    5,
  );
  assert.equal(out.length, 1);
});

test("orders by confidence", () => {
  const out = parseCandidates(
    JSON.stringify([
      { targetObject: "chart", explainer: "x", confidence: 0.4 },
      { targetObject: "sextant", explainer: "y", confidence: 0.95 },
    ]),
    5,
  );
  assert.deepEqual(out.map((c) => c.targetObject), ["sextant", "chart"]);
});

test("respects the limit", () => {
  const many = Array.from({ length: 10 }, (_, i) => ({
    targetObject: `lamp ${i}`,
    explainer: "x",
    confidence: 0.5,
  }));
  assert.equal(parseCandidates(JSON.stringify(many), 3).length, 3);
});

test("returns nothing rather than throwing on malformed output", () => {
  assert.deepEqual(parseCandidates("I cannot help with that.", 5), []);
  assert.deepEqual(parseCandidates("[{broken json", 5), []);
  assert.deepEqual(parseCandidates("", 5), []);
  assert.deepEqual(parseCandidates('{"not":"an array"}', 5), []);
});

test("defaults a missing or out-of-range confidence", () => {
  const out = parseCandidates(
    JSON.stringify([
      { targetObject: "anvil", explainer: "x" },
      { targetObject: "hammer", explainer: "x", confidence: 7 },
    ]),
    5,
  );
  assert.ok(out.every((c) => c.confidence === 0.5));
});

test("lower-cases targets so detection prompts are consistent", () => {
  const out = parseCandidates(
    JSON.stringify([{ targetObject: "Brass Astrolabe", explainer: "x", confidence: 0.9 }]),
    5,
  );
  assert.equal(out[0].targetObject, "brass astrolabe");
});
