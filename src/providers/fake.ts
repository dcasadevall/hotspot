/**
 * Deterministic stand-ins for every capability.
 *
 * These are not stubs that return empty values: they do a real, if crude, job,
 * so the pipeline exercised against them follows the same branches it would in
 * production — including the failure branches. A fake that always succeeds
 * would hide exactly the paths most worth testing.
 *
 * Everything here is seeded, so the same input always produces the same output
 * and tests can assert on exact numbers.
 */

import type {
  Box,
  HotspotCandidate,
  ImageRef,
  Inpainter,
  Mask,
  ObjectLocator,
  Segmenter,
  TextAnalyst,
} from "./capabilities.js";

/** Small deterministic PRNG, so fakes vary by input but never between runs. */
function seeded(seed: string): () => number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return () => {
    h += 0x6d2b79f5;
    let t = h;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Picks concrete noun phrases out of the text.
 *
 * Real analysis is a language-model call; this looks for capitalised or
 * adjective-noun phrases, which is enough to drive the pipeline end to end and
 * to keep the shape of the output honest.
 */
export class FakeTextAnalyst implements TextAnalyst {
  readonly id = "fake:analyst";

  async propose({
    text,
    maxCandidates,
  }: {
    text: string;
    maxCandidates: number;
  }): Promise<HotspotCandidate[]> {
    const sentences = text
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter(Boolean);

    const candidates: HotspotCandidate[] = [];
    for (const sentence of sentences) {
      // "the brass astrolabe" / "a steam engine" — an article plus one or two
      // words is a decent proxy for a concrete, locatable object.
      const match = sentence.match(
        /\b(?:the|a|an)\s+([a-z]+(?:\s+[a-z]+)?)\b/i,
      );
      if (!match) continue;

      const targetObject = match[1].toLowerCase();
      const rng = seeded(sentence + targetObject);
      candidates.push({
        phrase: sentence,
        targetObject,
        explainer: `${targetObject[0].toUpperCase()}${targetObject.slice(1)}: ${sentence}`,
        confidence: 0.55 + rng() * 0.4,
      });
      if (candidates.length >= maxCandidates) break;
    }

    return candidates.sort((a, b) => b.confidence - a.confidence);
  }
}

/**
 * Returns a plausible box derived from the object name.
 *
 * Deliberately returns null for anything containing "nothing", so the
 * not-found branch has a way to be exercised.
 */
export class FakeObjectLocator implements ObjectLocator {
  readonly id = "fake:locator";

  async locate({
    image,
    targetObject,
  }: {
    image: ImageRef;
    targetObject: string;
  }): Promise<{ box: Box; score: number } | null> {
    if (targetObject.includes("nothing")) return null;

    const rng = seeded(targetObject);
    const width = Math.round(image.width * (0.18 + rng() * 0.22));
    const height = Math.round(image.height * (0.18 + rng() * 0.22));
    return {
      box: {
        x: Math.round(rng() * (image.width - width)),
        y: Math.round(rng() * (image.height - height)),
        width,
        height,
      },
      score: 0.4 + rng() * 0.55,
    };
  }
}

/** Fills an ellipse inscribed in the box — closer to a real mask than a rectangle. */
export class FakeSegmenter implements Segmenter {
  readonly id = "fake:segmenter";

  async segment({ image, box }: { image: ImageRef; box: Box }): Promise<Mask> {
    const data = new Uint8ClampedArray(image.width * image.height);
    const cx = box.x + box.width / 2;
    const cy = box.y + box.height / 2;
    const rx = box.width / 2;
    const ry = box.height / 2;

    for (let y = box.y; y < box.y + box.height; y++) {
      for (let x = box.x; x < box.x + box.width; x++) {
        if (x < 0 || y < 0 || x >= image.width || y >= image.height) continue;
        const dx = (x - cx) / rx;
        const dy = (y - cy) / ry;
        if (dx * dx + dy * dy <= 1) data[y * image.width + x] = 255;
      }
    }

    return { width: image.width, height: image.height, data };
  }
}

/** Brightens and tints the masked pixels, imitating a "glowing" repaint. */
export class FakeInpainter implements Inpainter {
  readonly id = "fake:inpainter";

  async inpaint({
    image,
    mask,
    prompt,
  }: {
    image: ImageRef;
    mask: Mask;
    prompt: string;
  }): Promise<ImageRef> {
    const rng = seeded(prompt);
    const tintR = 0.6 + rng() * 0.4;
    const tintG = 0.7 + rng() * 0.3;
    const pixels = new Uint8ClampedArray(image.pixels);

    for (let i = 0; i < mask.data.length; i++) {
      if (mask.data[i] <= 127) continue;
      const p = i * 4;
      pixels[p] = Math.min(255, image.pixels[p] * tintR + 90);
      pixels[p + 1] = Math.min(255, image.pixels[p + 1] * tintG + 110);
      pixels[p + 2] = Math.min(255, image.pixels[p + 2] + 140);
    }

    return { width: image.width, height: image.height, pixels };
  }
}

/** A complete set of fakes. */
export function fakeProviders() {
  return {
    analyst: new FakeTextAnalyst(),
    locator: new FakeObjectLocator(),
    segmenter: new FakeSegmenter(),
    inpainter: new FakeInpainter(),
  };
}
