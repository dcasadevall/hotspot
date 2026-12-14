/**
 * Capability interfaces.
 *
 * Every model the pipeline uses is reached through one of these, never through
 * a vendor SDK directly. Two consequences that matter:
 *
 *  - Swapping a provider is a config change. The pipeline never learns whether
 *    segmentation came from a hosted API or something running locally.
 *  - Every capability has a deterministic fake, so the whole pipeline runs in
 *    tests and in CI at zero inference cost. That is not a testing nicety: it
 *    is the only reason this repository is runnable by someone who has no API
 *    keys at all.
 *
 * Models are named as `provider:model` strings so configuration stays flat and
 * diffable.
 */

/** A rectangle in pixels, origin top-left. */
export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** A single candidate the language model thinks is worth making interactive. */
export interface HotspotCandidate {
  /** The phrase from the source text that motivated this hotspot. */
  phrase: string;
  /** Plain-language name of the thing to find in the image, e.g. "brass astrolabe". */
  targetObject: string;
  /** What the reader is shown when they click it. */
  explainer: string;
  /** Model's own confidence, 0..1. Used only for ordering candidates. */
  confidence: number;
}

/** Proposes hotspot candidates from source text. */
export interface TextAnalyst {
  readonly id: string;
  propose(input: {
    text: string;
    maxCandidates: number;
  }): Promise<HotspotCandidate[]>;
}

/** Locates a named object in an image. */
export interface ObjectLocator {
  readonly id: string;
  locate(input: {
    image: ImageRef;
    targetObject: string;
  }): Promise<{ box: Box; score: number } | null>;
}

/**
 * Refines a box into a pixel mask.
 *
 * The mask is a single-channel bitmap the size of the image: 255 inside the
 * object, 0 outside.
 */
export interface Segmenter {
  readonly id: string;
  segment(input: { image: ImageRef; box: Box }): Promise<Mask>;
}

/** Repaints the masked region, leaving everything else untouched. */
export interface Inpainter {
  readonly id: string;
  inpaint(input: {
    image: ImageRef;
    mask: Mask;
    prompt: string;
  }): Promise<ImageRef>;
}

/** An image the pipeline is carrying around. */
export interface ImageRef {
  width: number;
  height: number;
  /** Raw RGBA bytes, 4 per pixel. */
  pixels: Uint8ClampedArray;
}

/** A single-channel coverage mask aligned to an image. */
export interface Mask {
  width: number;
  height: number;
  /** One byte per pixel: 255 inside the object, 0 outside. */
  data: Uint8ClampedArray;
}

/** The four capabilities the pipeline needs. */
export interface Providers {
  analyst: TextAnalyst;
  locator: ObjectLocator;
  segmenter: Segmenter;
  inpainter: Inpainter;
}

/** Fraction of the image covered by a mask, 0..1. */
export function maskCoverage(mask: Mask): number {
  let covered = 0;
  for (let i = 0; i < mask.data.length; i++) {
    if (mask.data[i] > 127) covered++;
  }
  return covered / mask.data.length;
}

/** Tight bounding box of everything set in a mask, or null if it is empty. */
export function maskBounds(mask: Mask): Box | null {
  let minX = mask.width;
  let minY = mask.height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < mask.height; y++) {
    for (let x = 0; x < mask.width; x++) {
      if (mask.data[y * mask.width + x] > 127) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < 0) return null;
  return { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 };
}
