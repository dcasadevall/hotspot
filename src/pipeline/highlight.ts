/**
 * Building the highlight from the mask, not from a model.
 *
 * The first version asked an inpainting model for "the same object, glowing".
 * That is the wrong request to make of a generative model: it re-imagines the
 * region rather than relighting it. In practice a detailed brass astrolabe
 * came back as a featureless glowing sphere, and a microscope came back as a
 * white tube with scribbles on it — the object the reader was pointing at
 * simply vanished.
 *
 * A highlight does not need generation at all. The mask already says exactly
 * which pixels belong to the object, so lifting those pixels and dimming the
 * rest produces a true highlight: the object is unchanged, just separated from
 * its surroundings. It is also deterministic, free, and instant.
 */

import type { ImageRef, Mask } from "../providers/capabilities.js";

export interface HighlightOptions {
  /** How much to lift the object: 1 = untouched, 1.35 = noticeably brighter. */
  lift?: number;
  /** How far to push everything else back: 1 = untouched, 0.45 = well dimmed. */
  dim?: number;
  /** Width in pixels of the rim drawn at the mask edge. 0 disables it. */
  rim?: number;
}

// lift is modest on purpose. 1.3 clipped already-bright subjects (polished
// brass, a lit dial) to flat white and destroyed exactly the detail that makes
// the object recognisable. Most of the separation should come from dimming the
// surroundings, which cannot clip.
const DEFAULTS = { lift: 1.08, dim: 0.42, rim: 2 } satisfies Required<HighlightOptions>;

/**
 * Returns the image with the masked object lifted and the rest dimmed.
 *
 * The rim matters more than it sounds: against a busy background a brightness
 * difference alone reads as a lighting change, while an edge reads as "this
 * thing, specifically".
 */
export function buildHighlight(
  image: ImageRef,
  mask: Mask,
  options: HighlightOptions = {},
): ImageRef {
  const { lift, dim, rim } = { ...DEFAULTS, ...options };
  const pixels = new Uint8ClampedArray(image.pixels);
  const inside = (x: number, y: number) =>
    x >= 0 && y >= 0 && x < mask.width && y < mask.height && mask.data[y * mask.width + x] > 127;

  for (let y = 0; y < image.height; y++) {
    for (let x = 0; x < image.width; x++) {
      const i = y * image.width + x;
      const p = i * 4;

      if (inside(x, y)) {
        // Is this pixel on the boundary? Only edge pixels get the rim.
        const onEdge =
          rim > 0 &&
          (!inside(x - rim, y) || !inside(x + rim, y) || !inside(x, y - rim) || !inside(x, y + rim));

        if (onEdge) {
          // A warm rim, blended with the pixel rather than painted over it, so
          // the object's own shape still shows through the outline.
          pixels[p] = Math.min(255, image.pixels[p] * 0.4 + 255 * 0.6);
          pixels[p + 1] = Math.min(255, image.pixels[p + 1] * 0.4 + 238 * 0.6);
          pixels[p + 2] = Math.min(255, image.pixels[p + 2] * 0.4 + 190 * 0.6);
        } else {
          pixels[p] = Math.min(255, image.pixels[p] * lift);
          pixels[p + 1] = Math.min(255, image.pixels[p + 1] * lift);
          pixels[p + 2] = Math.min(255, image.pixels[p + 2] * lift);
        }
      } else {
        pixels[p] = image.pixels[p] * dim;
        pixels[p + 1] = image.pixels[p + 1] * dim;
        pixels[p + 2] = image.pixels[p + 2] * dim;
      }
    }
  }

  return { width: image.width, height: image.height, pixels };
}
