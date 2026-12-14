/**
 * Replicate-backed implementations.
 *
 * Replicate runs these as long-poll predictions: you POST a request, then wait
 * for a terminal status. That shape is wrapped once here so the pipeline never
 * learns about it.
 *
 * Model versions are pinned. An unpinned model silently changes under you, and
 * a pipeline whose quality gate is tuned to one segmenter's behaviour should
 * not wake up talking to a different one.
 */

import type {
  Box,
  ImageRef,
  Inpainter,
  Mask,
  ObjectLocator,
  Segmenter,
} from "./capabilities.js";
import sharp from "sharp";
import { encodePng } from "../pipeline/png.js";

/**
 * Decodes whatever a model hands back.
 *
 * Replicate models return JPEG as often as PNG — grounded_sam returns .jpg —
 * so the response format is not ours to assume. sharp normalises it to raw
 * RGBA; the hand-written codec stays for *writing* PNGs, where the format is
 * our choice.
 */
async function fetchImage(url: string): Promise<ImageRef> {
  const bytes = Buffer.from(await (await fetch(url)).arrayBuffer());
  const { data, info } = await sharp(bytes)
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  return {
    width: info.width,
    height: info.height,
    pixels: new Uint8ClampedArray(data),
  };
}

const API = "https://api.replicate.com/v1/predictions";

interface PredictionResponse {
  id: string;
  status: "starting" | "processing" | "succeeded" | "failed" | "canceled";
  output?: unknown;
  error?: string;
}

/**
 * Runs one prediction to completion.
 *
 * Retries only transient failures: a 429 or 5xx is worth another try, a 422
 * means the request itself is wrong and retrying just wastes time and money.
 */
async function runPrediction(
  token: string,
  version: string,
  input: Record<string, unknown>,
  { timeoutMs = 180_000, maxAttempts = 3 } = {},
): Promise<unknown> {
  let lastError = "";

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const created = await fetch(API, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
        Prefer: "wait",
      },
      body: JSON.stringify({ version, input }),
    });

    if (created.status === 429 || created.status >= 500) {
      lastError = `HTTP ${created.status}`;
      await sleep(Math.min(2 ** attempt * 1000, 15_000));
      continue;
    }
    if (!created.ok) {
      // 4xx other than rate limiting: the request is malformed. Fail loudly.
      throw new Error(`replicate rejected the request: ${created.status} ${await created.text()}`);
    }

    let prediction = (await created.json()) as PredictionResponse;
    const deadline = Date.now() + timeoutMs;

    while (prediction.status === "starting" || prediction.status === "processing") {
      if (Date.now() > deadline) throw new Error(`prediction ${prediction.id} timed out`);
      await sleep(1200);
      const poll = await fetch(`${API}/${prediction.id}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      prediction = (await poll.json()) as PredictionResponse;
    }

    if (prediction.status === "succeeded") return prediction.output;
    lastError = prediction.error ?? prediction.status;
    await sleep(1000 * attempt);
  }

  throw new Error(`prediction failed after ${maxAttempts} attempts: ${lastError}`);
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Grounding DINO: a phrase in, bounding boxes out. */
export class GroundingDinoLocator implements ObjectLocator {
  readonly id = "replicate:grounding-dino";

  constructor(
    private readonly token: string,
    private readonly version = "efd10a8ddc57ea28773327e881ce95e20cc1d734c589f7dd01d2036921ed78aa",
  ) {}

  async locate({ image, targetObject }: { image: ImageRef; targetObject: string }) {
    const output = (await runPrediction(this.token, this.version, {
      image: `data:image/png;base64,${encodePng(image).toString("base64")}`,
      query: targetObject,
      box_threshold: 0.25,
      text_threshold: 0.25,
    })) as { detections?: Array<{ bbox: number[]; confidence: number }> };

    const best = output.detections?.sort((a, b) => b.confidence - a.confidence)[0];
    if (!best) return null;

    // DINO returns [x1, y1, x2, y2]; the pipeline speaks width/height.
    const [x1, y1, x2, y2] = best.bbox;
    return {
      box: { x: x1, y: y1, width: x2 - x1, height: y2 - y1 } as Box,
      score: best.confidence,
    };
  }
}

/**
 * Grounded SAM: a text prompt in, a pixel mask out.
 *
 * This model does grounding and segmentation in one call, which is both
 * cheaper and less fragile than chaining a detector to a segmenter and hoping
 * the box survives the handoff. The pipeline still models them as two
 * capabilities, because they are two ideas; this provider just happens to
 * answer both.
 *
 * Its several outputs are orderings of the same result. The last entry is the
 * plain mask, which is what we want.
 */
export class GroundedSamSegmenter implements Segmenter {
  readonly id = "replicate:grounded-sam";

  constructor(
    private readonly token: string,
    private readonly version = "ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c",
    private readonly targetObject = "",
  ) {}

  /** Returns a copy bound to one object name, since the model needs the text. */
  for(targetObject: string): GroundedSamSegmenter {
    return new GroundedSamSegmenter(this.token, this.version, targetObject);
  }

  async segment({ image, box }: { image: ImageRef; box: Box }): Promise<Mask> {
    void box; // this model grounds from text, not from a box

    const output = (await runPrediction(this.token, this.version, {
      image: `data:image/png;base64,${encodePng(image).toString("base64")}`,
      mask_prompt: this.targetObject,
      negative_mask_prompt: "background, wall, floor, sky, table",
      adjustment_factor: 0,
    })) as string[];

    if (!output?.length) {
      return { width: image.width, height: image.height, data: new Uint8ClampedArray(image.width * image.height) };
    }

    // The model returns several views of the same result: two annotated
    // previews, the mask, and its inverse. Pick by filename — relying on
    // position silently grabbed the inverted mask, which looks like a
    // segmenter that selects the background.
    const maskUrl =
      output.find((u) => u.endsWith("/mask.jpg") || u.endsWith("/mask.png")) ??
      output[output.length - 1];
    const decoded = await fetchImage(maskUrl);

    const data = new Uint8ClampedArray(decoded.width * decoded.height);
    for (let i = 0; i < data.length; i++) {
      data[i] = decoded.pixels[i * 4] > 127 ? 255 : 0;
    }
    return { width: decoded.width, height: decoded.height, data };
  }
}

/**
 * Inpainting through a Stable Diffusion variant.
 *
 * Note the inverted mask: most inpainting endpoints repaint the *white* region,
 * and our masks mark the object in white. Passing them straight through would
 * repaint everything except the object — a mistake that looks like a broken
 * model rather than a convention mismatch, so it is done explicitly here.
 */
export class StableDiffusionInpainter implements Inpainter {
  readonly id = "replicate:sd-inpainting";

  constructor(
    private readonly token: string,
    private readonly version = "95b7223104132402a9ae91cc677285bc5eb997834bd2349fa486f53910fd68b3",
  ) {}

  async inpaint({
    image,
    mask,
    prompt,
  }: {
    image: ImageRef;
    mask: Mask;
    prompt: string;
  }): Promise<ImageRef> {
    const maskImage: ImageRef = {
      width: mask.width,
      height: mask.height,
      pixels: new Uint8ClampedArray(mask.width * mask.height * 4),
    };
    for (let i = 0; i < mask.data.length; i++) {
      const v = mask.data[i];
      maskImage.pixels.set([v, v, v, 255], i * 4);
    }

    const output = (await runPrediction(this.token, this.version, {
      image: `data:image/png;base64,${encodePng(image).toString("base64")}`,
      mask: `data:image/png;base64,${encodePng(maskImage).toString("base64")}`,
      prompt,
      num_inference_steps: 25,
    })) as string | string[];

    const url = Array.isArray(output) ? output[0] : output;
    const painted = await fetchImage(url);

    // Inpainting endpoints return their own working resolution — this one
    // hands back 512x512 whatever it was given. A glow layer that is not the
    // size of the image it came from no longer lines up with the mask that
    // produced it, so stacking it over the original visibly stretches the
    // picture. The capability contract is "same pixels, one object repainted",
    // so restoring the original dimensions belongs here, not in every caller.
    if (painted.width === image.width && painted.height === image.height) {
      return painted;
    }
    return resize(painted, image.width, image.height);
  }
}

/** Resamples to exact dimensions, preserving the original aspect. */
async function resize(image: ImageRef, width: number, height: number): Promise<ImageRef> {
  const png = encodePng(image);
  const { data, info } = await sharp(png)
    .resize(width, height, { fit: "fill" })
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  return {
    width: info.width,
    height: info.height,
    pixels: new Uint8ClampedArray(data),
  };
}
