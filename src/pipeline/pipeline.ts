/**
 * The orchestration.
 *
 * Four models, four different failure modes, one result that has to be either
 * correct or absent — never plausible-looking rubbish laid over the picture.
 *
 *     text ──▶ analyst ──▶ candidates
 *                             │  (for the chosen candidate)
 *     image ─────────────────▶├─▶ locator  ──▶ box
 *                             ├─▶ segmenter ──▶ mask ──▶ quality gate
 *                             └─▶ inpainter ──▶ glow layer
 *
 * The gate between segmentation and inpainting is the part worth reading. A
 * mask that covers most of the frame, or almost none of it, is not a mistake
 * the next stage can recover from — it is a wrong answer that would be painted
 * over the whole image. Rejecting it costs one hotspot; accepting it ruins the
 * picture.
 *
 * Stages report progress as they go, because the whole run takes tens of
 * seconds against real providers and a user staring at a spinner deserves to
 * know which model is busy.
 */

import { buildHighlight } from "./highlight.js";
import {
  maskBounds,
  maskCoverage,
  type HotspotCandidate,
  type ImageRef,
  type Mask,
  type Providers,
} from "../providers/capabilities.js";

export type Stage = "analysis" | "location" | "segmentation" | "inpainting";

export interface Progress {
  stage: Stage;
  /** 0..1 across the whole run, not within the stage. */
  fraction: number;
  detail: string;
}

/** Why a hotspot was abandoned. Recorded rather than thrown: one failed
 *  candidate should never sink the batch. */
export type RejectionReason =
  | "no_candidates"
  | "object_not_found"
  | "low_detection_score"
  | "mask_too_small"
  | "mask_too_large"
  | "mask_empty"
  | "glow_size_mismatch"
  | "duplicate_region";

export interface Hotspot {
  candidate: HotspotCandidate;
  /** Tight box around the final mask, for the clickable region. */
  bounds: { x: number; y: number; width: number; height: number };
  mask: Mask;
  /** The original image with only the object repainted. */
  glowLayer: ImageRef;
  coverage: number;
  detectionScore: number;
}

export interface HotspotRejected {
  candidate: HotspotCandidate | null;
  reason: RejectionReason;
  detail: string;
}

export interface PipelineResult {
  hotspots: Hotspot[];
  rejected: HotspotRejected[];
  /** Which provider answered each stage, for provenance. */
  providers: Record<Stage, string>;
}

export interface PipelineOptions {
  /** Below this detection score the candidate is dropped. */
  minDetectionScore?: number;
  /** A mask smaller than this fraction of the frame is noise. */
  minCoverage?: number;
  /** A mask larger than this fraction has almost certainly caught the background. */
  maxCoverage?: number;
  /** How many candidates to ask the analyst for. */
  maxCandidates?: number;
  /** How many hotspots to actually build. */
  maxHotspots?: number;
  /** What to ask the inpainter for, when one is used. */
  glowPrompt?: string;
  /**
   * Generate the highlight with the inpainting model instead of deriving it
   * from the mask. Off by default: generative inpainting replaces the object
   * rather than relighting it.
   */
  useInpainter?: boolean;
  onProgress?: (p: Progress) => void;
}

const DEFAULTS = {
  minDetectionScore: 0.3,
  // 0.2% of the frame: smaller than this is a speck no one can click.
  minCoverage: 0.002,
  // Above 60% the "object" is the scene. Inpainting that repaints the picture.
  maxCoverage: 0.6,
  maxCandidates: 5,
  maxHotspots: 3,
  glowPrompt:
    "the same object, softly glowing with a warm rim light, crisp outline, otherwise identical",
  useInpainter: false,
} satisfies Required<
  Omit<PipelineOptions, "onProgress">
>;

export async function buildHotspots(
  input: { text: string; image: ImageRef },
  providers: Providers,
  options: PipelineOptions = {},
): Promise<PipelineResult> {
  const opts = { ...DEFAULTS, ...options };
  const report = (stage: Stage, fraction: number, detail: string) =>
    options.onProgress?.({ stage, fraction, detail });

  const rejected: HotspotRejected[] = [];
  const hotspots: Hotspot[] = [];

  // 1. Which phrases are worth making interactive at all.
  report("analysis", 0.05, "reading the text");
  const candidates = await providers.analyst.propose({
    text: input.text,
    maxCandidates: opts.maxCandidates,
  });

  if (candidates.length === 0) {
    return {
      hotspots: [],
      rejected: [
        { candidate: null, reason: "no_candidates", detail: "analyst proposed nothing" },
      ],
      providers: providerIds(providers),
    };
  }

  const wanted = candidates.slice(0, opts.maxHotspots);

  for (const [index, candidate] of wanted.entries()) {
    // Progress is reported across the whole run so a caller can drive one bar.
    const base = 0.1 + (index / wanted.length) * 0.9;
    const span = 0.9 / wanted.length;

    // 2. Where is it?
    report("location", base, `locating "${candidate.targetObject}"`);
    const found = await providers.locator.locate({
      image: input.image,
      targetObject: candidate.targetObject,
    });

    if (!found) {
      rejected.push({
        candidate,
        reason: "object_not_found",
        detail: `locator found no "${candidate.targetObject}"`,
      });
      continue;
    }
    if (found.score < opts.minDetectionScore) {
      rejected.push({
        candidate,
        reason: "low_detection_score",
        detail: `score ${found.score.toFixed(2)} < ${opts.minDetectionScore}`,
      });
      continue;
    }

    // 3. Exactly which pixels?
    report("segmentation", base + span * 0.35, `masking "${candidate.targetObject}"`);
    const mask = await providers.segmenter.segment({
      image: input.image,
      box: found.box,
    });

    const bounds = maskBounds(mask);
    if (!bounds) {
      rejected.push({ candidate, reason: "mask_empty", detail: "segmenter returned nothing" });
      continue;
    }

    // The quality gate. Everything downstream trusts this mask completely, so
    // this is the last point at which a wrong answer is cheap.
    const coverage = maskCoverage(mask);
    if (coverage < opts.minCoverage) {
      rejected.push({
        candidate,
        reason: "mask_too_small",
        detail: `covers ${(coverage * 100).toFixed(2)}% of the frame`,
      });
      continue;
    }
    if (coverage > opts.maxCoverage) {
      rejected.push({
        candidate,
        reason: "mask_too_large",
        detail: `covers ${(coverage * 100).toFixed(1)}% — probably the background`,
      });
      continue;
    }

    // Two hotspots that resolve to the same pixels are not two hotspots. The
    // segmenter is text-grounded, so a broad term can swallow a specific one:
    // "nautical chart" came back containing 100% of the astrolabe, and hovering
    // the chart lit the instrument instead. Whichever was accepted first wins,
    // and candidates are ordered by confidence, so the better-detected object
    // keeps its pixels.
    const swallowed = hotspots.find((existing) => overlapFraction(existing.mask, mask) > 0.9);
    if (swallowed) {
      rejected.push({
        candidate,
        reason: "duplicate_region",
        detail: `covers ${(overlapFraction(swallowed.mask, mask) * 100).toFixed(0)}% of "${swallowed.candidate.targetObject}" — not a distinct object`,
      });
      continue;
    }

    // 4. Light it up.
    //
    // By default this is derived from the mask and the original pixels, not
    // generated. Asking an inpainting model for "the same object, glowing"
    // re-imagines the region instead of relighting it: a detailed astrolabe
    // came back as a plain glowing sphere, and a microscope as a white tube
    // with scribbles. The object the reader pointed at must survive the
    // highlight, so an inpainter is opt-in rather than the default.
    report("inpainting", base + span * 0.7, `lighting up "${candidate.targetObject}"`);
    const glowLayer = opts.useInpainter
      ? await providers.inpainter.inpaint({
          image: input.image,
          mask,
          prompt: opts.glowPrompt,
        })
      : buildHighlight(input.image, mask);

    // The glow layer gets stacked over the original, so a different size is
    // not a cosmetic difference — it stretches the picture the moment it is
    // shown. Hosted inpainters really do return their own working resolution
    // (one hands back 512x512 whatever it is given), so the invariant is
    // enforced here rather than trusted from each provider.
    if (
      glowLayer.width !== input.image.width ||
      glowLayer.height !== input.image.height
    ) {
      rejected.push({
        candidate,
        reason: "glow_size_mismatch",
        detail: `inpainter returned ${glowLayer.width}x${glowLayer.height}, expected ${input.image.width}x${input.image.height}`,
      });
      continue;
    }

    hotspots.push({
      candidate,
      bounds,
      mask,
      glowLayer,
      coverage,
      detectionScore: found.score,
    });
  }

  report("inpainting", 1, `${hotspots.length} hotspot(s) ready`);
  return { hotspots, rejected, providers: providerIds(providers) };
}

function providerIds(providers: Providers): Record<Stage, string> {
  return {
    analysis: providers.analyst.id,
    location: providers.locator.id,
    segmentation: providers.segmenter.id,
    inpainting: providers.inpainter.id,
  };
}

/** What fraction of `inner` lies inside `outer`. */
function overlapFraction(inner: Mask, outer: Mask): number {
  let innerCount = 0;
  let shared = 0;
  for (let i = 0; i < inner.data.length; i++) {
    if (inner.data[i] <= 127) continue;
    innerCount++;
    if (outer.data[i] > 127) shared++;
  }
  return innerCount === 0 ? 0 : shared / innerCount;
}
