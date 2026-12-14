/**
 * hotspot — command line entry point.
 *
 *   hotspot --text lesson.txt --image scene.png --out ./build
 *
 * With no REPLICATE_API_TOKEN set it runs on the fakes, which costs nothing
 * and still exercises every stage. That is the default on purpose: someone who
 * clones this repository should be able to run it before deciding whether to
 * pay for anything.
 */

import { mkdir, readdir, readFile, unlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { parseArgs } from "node:util";

import { buildHotspots, type Progress } from "../pipeline/pipeline.js";
import { decodePng, encodePng } from "../pipeline/png.js";
import { fakeProviders } from "../providers/fake.js";
import { LlamaTextAnalyst } from "../providers/llm-analyst.js";
import {
  GroundedSamSegmenter,
  GroundingDinoLocator,
  StableDiffusionInpainter,
} from "../providers/replicate.js";
import type { ImageRef, Mask, Providers } from "../providers/capabilities.js";

function usage(): never {
  console.log(`hotspot — find the object worth highlighting, mask it, light it up

usage:
  hotspot --text <file> --image <file.png> [--out <dir>] [--max <n>]

options:
  --text    source text the hotspots are drawn from
  --image   the scene, as an 8-bit PNG
  --out     output directory (default: ./hotspot-out)
  --max     how many hotspots to build (default: 3)
  --real    use Replicate instead of the built-in fakes

environment:
  REPLICATE_API_TOKEN   required with --real

Without --real everything runs on deterministic fakes: no network, no cost.`);
  process.exit(0);
}

/** The object name currently being processed, needed by text-grounded models. */
let lastTarget = "";

function pickProviders(real: boolean): Providers {
  if (!real) return fakeProviders();

  const token = process.env.REPLICATE_API_TOKEN;
  if (!token) {
    console.error("--real needs REPLICATE_API_TOKEN in the environment");
    process.exit(1);
  }

  // Grounded SAM needs the object name, which only becomes known per
  // candidate. The wrapper rebinds it for each segment call, so the pipeline
  // can keep treating segmentation as a plain capability.
  const groundedSam = new GroundedSamSegmenter(token);
  return {
    ...fakeProviders(),
    analyst: new LlamaTextAnalyst(token),
    locator: {
      id: "replicate:grounding-dino",
      locate: (input) => {
        lastTarget = input.targetObject;
        return new GroundingDinoLocator(token).locate(input);
      },
    },
    segmenter: {
      id: groundedSam.id,
      segment: (input) => groundedSam.for(lastTarget).segment(input),
    },
    inpainter: new StableDiffusionInpainter(token),
  };
}

/** Renders a mask as a viewable black-and-white PNG. */
function maskToImage(mask: Mask): ImageRef {
  const pixels = new Uint8ClampedArray(mask.width * mask.height * 4);
  for (let i = 0; i < mask.data.length; i++) {
    const v = mask.data[i];
    pixels.set([v, v, v, 255], i * 4);
  }
  return { width: mask.width, height: mask.height, pixels };
}

async function main() {
  const { values } = parseArgs({
    options: {
      text: { type: "string" },
      image: { type: "string" },
      out: { type: "string", default: "./hotspot-out" },
      max: { type: "string", default: "3" },
      real: { type: "boolean", default: false },
      help: { type: "boolean", default: false },
    },
  });

  if (values.help || !values.text || !values.image) usage();

  const text = await readFile(values.text, "utf8");
  const image = decodePng(await readFile(values.image));
  const outDir = values.out!;
  await mkdir(outDir, { recursive: true });

  // Clear previous output. A run that finds different objects leaves the old
  // files behind otherwise, and a stale mask or glow layer sitting next to a
  // fresh manifest is worse than no output: it looks current and is not.
  for (const name of await readdir(outDir)) {
    if (name.endsWith(".png") || name === "hotspots.json") {
      await unlink(join(outDir, name));
    }
  }

  let lastStage = "";
  const onProgress = (p: Progress) => {
    if (p.stage !== lastStage) {
      lastStage = p.stage;
      process.stderr.write(`\n[${String(Math.round(p.fraction * 100)).padStart(3)}%] ${p.stage}`);
    }
    process.stderr.write(`\r[${String(Math.round(p.fraction * 100)).padStart(3)}%] ${p.detail.padEnd(48)}`);
  };

  const providers = pickProviders(values.real!);
  const started = Date.now();
  const result = await buildHotspots({ text, image }, providers, {
    maxHotspots: Number(values.max),
    onProgress,
  });
  process.stderr.write("\n");

  // Each hotspot writes three files: the mask, the glow layer, and the manifest
  // entry that ties them to the text that justified them.
  const manifest = [];
  for (const [i, hotspot] of result.hotspots.entries()) {
    const slug = hotspot.candidate.targetObject.replace(/[^a-z0-9]+/gi, "-").toLowerCase();
    const maskFile = `${i}-${slug}-mask.png`;
    const glowFile = `${i}-${slug}-glow.png`;

    await writeFile(join(outDir, maskFile), encodePng(maskToImage(hotspot.mask)));
    await writeFile(join(outDir, glowFile), encodePng(hotspot.glowLayer));

    manifest.push({
      targetObject: hotspot.candidate.targetObject,
      phrase: hotspot.candidate.phrase,
      explainer: hotspot.candidate.explainer,
      bounds: hotspot.bounds,
      coverage: Number(hotspot.coverage.toFixed(4)),
      detectionScore: Number(hotspot.detectionScore.toFixed(3)),
      mask: maskFile,
      glow: glowFile,
    });
  }

  await writeFile(
    join(outDir, "hotspots.json"),
    JSON.stringify(
      {
        generatedAt: new Date().toISOString(),
        providers: result.providers,
        hotspots: manifest,
        // Rejections ship too: knowing what the gate threw out, and why, is
        // most of what makes the gate trustworthy.
        rejected: result.rejected.map((r) => ({
          targetObject: r.candidate?.targetObject ?? null,
          reason: r.reason,
          detail: r.detail,
        })),
      },
      null,
      2,
    ),
  );

  const seconds = ((Date.now() - started) / 1000).toFixed(1);
  console.log(
    `${result.hotspots.length} hotspot(s), ${result.rejected.length} rejected, ${seconds}s -> ${outDir}`,
  );
  for (const r of result.rejected) {
    console.log(`  rejected ${r.candidate?.targetObject ?? "(none)"}: ${r.reason} — ${r.detail}`);
  }
}

main().catch((error) => {
  console.error(`hotspot failed: ${error instanceof Error ? error.message : error}`);
  process.exit(1);
});
