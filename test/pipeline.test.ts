import assert from "node:assert/strict";
import { test } from "node:test";

import { buildHotspots, type Progress } from "../dist/src/pipeline/pipeline.js";
import {
  fakeProviders,
  FakeObjectLocator,
  FakeSegmenter,
} from "../dist/src/providers/fake.js";
import {
  maskCoverage,
  type Box,
  type ImageRef,
  type Mask,
  type Segmenter,
} from "../dist/src/providers/capabilities.js";

function blankImage(width = 320, height = 200): ImageRef {
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    pixels[i * 4] = 40;
    pixels[i * 4 + 1] = 44;
    pixels[i * 4 + 2] = 52;
    pixels[i * 4 + 3] = 255;
  }
  return { width, height, pixels };
}

const LESSON =
  "The mariner relied on the astrolabe to find latitude. " +
  "A compass pointed the way home. " +
  "The quadrant measured angles against the horizon.";

test("produces hotspots from text and an image", async () => {
  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    fakeProviders(),
  );

  assert.ok(result.hotspots.length > 0, "expected at least one hotspot");
  for (const hotspot of result.hotspots) {
    assert.ok(hotspot.candidate.targetObject.length > 0);
    assert.ok(hotspot.bounds.width > 0 && hotspot.bounds.height > 0);
    assert.ok(hotspot.coverage > 0 && hotspot.coverage < 1);
  }
});

test("records which provider answered each stage", async () => {
  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    fakeProviders(),
  );
  assert.equal(result.providers.analysis, "fake:analyst");
  assert.equal(result.providers.segmentation, "fake:segmenter");
});

test("reports progress that only moves forward and ends at 1", async () => {
  const seen: Progress[] = [];
  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    fakeProviders(),
    { onProgress: (p) => seen.push(p) },
  );

  assert.ok(seen.length > 0, "expected progress events");
  for (let i = 1; i < seen.length; i++) {
    assert.ok(
      seen[i].fraction >= seen[i - 1].fraction,
      `progress went backwards: ${seen[i - 1].fraction} -> ${seen[i].fraction}`,
    );
  }
  assert.equal(seen.at(-1)!.fraction, 1);
  assert.ok(result.hotspots.length >= 0);
});

test("an object that cannot be found is rejected, not faked", async () => {
  const providers = fakeProviders();
  const result = await buildHotspots(
    { text: "The nothing device hums quietly.", image: blankImage() },
    providers,
  );

  assert.equal(result.hotspots.length, 0);
  assert.ok(
    result.rejected.some((r) => r.reason === "object_not_found"),
    `expected object_not_found, got ${JSON.stringify(result.rejected)}`,
  );
});

test("one failed candidate does not sink the others", async () => {
  // A locator that fails on the first object it is asked about.
  let calls = 0;
  const flaky = {
    id: "test:flaky-locator",
    async locate(input: { image: ImageRef; targetObject: string }) {
      calls++;
      if (calls === 1) return null;
      return new FakeObjectLocator().locate(input);
    },
  };

  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    { ...fakeProviders(), locator: flaky },
  );

  assert.ok(result.rejected.length >= 1, "expected the first candidate to be rejected");
  assert.ok(result.hotspots.length >= 1, "expected later candidates to still succeed");
});

/**
 * The quality gate is the point of the whole pipeline, so it gets the
 * strictest tests: a mask that swallows the frame must never reach inpainting.
 */
test("a mask covering most of the frame is rejected as background", async () => {
  const everything: Segmenter = {
    id: "test:everything",
    async segment({ image }: { image: ImageRef; box: Box }): Promise<Mask> {
      const data = new Uint8ClampedArray(image.width * image.height).fill(255);
      return { width: image.width, height: image.height, data };
    },
  };

  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    { ...fakeProviders(), segmenter: everything },
  );

  assert.equal(result.hotspots.length, 0, "a full-frame mask must not produce a hotspot");
  assert.ok(result.rejected.every((r) => r.reason === "mask_too_large"));
});

test("a mask of a few stray pixels is rejected as noise", async () => {
  const speck: Segmenter = {
    id: "test:speck",
    async segment({ image }: { image: ImageRef; box: Box }): Promise<Mask> {
      const data = new Uint8ClampedArray(image.width * image.height);
      data[0] = 255;
      return { width: image.width, height: image.height, data };
    },
  };

  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    { ...fakeProviders(), segmenter: speck },
  );

  assert.equal(result.hotspots.length, 0);
  assert.ok(result.rejected.every((r) => r.reason === "mask_too_small"));
});

test("an empty mask is rejected rather than crashing", async () => {
  const empty: Segmenter = {
    id: "test:empty",
    async segment({ image }: { image: ImageRef; box: Box }): Promise<Mask> {
      return {
        width: image.width,
        height: image.height,
        data: new Uint8ClampedArray(image.width * image.height),
      };
    },
  };

  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    { ...fakeProviders(), segmenter: empty },
  );

  assert.equal(result.hotspots.length, 0);
  assert.ok(result.rejected.every((r) => r.reason === "mask_empty"));
});

test("a low-confidence detection is dropped", async () => {
  const unsure = {
    id: "test:unsure",
    async locate() {
      return { box: { x: 10, y: 10, width: 50, height: 50 }, score: 0.05 };
    },
  };

  const result = await buildHotspots(
    { text: LESSON, image: blankImage() },
    { ...fakeProviders(), locator: unsure },
    { minDetectionScore: 0.3 },
  );

  assert.equal(result.hotspots.length, 0);
  assert.ok(result.rejected.every((r) => r.reason === "low_detection_score"));
});

/**
 * The highlight must keep the object recognisable. This is the test that would
 * have caught the original mistake: generative inpainting replaced a detailed
 * astrolabe with a plain glowing sphere, and nothing in the suite objected,
 * because the dimensions and the manifest were all correct.
 */
test("the highlight lifts the object and dims the rest", async () => {
  const image = blankImage();
  const result = await buildHotspots({ text: LESSON, image }, fakeProviders(), {
    maxHotspots: 1,
  });

  assert.equal(result.hotspots.length, 1);
  const { mask, glowLayer } = result.hotspots[0];

  let insideBrighter = 0;
  let outsideDimmer = 0;
  for (let i = 0; i < mask.data.length; i++) {
    const p = i * 4;
    if (mask.data[i] > 127) {
      if (glowLayer.pixels[p + 1] >= image.pixels[p + 1]) insideBrighter++;
    } else if (glowLayer.pixels[p + 1] < image.pixels[p + 1]) {
      outsideDimmer++;
    }
  }

  assert.ok(insideBrighter > 0, "the object should not be darker than it was");
  assert.ok(outsideDimmer > 0, "the surroundings should be pushed back");
});

test("the highlight preserves the object's own structure", async () => {
  // A scene with visible detail inside the masked region: if the highlight
  // flattened it, the variation would disappear.
  const width = 320;
  const height = 200;
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const v = (i * 37) % 200;
    pixels.set([v, v, v, 255], i * 4);
  }
  const detailed: ImageRef = { width, height, pixels };

  const result = await buildHotspots({ text: LESSON, image: detailed }, fakeProviders(), {
    maxHotspots: 1,
  });
  const { mask, glowLayer } = result.hotspots[0];

  const values = new Set<number>();
  for (let i = 0; i < mask.data.length; i++) {
    if (mask.data[i] > 127) values.add(glowLayer.pixels[i * 4]);
  }
  assert.ok(
    values.size > 10,
    `the object was flattened to ${values.size} distinct values; its detail must survive`,
  );
});

test("the fakes are deterministic", async () => {
  const a = await buildHotspots({ text: LESSON, image: blankImage() }, fakeProviders());
  const b = await buildHotspots({ text: LESSON, image: blankImage() }, fakeProviders());

  assert.equal(a.hotspots.length, b.hotspots.length);
  for (let i = 0; i < a.hotspots.length; i++) {
    assert.equal(a.hotspots[i].candidate.targetObject, b.hotspots[i].candidate.targetObject);
    assert.equal(a.hotspots[i].coverage, b.hotspots[i].coverage);
  }
});

test("maskCoverage agrees with a hand-counted mask", () => {
  const data = new Uint8ClampedArray(100);
  for (let i = 0; i < 25; i++) data[i] = 255;
  assert.equal(maskCoverage({ width: 10, height: 10, data }), 0.25);
});

test("the segmenter stays inside the image when the box overflows it", async () => {
  const image = blankImage(64, 64);
  const mask = await new FakeSegmenter().segment({
    image,
    box: { x: 50, y: 50, width: 100, height: 100 },
  });
  assert.equal(mask.data.length, 64 * 64);
});

/**
 * The glow layer is stacked over the original in the browser, so it must be
 * exactly the same size. A real inpainting endpoint returned 512x512 for a
 * 1024x768 input, which stretched the picture the moment it faded in.
 */
test("a glow layer is always the size of the image it came from", async () => {
  const image = blankImage(640, 360);

  // An inpainter that ignores the input size, like the real one does.
  const squareInpainter = {
    id: "test:square",
    async inpaint(): Promise<ImageRef> {
      return {
        width: 512,
        height: 512,
        pixels: new Uint8ClampedArray(512 * 512 * 4),
      };
    },
  };

  const result = await buildHotspots({ text: LESSON, image }, {
    ...fakeProviders(),
    inpainter: squareInpainter,
  }, { maxHotspots: 1 });

  // Either the provider resized it, or the pipeline refused it. What must
  // never happen is a hotspot shipping with a mismatched layer.
  for (const hotspot of result.hotspots) {
    assert.equal(hotspot.glowLayer.width, image.width, "glow width must match source");
    assert.equal(hotspot.glowLayer.height, image.height, "glow height must match source");
  }
  if (result.hotspots.length === 0) {
    assert.ok(
      result.rejected.some((r) => r.reason === "glow_size_mismatch"),
      "a mismatched glow layer must be rejected with a reason",
    );
  }
});

/**
 * A text-grounded segmenter can return a broad region that contains a narrower
 * one: "nautical chart" came back holding 100% of the astrolabe, so hovering
 * the chart lit the instrument. Two hotspots over the same pixels are not two
 * hotspots.
 */
test("a region that swallows an accepted one is rejected", async () => {
  const image = blankImage(320, 200);

  // Every call returns the same mask, so the second candidate is a duplicate
  // of the first by construction.
  const identical: Segmenter = {
    id: "test:identical",
    async segment({ image: img }: { image: ImageRef; box: Box }): Promise<Mask> {
      const data = new Uint8ClampedArray(img.width * img.height);
      for (let y = 40; y < 120; y++) {
        for (let x = 40; x < 160; x++) data[y * img.width + x] = 255;
      }
      return { width: img.width, height: img.height, data };
    },
  };

  const result = await buildHotspots({ text: LESSON, image }, {
    ...fakeProviders(),
    segmenter: identical,
  }, { maxHotspots: 3 });

  assert.equal(result.hotspots.length, 1, "only the first of the identical regions should survive");
  assert.ok(
    result.rejected.some((r) => r.reason === "duplicate_region"),
    `expected duplicate_region, got ${JSON.stringify(result.rejected.map((r) => r.reason))}`,
  );
});

test("the highlight does not clip bright subjects to white", async () => {
  // A deliberately bright scene: a naive lift would saturate it flat.
  const width = 200;
  const height = 150;
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const v = 200 + (i % 40); // bright, but still varied
    pixels.set([v, v, v, 255], i * 4);
  }

  const result = await buildHotspots(
    { text: LESSON, image: { width, height, pixels } },
    fakeProviders(),
    { maxHotspots: 1 },
  );
  const { mask, glowLayer } = result.hotspots[0];

  let saturated = 0;
  let total = 0;
  for (let i = 0; i < mask.data.length; i++) {
    if (mask.data[i] <= 127) continue;
    total++;
    if (glowLayer.pixels[i * 4] === 255) saturated++;
  }
  assert.ok(
    saturated / total < 0.5,
    `${((saturated / total) * 100).toFixed(0)}% of the object clipped to pure white`,
  );
});
