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

test("inpainting changes only the masked pixels", async () => {
  const image = blankImage();
  const providers = fakeProviders();
  const result = await buildHotspots({ text: LESSON, image }, providers, {
    maxHotspots: 1,
  });

  assert.equal(result.hotspots.length, 1);
  const { mask, glowLayer } = result.hotspots[0];

  let changedInside = 0;
  for (let i = 0; i < mask.data.length; i++) {
    const p = i * 4;
    const changed =
      glowLayer.pixels[p] !== image.pixels[p] ||
      glowLayer.pixels[p + 1] !== image.pixels[p + 1] ||
      glowLayer.pixels[p + 2] !== image.pixels[p + 2];

    if (mask.data[i] > 127) {
      if (changed) changedInside++;
    } else {
      assert.ok(!changed, `pixel ${i} outside the mask was repainted`);
    }
  }
  assert.ok(changedInside > 0, "nothing inside the mask was repainted");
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
