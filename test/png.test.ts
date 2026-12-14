import assert from "node:assert/strict";
import { test } from "node:test";
import { decodePng, encodePng } from "../dist/src/pipeline/png.js";
import type { ImageRef } from "../dist/src/providers/capabilities.js";

function gradient(width = 37, height = 23): ImageRef {
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      pixels[i] = (x * 7) % 256;
      pixels[i + 1] = (y * 11) % 256;
      pixels[i + 2] = (x * y) % 256;
      pixels[i + 3] = 255;
    }
  }
  return { width, height, pixels };
}

test("round-trips pixels exactly", () => {
  const original = gradient();
  const decoded = decodePng(encodePng(original));

  assert.equal(decoded.width, original.width);
  assert.equal(decoded.height, original.height);
  for (let i = 0; i < original.pixels.length; i++) {
    assert.equal(decoded.pixels[i], original.pixels[i], `byte ${i} differs`);
  }
});

test("produces a real PNG signature", () => {
  const png = encodePng(gradient(4, 4));
  assert.deepEqual([...png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
});

test("rejects data that is not a PNG", () => {
  assert.throws(() => decodePng(Buffer.from("definitely not a png")), /not a PNG/);
});

test("handles a single-pixel image", () => {
  const one: ImageRef = {
    width: 1,
    height: 1,
    pixels: new Uint8ClampedArray([12, 34, 56, 255]),
  };
  const decoded = decodePng(encodePng(one));
  assert.deepEqual([...decoded.pixels], [12, 34, 56, 255]);
});

test("preserves alpha", () => {
  const img: ImageRef = {
    width: 2,
    height: 1,
    pixels: new Uint8ClampedArray([255, 0, 0, 0, 0, 255, 0, 128]),
  };
  const decoded = decodePng(encodePng(img));
  assert.equal(decoded.pixels[3], 0);
  assert.equal(decoded.pixels[7], 128);
});
