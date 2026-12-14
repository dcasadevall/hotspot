# hotspot

**Turn a generated image into an interactive one.** Find the object worth
highlighting, mask it exactly, and light it up.

A generated slideshow is something you watch. This makes it something you
*touch*: hover an object and it glows, click it and it explains itself.

```
text ──▶ analyst ──▶ candidates
                        │  (for each candidate)
image ─────────────────▶├─▶ locator   ──▶ box
                        ├─▶ segmenter ──▶ mask ──▶ quality gate
                        └─▶ inpainter ──▶ glow layer
```

<!-- demo -->

## Run it

No API keys, no network, no cost — the built-in fakes exercise every stage:

```bash
npm install && npm run build
node dist/src/cli/main.js --text examples/navigation.txt --image examples/scene.png
```

With real models:

```bash
export REPLICATE_API_TOKEN=...
node dist/src/cli/main.js --text lesson.txt --image scene.png --real --out ./build
```

Each run writes a mask and a glow layer per hotspot, plus a `hotspots.json`
carrying the bounds, the coverage, the detection score, which provider answered
each stage — and every rejection, with its reason.

## The interesting part is what it refuses to do

Four models, four ways to be wrong, and one output that has to be either
correct or absent. Never plausible-looking rubbish painted over the picture.

The gate sits between segmentation and inpainting, because that is the last
point where a wrong answer is still cheap:

| Rejection | Why |
|---|---|
| `mask_too_large` | A mask covering >60 % of the frame found the background, not the object. Inpainting it would repaint the picture. |
| `mask_too_small` | <0.2 % of the frame is a speck nobody can click. |
| `mask_empty` | The segmenter returned nothing. |
| `low_detection_score` | The locator was guessing. |
| `object_not_found` | The thing the text described is not in the image. |

A rejected candidate costs one hotspot. An accepted bad mask costs the image.
So rejections are recorded with reasons rather than thrown — one failed
candidate never sinks the batch — and they ship in the manifest, because
knowing what the gate threw out is most of what makes it trustworthy.

## Providers

Every model is reached through a capability interface, never a vendor SDK:

| Capability | Fake | Real |
|---|---|---|
| `TextAnalyst` | phrase extraction | *(LLM call — one line to swap)* |
| `ObjectLocator` | seeded boxes | `replicate:grounding-dino` |
| `Segmenter` | inscribed ellipse | `replicate:segment-anything` |
| `Inpainter` | tint the mask | `replicate:sd-inpainting` *(opt-in)* |

The fakes are not stubs that return empty values — they do a real, if crude,
job, so the pipeline follows the same branches it would in production,
including the failure branches. A fake that always succeeds would hide exactly
the paths most worth testing. They are seeded, so output is identical run to
run and tests can assert on exact numbers.

Model versions are **pinned**. An unpinned model changes under you, and a
quality gate tuned to one segmenter's behaviour should not wake up talking to a
different one.

## Tests

```bash
npm test
```

18 tests, covering every rejection path, that inpainting touches *only* masked
pixels, that progress never runs backwards, and that the PNG codec round-trips
byte for byte including alpha.

## Choices worth explaining

**The highlight is derived from the mask, not generated.** The obvious design
is to ask an inpainting model for "the same object, glowing". It does not work:
a generative model re-imagines the region rather than relighting it. A detailed
brass astrolabe came back as a featureless glowing sphere; a microscope came
back as a white tube with scribbles on it. The object the reader pointed at has
to survive being highlighted, so the default lifts the masked pixels and dims
the rest — deterministic, free, instant, and it keeps every detail. `--real`
still wires the inpainter up for anyone who wants it (`useInpainter: true`).

**The inpainting mask is inverted on the way out.** Most inpainting endpoints
repaint the *white* region, and these masks mark the object in white. Passing
them straight through repaints everything *except* the object — which looks
like a broken model rather than a convention mismatch, so it is done
explicitly, with a comment.

**Retries distinguish transient from permanent.** A 429 or 5xx is worth another
attempt; a 422 means the request itself is wrong and retrying only wastes time
and money.

**The PNG codec is written, not depended on.** Encode and decode are two
functions; the alternative was a dependency tree in a repository whose point is
to be read.

## Licence

MIT © Daniel Casadevall

Part of the work at [concurrent-minds.dev](https://concurrent-minds.dev) —
real-time systems and AI generation pipelines.
