import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// A fake onnxruntime-web: counts the sessions made and released, and checks no session runs twice at once.
const created: { release: ReturnType<typeof vi.fn>; running: number; overlap: boolean }[] = [];
let failCreate = false;
vi.mock("onnxruntime-web", () => {
  class Tensor {
    disposed = false;
    constructor(
      public type: string,
      public data: Float32Array,
      public dims: number[],
    ) {}
    dispose() {
      this.disposed = true;
    }
  }
  return {
    env: {},
    Tensor,
    InferenceSession: {
      create: vi.fn(async (url: string) => {
        if (failCreate) throw new Error("no model");
        const s = {
          release: vi.fn(async () => {}),
          running: 0,
          overlap: false,
          async run(feeds: Record<string, Tensor>) {
            if (s.running++) s.overlap = true;
            await new Promise((r) => setTimeout(r, 5));
            s.running--;
            if (url.includes("encoder")) return { image_embeddings: new Tensor("float32", new Float32Array(4), [1, 4]) };
            const [h, w] = feeds.orig_im_size.data;
            return {
              masks: new Tensor("float32", new Float32Array(4 * w * h), [1, 4, h, w]),
              iou_predictions: new Tensor("float32", new Float32Array(4), [1, 4]),
            };
          },
        };
        created.push(s);
        return s;
      }),
    },
  };
});
let installed = true;
vi.mock("./api", () => ({
  api: { segmentStatus: async () => ({ installed, bytes: 1 }) },
  urls: { segmentModel: (f: string) => `/segment/models/${f}` },
}));

const { Segmenter, preloadSam, releaseSamSessions } = await import("./sam");

/** A 2x2 canvas stand-in: jsdom has no 2D context. */
beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    drawImage() {},
    getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
  } as unknown as CanvasRenderingContext2D);
});
afterEach(async () => {
  await releaseSamSessions();
  created.length = 0;
  failCreate = false;
  installed = true;
  vi.restoreAllMocks();
});

const img = {} as CanvasImageSource;

describe("Segmenter", () => {
  it("shares one encoder and one decoder across every load", async () => {
    const a = await Segmenter.load(false);
    const b = await Segmenter.load(false);
    const c = await Segmenter.load(false);
    expect(a && b && c).toBeTruthy();
    // Before: 2 new sessions per load (6 here), never released.
    expect(created).toHaveLength(2);
  });

  it("keeps each image's encoding apart and never runs a session twice at once", async () => {
    const a = (await Segmenter.load(false))!;
    const b = (await Segmenter.load(false))!;
    await Promise.all([a.encode(img, 2, 2), b.encode(img, 3, 3)]);
    const [ra, rb] = await Promise.all([a.predict([{ x: 1, y: 1, label: 1 }], 2, 2), b.predict([{ x: 1, y: 1, label: 1 }], 3, 3)]);
    expect(ra.masks[0]).toHaveLength(4);
    expect(rb.masks[0]).toHaveLength(9);
    expect(created.some((s) => s.overlap)).toBe(false);
  });

  it("frees the previous encoding when it encodes again, and on dispose", async () => {
    const a = (await Segmenter.load(false))!;
    await a.encode(img, 2, 2);
    const first = (a as unknown as { emb: { disposed: boolean } }).emb;
    await a.encode(img, 2, 2);
    expect(first.disposed).toBe(true);
    a.dispose();
    await expect(a.predict([{ x: 0, y: 0, label: 1 }], 2, 2)).rejects.toThrow("encode first");
  });

  it("tries again after a failed load", async () => {
    failCreate = true;
    await expect(Segmenter.load(false)).rejects.toThrow("no model");
    failCreate = false;
    expect(await Segmenter.load(false)).toBeTruthy();
    expect(created).toHaveLength(2);
  });

  it("releases the shared sessions", async () => {
    await Segmenter.load(false);
    const [enc, dec] = created;
    await releaseSamSessions();
    expect(enc.release).toHaveBeenCalledOnce();
    expect(dec.release).toHaveBeenCalledOnce();
  });

  it("preloads the sessions at startup, and Select then uses them", async () => {
    await preloadSam(0);
    expect(created).toHaveLength(2);
    // The app's editors load the WebGPU-first set, the one preloaded: nothing new is made.
    expect(await Segmenter.load(true)).toBeTruthy();
    expect(await Segmenter.load()).toBeTruthy();
    expect(created).toHaveLength(2);
  });

  it("never downloads the model to preload it", async () => {
    installed = false;
    await preloadSam(0);
    expect(created).toHaveLength(0);
  });
});
