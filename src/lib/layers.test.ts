import { describe, expect, it } from "vitest";
import { addTo, applyPatch, diffMask, dilate, dropSpecks, growRound, erode, fileSafe, fromLogits, grow, maskOrder, refineEdges, removeFrom, resizeLogits, samSelection, union } from "./layers";

describe("layers lab masks", () => {
  it("adding to a layer takes the pixels from the others", () => {
    const masks = [new Uint8Array([255, 255, 0]), new Uint8Array([0, 0, 0])];
    addTo(masks, 1, [0, 255, 255]);
    expect([...masks[0]]).toEqual([255, 0, 0]);
    expect([...masks[1]]).toEqual([0, 255, 255]);
  });

  it("a soft stroke leaves the rest of the other layer's alpha", () => {
    const masks = [new Uint8Array([255]), new Uint8Array([0])];
    addTo(masks, 1, [100]);
    expect([...masks[0]]).toEqual([155]);
    expect([...masks[1]]).toEqual([100]);
  });

  it("a click only takes what no other layer has", () => {
    const masks = [new Uint8Array([255, 0, 100]), new Uint8Array([0, 0, 0])];
    addTo(masks, 1, [255, 255, 255], false);
    expect([...masks[0]]).toEqual([255, 0, 100]);
    expect([...masks[1]]).toEqual([0, 255, 155]);
  });

  it("removing gives the pixels back to the background only", () => {
    const m = new Uint8Array([255, 255]);
    removeFrom(m, [255, 0]);
    expect([...m]).toEqual([0, 255]);
  });

  it("logits above 0 are selected; union takes the largest alpha", () => {
    expect([...fromLogits([-1, 0, 0.5])]).toEqual([0, 0, 255]);
    expect([...union([new Uint8Array([10, 0]), new Uint8Array([5, 200])], 2)]).toEqual([10, 200]);
  });

  it("dilate grows by r in both directions and stays inside the image", () => {
    const w = 5;
    const h = 5;
    const m = new Uint8Array(w * h);
    m[2 * w + 2] = 255;
    const d = dilate(m, w, h, 1);
    const on = [...d].map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    expect(on).toEqual([6, 7, 8, 11, 12, 13, 16, 17, 18]);
    expect([...dilate(m, w, h, 0)]).toEqual([...m]);
  });

  it("mask order: best IoU first, then smallest to largest", () => {
    expect(maskOrder([0.99, 0.89, 1.01, 0.82], [0.2, 0.17, 0.196, 0.275])).toEqual([2, 1, 3]);
    expect(maskOrder([0.5], [0.1])).toEqual([0]);
  });

  it("file names lose the characters Windows refuses", () => {
    expect(fileSafe('a/b: "c"')).toBe("a b c");
    expect(fileSafe("  ")).toBe("layer");
  });

  it("erode shrinks what dilate grows", () => {
    const w = 7;
    const m = new Uint8Array(w * w);
    m[3 * w + 3] = 255;
    expect([...erode(dilate(m, w, w, 2), w, w, 2)]).toEqual([...m]);
  });

  it("grow reaches further down than up", () => {
    const w = 1;
    const h = 9;
    const m = new Uint8Array(h);
    m[4] = 255;
    const g = grow(m, w, h, { left: 0, right: 0, up: 1, down: 3 });
    expect([...g].map((v) => (v ? 1 : 0))).toEqual([0, 0, 0, 1, 1, 1, 1, 1, 0]);
  });

  it("refineEdges snaps a stepped mask to the photo's edge and keeps the inside solid", () => {
    // The photo: a bright disc (r 10) on dark; the mask: the same disc in 4 px steps (SAM-like).
    const w = 40;
    const h = 40;
    const gray = new Float32Array(w * h);
    const coarse = new Uint8Array(w * h);
    const truth = new Uint8Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const inDisc = Math.hypot(x - 20, y - 20) <= 10;
        gray[y * w + x] = inDisc ? 0.8 : 0.1;
        truth[y * w + x] = inDisc ? 255 : 0;
        coarse[y * w + x] = Math.hypot((x >> 2) * 4 + 2 - 20, (y >> 2) * 4 + 2 - 20) <= 10 ? 255 : 0;
      }
    const err = (m: Uint8Array) => m.reduce((s, v, i) => s + Math.abs(v - truth[i]), 0);
    const refined = refineEdges(coarse, gray, w, h, 4);
    expect(err(refined)).toBeLessThan(err(coarse) * 0.5);
    expect(refined[20 * w + 20]).toBe(255);
    expect(refined[0]).toBe(0);
  });
});

describe("samSelection", () => {
  it("takes SAM's object and a round rim past it, one low-res cell wide", () => {
    // 512 px: one cell of 256 = 2 px.
    const w = 512;
    const h = 512;
    const logits = new Float32Array(w * h).fill(-5);
    for (let y = 200; y < 300; y++) for (let x = 200; x < 300; x++) logits[y * w + x] = 3;
    const m = samSelection(logits, w, h);
    expect(m[250 * w + 250]).toBe(255);
    expect(m[250 * w + 198]).toBe(255);
    expect(m[250 * w + 301]).toBe(255);
    expect(m[250 * w + 197]).toBe(0);
    expect(m[197 * w + 250]).toBe(0);
    // Round: a corner grows less than a side (the square left blocks).
    expect(m[198 * w + 198]).toBe(0);
    expect(m[199 * w + 199]).toBe(255);
  });
});

describe("resizeLogits", () => {
  it("keeps the size as it is", () => {
    const l = new Float32Array([1, -2, 3, -4]);
    expect(Array.from(resizeLogits(l, 2, 2, 2, 2))).toEqual([1, -2, 3, -4]);
  });

  it("enlarges smoothly, the edge where the sign changes staying in place", () => {
    // Left half selected (> 0), right half not, at 4 px; at 8 px the edge stays in the middle.
    const l = new Float32Array([1, 1, -1, -1, 1, 1, -1, -1]);
    const big = resizeLogits(l, 4, 2, 8, 4);
    expect(big).toHaveLength(32);
    for (let y = 0; y < 4; y++) {
      const row = Array.from(big.slice(y * 8, y * 8 + 8)).map((v) => (v > 0 ? 1 : 0));
      expect(row).toEqual([1, 1, 1, 1, 0, 0, 0, 0]);
    }
    expect(Math.max(...big)).toBeLessThanOrEqual(1);
    expect(Math.min(...big)).toBeGreaterThanOrEqual(-1);
  });

  it("gives the same selection as decoding at full size, for a disc", () => {
    // A disc's logits (signed distance) at 64 px and at 256 px: the enlarged one matches within a pixel's ring.
    const disc = (n: number) => Float32Array.from({ length: n * n }, (_, i) => n / 4 - Math.hypot((i % n) + 0.5 - n / 2, Math.floor(i / n) + 0.5 - n / 2));
    const big = resizeLogits(disc(64), 64, 64, 256, 256);
    const ref = disc(256);
    let differ = 0;
    for (let i = 0; i < ref.length; i++) if (big[i] > 0 !== ref[i] > 0) differ++;
    expect(differ / ref.length).toBeLessThan(0.01);
  });
});

describe("max filter (dilate, erode, grow)", () => {
  /** The plain loop they used before, as the reference. */
  const naive = (m: Uint8Array, w: number, h: number, l: number, r: number, u: number, d: number) => {
    const out = new Uint8Array(m.length);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let v = 0;
        for (let yy = Math.max(0, y - u); yy <= Math.min(h - 1, y + d); yy++)
          for (let xx = Math.max(0, x - l); xx <= Math.min(w - 1, x + r); xx++) v = Math.max(v, m[yy * w + xx]);
        out[y * w + x] = v;
      }
    return out;
  };
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const sizes: [number, number][] = [[1, 1], [1, 9], [13, 1], [17, 11], [40, 23]];

  it("dilate gives the same result as the plain loop, for every reach", () => {
    for (const [w, h] of sizes)
      for (const r of [1, 2, 3, 5, 8, 30]) {
        const m = Uint8Array.from({ length: w * h }, () => (rnd() < 0.1 ? Math.floor(rnd() * 256) : 0));
        expect(Array.from(dilate(m, w, h, r)), `${w}x${h} r${r}`).toEqual(Array.from(naive(m, w, h, r, r, r, r)));
        const inv = Uint8Array.from(m, (v) => 255 - v);
        const ref = Uint8Array.from(naive(inv, w, h, r, r, r, r), (v) => 255 - v);
        expect(Array.from(erode(m, w, h, r)), `erode ${w}x${h} r${r}`).toEqual(Array.from(ref));
      }
  });

  it("grow reaches each side by its own amount", () => {
    for (const [w, h] of sizes)
      for (const by of [{ left: 0, right: 3, up: 1, down: 0 }, { left: 4, right: 0, up: 0, down: 6 }, { left: 2, right: 5, up: 3, down: 1 }]) {
        const m = Uint8Array.from({ length: w * h }, () => (rnd() < 0.05 ? 255 : 0));
        expect(Array.from(grow(m, w, h, by))).toEqual(Array.from(naive(m, w, h, by.right, by.left, by.down, by.up)));
      }
  });
});


describe("undo patches", () => {
  it("keeps only the changed box, and undo/redo give back each mask exactly", () => {
    const w = 10;
    const before = new Uint8Array(w * 8);
    before[5] = 9; // outside the change: never touched
    const after = before.slice();
    for (const [x, y] of [[2, 3], [6, 4], [4, 6]]) after[y * w + x] = 255;
    const p = diffMask(before, after, w)!;
    expect([p.x, p.y, p.w, p.h]).toEqual([2, 3, 5, 4]);
    expect(p.before).toHaveLength(20);
    const m = after.slice();
    applyPatch(m, w, p, "before");
    expect(Array.from(m)).toEqual(Array.from(before));
    applyPatch(m, w, p, "after");
    expect(Array.from(m)).toEqual(Array.from(after));
  });

  it("is null when nothing changed", () => {
    const m = Uint8Array.from({ length: 12 }, (_, i) => i);
    expect(diffMask(m, m.slice(), 4)).toBeNull();
  });
});

describe("a click's selection", () => {
  const blank = (w: number, h: number) => new Uint8Array(w * h);
  const fill = (m: Uint8Array, w: number, x0: number, y0: number, x1: number, y1: number) => {
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) m[y * w + x] = 255;
  };
  const count = (m: Uint8Array) => m.reduce((n, v) => n + (v ? 1 : 0), 0);

  it("drops specks, keeps both halves of an object cut in two and the piece clicked", () => {
    const w = 40;
    const m = blank(w, 40);
    fill(m, w, 0, 0, 19, 9); // 200 px
    fill(m, w, 0, 12, 19, 19); // 160 px: the other half
    fill(m, w, 30, 30, 31, 31); // 4 px: a speck
    fill(m, w, 35, 35, 36, 36); // 4 px: a speck, clicked
    const out = dropSpecks(m, w, 40, { x: 35.4, y: 36 });
    expect(count(out)).toBe(200 + 160 + 4);
    expect(out[30 * w + 30]).toBe(0);
    expect(out[35 * w + 35]).toBe(255);
  });

  it("fills pinholes, not a real hole or a gap open to the border", () => {
    const w = 40;
    const m = blank(w, 40);
    fill(m, w, 5, 5, 34, 34); // 900 px
    m[10 * w + 10] = 0; // a pinhole
    for (let y = 15; y <= 24; y++) for (let x = 15; x <= 24; x++) m[y * w + x] = 0; // a real hole: 100 px >= 5 %
    const out = dropSpecks(m, w, 40);
    expect(out[10 * w + 10]).toBe(255);
    expect(out[20 * w + 20]).toBe(0);
    expect(out[0]).toBe(0);
  });

  it("leaves a mask in one piece as it is", () => {
    const m = blank(10, 10);
    fill(m, 10, 2, 2, 5, 5);
    expect(Array.from(dropSpecks(m, 10, 10))).toEqual(Array.from(m));
  });

  it("grows by a disc: exactly the pixels within the radius", () => {
    const w = 31;
    const h = 23;
    const m = blank(w, h);
    m[11 * w + 15] = 255;
    m[3 * w + 2] = 255;
    for (const r of [1, 3, 6]) {
      const out = growRound(m, w, h, r);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const near = Math.min((x - 15) ** 2 + (y - 11) ** 2, (x - 2) ** 2 + (y - 3) ** 2) <= r * r;
          expect(out[y * w + x], `r${r} ${x},${y}`).toBe(near ? 255 : 0);
        }
    }
    expect(Array.from(growRound(blank(5, 5), 5, 5, 2))).toEqual(Array.from(blank(5, 5)));
  });

  it("is grown at the size asked for, without the specks", () => {
    const w = 64;
    const l = new Float32Array(w * w).fill(-5);
    for (let y = 10; y < 40; y++) for (let x = 10; x < 40; x++) l[y * w + x] = 5; // the object
    l[60 * w + 60] = 5; // a speck
    const sel = samSelection(l, w, w, { x: 20, y: 20 }, { w: 256, h: 256 });
    expect(sel).toHaveLength(256 * 256);
    expect(sel[240 * 256 + 241]).toBe(0);
    expect(sel[100 * 256 + 100]).toBe(255);
    // Grown a little (1/256 of the side: 1 px here) past the edge, which sits near 40 px x 4 = 160.
    const row = Array.from(sel.subarray(100 * 256, 101 * 256));
    const right = row.lastIndexOf(255);
    expect(right).toBeGreaterThanOrEqual(158);
    expect(right).toBeLessThanOrEqual(162);
  });
});
