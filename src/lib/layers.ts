// Layers lab (components/LayersEditor.tsx): the masks behind "Split into layers". Each layer is an
// alpha mask (0-255, one byte per mask pixel); a pixel belongs to one layer at most. The background
// is everything no layer has.

export type Mask = Uint8Array;

/** Adds `a` (0-255 per pixel) to `layer`. `take`: the pixels leave every other layer (the brush);
 * otherwise only what no other layer has is added (a SAM click: a loose mask, such as the whole
 * scene when cycling to a bigger part, never eats a layer already made). */
export function addTo(masks: Mask[], layer: number, a: ArrayLike<number>, take = true) {
  for (let i = 0; i < a.length; i++) {
    let v = a[i];
    if (!v) continue;
    if (!take) {
      masks.forEach((m, k) => {
        if (k !== layer) v = Math.min(v, 255 - m[i]);
      });
      if (v > 0) masks[layer][i] = Math.max(masks[layer][i], v);
      continue;
    }
    masks.forEach((m, k) => {
      if (k === layer) m[i] = Math.max(m[i], v);
      else if (m[i]) m[i] = Math.min(m[i], 255 - v);
    });
  }
}

/** Removes `a` from `layer` only (those pixels go back to the background). */
export function removeFrom(mask: Mask, a: ArrayLike<number>) {
  for (let i = 0; i < a.length; i++) if (a[i]) mask[i] = Math.min(mask[i], 255 - a[i]);
}

/** SAM logits -> a hard 0/255 mask. */
export function fromLogits(logits: ArrayLike<number>): Mask {
  const out = new Uint8Array(logits.length);
  for (let i = 0; i < logits.length; i++) out[i] = logits[i] > 0 ? 255 : 0;
  return out;
}

/** How far a click's selection reaches past SAM's own edge, as a share of the long side: one cell
 * of SAM's 256² low-res mask (its threshold at 0 keeps a little to the inside, which left a rim of
 * the object out), round. It was two cells and square: ~23 px into a hand holding the object, in
 * blocks, on a 2899×2560 photo (2026-12-16). An inpaint also blends a margin of its own around the
 * mask (pipeline.rs), and the layers lab's split snaps the edge to the photo (`refineEdges`). */
export const SAM_GROW = 1 / 256;

/** Pieces smaller than this share of the largest are dropped from a click's selection: SAM's output
 * near a hand came in up to 56 pieces, specks on the nails and knuckles (same photo). An object a
 * finger cuts in two keeps both halves. */
export const SAM_SPECK = 0.05;

/** A SAM output (logits at `w`×`h`) as the selection a click at `at` (same scale) makes: specks
 * dropped (`SAM_SPECK`), enlarged to `size` when given, grown by `SAM_GROW`. */
export function samSelection(
  logits: ArrayLike<number>,
  w: number,
  h: number,
  at?: { x: number; y: number },
  size: { w: number; h: number } = { w, h },
): Mask {
  const keep = dropSpecks(fromLogits(logits), w, h, at);
  // A dropped speck's logits go below 0 so enlarging doesn't bring it back.
  const l = new Float32Array(logits.length);
  for (let i = 0; i < l.length; i++) {
    const v = logits[i];
    l[i] = v > 0 && !keep[i] ? -1 : v;
  }
  const big = size.w === w && size.h === h ? l : resizeLogits(l, w, h, size.w, size.h);
  return growRound(fromLogits(big), size.w, size.h, Math.max(1, Math.round(Math.max(size.w, size.h) * SAM_GROW)));
}

/** 4-connected pieces of the pixels where `(m[i] !== 0) === on`: a label per pixel (0: not one of
 * them), each piece's size (index = label) and whether it touches the image's border. */
function pieces(m: Mask, w: number, on: boolean) {
  const label = new Int32Array(m.length);
  const sizes = [0];
  const border = [false];
  const stack = new Int32Array(m.length);
  const is = (i: number) => (m[i] !== 0) === on && !label[i];
  for (let s = 0; s < m.length; s++) {
    if (!is(s)) continue;
    const id = sizes.length;
    let top = 0;
    let n = 0;
    let edge = false;
    stack[top++] = s;
    label[s] = id;
    while (top) {
      const i = stack[--top];
      n++;
      const x = i % w;
      if (x === 0 || x === w - 1 || i < w || i >= m.length - w) edge = true;
      if (x > 0 && is(i - 1)) (label[i - 1] = id), (stack[top++] = i - 1);
      if (x < w - 1 && is(i + 1)) (label[i + 1] = id), (stack[top++] = i + 1);
      if (i >= w && is(i - w)) (label[i - w] = id), (stack[top++] = i - w);
      if (i + w < m.length && is(i + w)) (label[i + w] = id), (stack[top++] = i + w);
    }
    sizes.push(n);
    border.push(edge);
  }
  return { label, sizes, border };
}

/** `m` without its specks and its pinholes: the piece under `at` stays, and every piece at least
 * `SAM_SPECK` of the largest; a hole smaller than that is filled (the square grow used to hide them). */
export function dropSpecks(m: Mask, w: number, h: number, at?: { x: number; y: number }): Mask {
  const { label, sizes } = pieces(m, w, true);
  if (sizes.length <= 1) return m.slice();
  const min = Math.max(...sizes) * SAM_SPECK;
  const keep = sizes.map((n) => n >= min);
  if (at) {
    const x = Math.min(w - 1, Math.max(0, Math.round(at.x)));
    const y = Math.min(h - 1, Math.max(0, Math.round(at.y)));
    keep[label[y * w + x]] = true;
  }
  keep[0] = false;
  const out = new Uint8Array(m.length);
  for (let i = 0; i < out.length; i++) if (keep[label[i]]) out[i] = 255;
  const holes = pieces(out, w, false);
  const fill = holes.sizes.map((n, id) => id > 0 && !holes.border[id] && n < min);
  for (let i = 0; i < out.length; i++) if (fill[holes.label[i]]) out[i] = 255;
  return out;
}

/** Grows a mask by a disc of radius `r` px: on where an "on" pixel is within `r` (exact Euclidean
 * distance, Felzenszwalb-Huttenlocher, O(1) per pixel). A square left blocks at corners and specks. */
export function growRound(m: Mask, w: number, h: number, r: number): Mask {
  if (r <= 0) return m.slice();
  // Only the box around the mask, `r` wider, can change: the rest stays off.
  let x0 = w;
  let y0 = h;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++)
      if (m[row + x]) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        y1 = y;
      }
  }
  const out = new Uint8Array(m.length);
  if (x1 < 0) return out;
  x0 = Math.max(0, x0 - r);
  y0 = Math.max(0, y0 - r);
  x1 = Math.min(w - 1, x1 + r);
  y1 = Math.min(h - 1, y1 + r);
  const cw = x1 - x0 + 1;
  const ch = y1 - y0 + 1;
  const crop = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) crop.set(m.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + cw), y * cw);
  const g = growRoundAll(crop, cw, ch, r);
  for (let y = 0; y < ch; y++) out.set(g.subarray(y * cw, (y + 1) * cw), (y0 + y) * w + x0);
  return out;
}

function growRoundAll(m: Mask, w: number, h: number, r: number): Mask {
  const INF = 1e20;
  const d = new Float32Array(m.length);
  for (let i = 0; i < m.length; i++) d[i] = m[i] ? 0 : INF;
  const n = Math.max(w, h);
  const f = new Float64Array(n);
  const out1 = new Float64Array(n);
  const v = new Int32Array(n);
  const z = new Float64Array(n + 1);
  // Squared distance along one line (lower envelope of parabolas).
  const line = (len: number) => {
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < len; q++) {
      if (f[q] >= INF) continue;
      if (f[v[k]] >= INF) {
        v[k] = q;
        continue;
      }
      let sp = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (k > 0 && sp <= z[k]) {
        k--;
        sp = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = sp;
      z[k + 1] = INF;
    }
    if (f[v[0]] >= INF) {
      for (let q = 0; q < len; q++) out1[q] = INF;
      return;
    }
    k = 0;
    for (let q = 0; q < len; q++) {
      while (z[k + 1] < q) k++;
      out1[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
    }
  };
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = d[y * w + x];
    line(h);
    for (let y = 0; y < h; y++) d[y * w + x] = out1[y];
  }
  const out = new Uint8Array(m.length);
  const r2 = r * r;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) f[x] = d[row + x];
    line(w);
    for (let x = 0; x < w; x++) out[row + x] = out1[x] <= r2 ? 255 : 0;
  }
  return out;
}

/** SAM logits at `w`×`h` resized to `W`×`H` (bilinear, pixel centres aligned), as SAM's decoder
 * resizes its own 256² output. Lets a click be decoded at most 1024 px and only the chosen mask be
 * enlarged: decoding all four outputs at 2048 px blocked the page ~0.4 s per click (Chromium,
 * 2899×2560 photo, 2026-12-16). */
export function resizeLogits(logits: ArrayLike<number>, w: number, h: number, W: number, H: number): Float32Array {
  const out = new Float32Array(W * H);
  if (w === W && h === H) {
    out.set(logits);
    return out;
  }
  const sx = w / W;
  const sy = h / H;
  for (let Y = 0; Y < H; Y++) {
    const fy = Math.min(h - 1, Math.max(0, (Y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(h - 1, y0 + 1);
    const ty = fy - y0;
    for (let X = 0; X < W; X++) {
      const fx = Math.min(w - 1, Math.max(0, (X + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(w - 1, x0 + 1);
      const tx = fx - x0;
      const a = logits[y0 * w + x0] + (logits[y0 * w + x1] - logits[y0 * w + x0]) * tx;
      const b = logits[y1 * w + x0] + (logits[y1 * w + x1] - logits[y1 * w + x0]) * tx;
      out[Y * W + X] = a + (b - a) * ty;
    }
  }
  return out;
}

/** What one edit changed in a mask: the box around the changed pixels, before and after. An undo
 * step keeps only this: whole copies of every changed layer took ~7 MB per click at 2048 px. */
export interface MaskPatch {
  x: number;
  y: number;
  w: number;
  h: number;
  before: Uint8Array;
  after: Uint8Array;
}

/** The patch from `before` to `after` (`w` wide), or null when nothing changed. */
export function diffMask(before: Mask, after: Mask, w: number): MaskPatch | null {
  const h = Math.floor(after.length / w);
  let x0 = w;
  let y0 = h;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++)
      if (before[row + x] !== after[row + x]) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        y1 = y;
      }
  }
  if (x1 < 0) return null;
  const pw = x1 - x0 + 1;
  const ph = y1 - y0 + 1;
  const crop = (m: Mask) => {
    const out = new Uint8Array(pw * ph);
    for (let y = 0; y < ph; y++) out.set(m.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + pw), y * pw);
    return out;
  };
  return { x: x0, y: y0, w: pw, h: ph, before: crop(before), after: crop(after) };
}

/** Writes a patch's `side` back into `m` (`w` wide): undo puts "before", redo "after". */
export function applyPatch(m: Mask, w: number, p: MaskPatch, side: "before" | "after") {
  const src = p[side];
  for (let y = 0; y < p.h; y++) m.set(src.subarray(y * p.w, (y + 1) * p.w), (p.y + y) * w + p.x);
}

/** Per pixel, the largest alpha of any layer: the background's holes. */
export function union(masks: Mask[], n: number): Mask {
  const out = new Uint8Array(n);
  for (const m of masks) for (let i = 0; i < n; i++) if (m[i] > out[i]) out[i] = m[i];
  return out;
}

/** Grows a mask by `r` px (square max filter, separable). */
export function dilate(m: Mask, w: number, h: number, r: number): Mask {
  r = Math.round(r);
  if (r <= 0) return m.slice();
  return maxFilter(m, w, h, r, r, r, r);
}

/** Per pixel, the largest value in the box [x - left, x + right] × [y - up, y + down] (clamped to
 * the image), as two line passes. Each line uses van Herk / Gil-Werman: O(1) per pixel whatever the
 * reach. The plain loop took O(reach) per pixel: ~150 ms for one click's selection at 2048 px
 * (reach 16), most of what blocked the layers lab per click (Node 22, 2026-12-16). */
function maxFilter(m: Mask, w: number, h: number, left: number, right: number, up: number, down: number): Mask {
  const tmp = new Uint8Array(m.length);
  const out = new Uint8Array(m.length);
  maxLines(m, tmp, w, h, 1, w, left, right); // rows
  maxLines(tmp, out, h, w, w, 1, up, down); // columns
  return out;
}

/** `count` lines of `len` values (`step` apart, lines `stride` apart): dst[i] = max src[i - a .. i + b]. */
function maxLines(src: Mask, dst: Mask, len: number, count: number, step: number, stride: number, a: number, b: number) {
  a = Math.max(0, Math.round(a));
  b = Math.max(0, Math.round(b));
  const k = a + b + 1;
  // The line with `a` zeros before and enough after for whole blocks of `k` (zeros never win a max).
  const n = Math.ceil((len + a + b) / k) * k;
  const pad = new Uint8Array(n);
  const g = new Uint8Array(n); // max from the start of its block
  const hh = new Uint8Array(n); // max to the end of its block
  for (let c = 0; c < count; c++) {
    const base = c * stride;
    for (let i = 0; i < len; i++) pad[a + i] = src[base + i * step];
    for (let s0 = 0; s0 < n; s0 += k) {
      const e = s0 + k - 1;
      let v = (g[s0] = pad[s0]);
      for (let j = s0 + 1; j <= e; j++) g[j] = v = v > pad[j] ? v : pad[j];
      v = hh[e] = pad[e];
      for (let j = e - 1; j >= s0; j--) hh[j] = v = v > pad[j] ? v : pad[j];
    }
    // Output i's window is [i, i + k - 1] in `pad`: the end of one block and the start of the next.
    for (let i = 0; i < len; i++) {
      const x = hh[i];
      const y = g[i + k - 1];
      dst[base + i * step] = x > y ? x : y;
    }
  }
}

/** SAM's multimask outputs to try for one click, best first: the highest predicted IoU, then the
 * others from the smallest to the largest. Clicking the same spot again moves to the next one
 * (part -> whole); index 0, the single-mask output, is left out (S1: unreliable on one point). */
export function maskOrder(iou: number[], areas: number[]): number[] {
  const idx = [1, 2, 3].filter((i) => i < iou.length);
  if (!idx.length) return [0];
  const best = idx.reduce((a, b) => (iou[b] > iou[a] ? b : a));
  return [best, ...idx.filter((i) => i !== best).sort((a, b) => areas[a] - areas[b])];
}

/** Count of pixels with any alpha. */
export function area(m: ArrayLike<number>): number {
  let n = 0;
  for (let i = 0; i < m.length; i++) if (m[i]) n++;
  return n;
}

/** A file name part from a layer name. */
export function fileSafe(name: string): string {
  return name.replace(/[\\/:*?"<>|]+/g, " ").replace(/\s+/g, " ").trim() || "layer";
}

/** Shrinks a mask by `r` px (the opposite of `dilate`). */
export function erode(m: Mask, w: number, h: number, r: number): Mask {
  const inv = new Uint8Array(m.length);
  for (let i = 0; i < m.length; i++) inv[i] = 255 - m[i];
  const g = dilate(inv, w, h, r);
  for (let i = 0; i < g.length; i++) g[i] = 255 - g[i];
  return g;
}

/** Grows a mask by a different amount each way (px): `down` = towards the bottom of the image. */
export function grow(m: Mask, w: number, h: number, by: { left: number; right: number; up: number; down: number }): Mask {
  // Output pixel x is on if an input pixel in [x - right, x + left] is (the mask moved right by up
  // to `right`, left by up to `left`); the same with rows.
  return maxFilter(m, w, h, by.right, by.left, by.down, by.up);
}

/** Mean of `a` over a (2r+1)² box, clamped at the borders (integral image). */
function boxMean(a: Float32Array, w: number, h: number, r: number): Float32Array {
  const ii = new Float64Array((w + 1) * (h + 1));
  for (let y = 0; y < h; y++) {
    let row = 0;
    for (let x = 0; x < w; x++) {
      row += a[y * w + x];
      ii[(y + 1) * (w + 1) + x + 1] = ii[y * (w + 1) + x + 1] + row;
    }
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(h, y + r + 1);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(w, x + r + 1);
      const s = ii[y1 * (w + 1) + x1] - ii[y0 * (w + 1) + x1] - ii[y1 * (w + 1) + x0] + ii[y0 * (w + 1) + x0];
      out[y * w + x] = s / ((y1 - y0) * (x1 - x0));
    }
  }
  return out;
}

/** A cut-out's edge snapped to the photo's edges, soft (anti-aliased) instead of SAM's stepped
 * yes/no: a guided filter (He et al.) of the mask with the photo's grey levels as the guide, kept to
 * a band of `r` px around the edge (inside: solid, outside: empty, so textures inside an object
 * never punch holes in it). `gray`: 0-1 per pixel. Works on the mask's bounding box only. */
export function refineEdges(m: Mask, gray: ArrayLike<number>, w: number, h: number, r: number, eps = 1e-3): Mask {
  let x0 = w;
  let y0 = h;
  let x1 = -1;
  let y1 = -1;
  for (let i = 0; i < m.length; i++)
    if (m[i]) {
      const x = i % w;
      const y = (i / w) | 0;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  if (x1 < 0 || r < 1) return m.slice();
  const pad = 3 * r;
  x0 = Math.max(0, x0 - pad);
  y0 = Math.max(0, y0 - pad);
  x1 = Math.min(w - 1, x1 + pad);
  y1 = Math.min(h - 1, y1 + pad);
  const cw = x1 - x0 + 1;
  const ch = y1 - y0 + 1;
  const I = new Float32Array(cw * ch);
  const p = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) {
      const k = (y + y0) * w + x + x0;
      I[y * cw + x] = gray[k];
      p[y * cw + x] = m[k];
    }
  const P = Float32Array.from(p, (v) => v / 255);
  const mI = boxMean(I, cw, ch, r);
  const mP = boxMean(P, cw, ch, r);
  const II = boxMean(I.map((v) => v * v), cw, ch, r);
  const IP = boxMean(I.map((v, i) => v * P[i]), cw, ch, r);
  const A = new Float32Array(cw * ch);
  const B = new Float32Array(cw * ch);
  for (let i = 0; i < A.length; i++) {
    const varI = II[i] - mI[i] * mI[i];
    A[i] = (IP[i] - mI[i] * mP[i]) / (varI + eps);
    B[i] = mP[i] - A[i] * mI[i];
  }
  const mA = boxMean(A, cw, ch, r);
  const mB = boxMean(B, cw, ch, r);
  const inner = erode(p, cw, ch, r);
  const outer = dilate(p, cw, ch, r);
  const out = m.slice();
  for (let y = 0; y < ch; y++)
    for (let x = 0; x < cw; x++) {
      const i = y * cw + x;
      const k = (y + y0) * w + x + x0;
      if (inner[i]) out[k] = 255;
      else if (!outer[i]) out[k] = 0;
      else {
        // The filter's ramp is as wide as the box: a contrast curve around 0.5 keeps the edge where
        // it snapped and about 2 px soft (anti-aliased, not blurred).
        const q = mA[i] * I[i] + mB[i];
        out[k] = Math.round(Math.min(1, Math.max(0, (q - 0.5) * 2.5 + 0.5)) * 255);
      }
    }
  return out;
}
