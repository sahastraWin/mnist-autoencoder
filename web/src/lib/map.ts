import type { Plane } from "./types.ts";

/** Where on the sheet, from 0 to 1 and from the top left, a place on the map is. */
export const toSheet = (plane: Plane, [a, b]: [number, number]): [number, number] => {
  const [left, right, bottom, top] = plane.extent;
  return [(a - left) / (right - left), (top - b) / (top - bottom)];
};

export const toMap = (plane: Plane, [x, y]: [number, number]): [number, number] => {
  const [left, right, bottom, top] = plane.extent;
  return [left + x * (right - left), top - y * (top - bottom)];
};

/** The code that belongs to a place on the map. */
export const toCode = (plane: Plane, [a, b]: [number, number]): number[] =>
  plane.origin.map((o, i) => o + a * plane.right[i] + b * plane.up[i]);

/**
 * Which class the test images around a place belong to. Null if hardly any image has its code
 * within 4% of the width of the map: the decoder has seen little or nothing there.
 */
export function around(
  plane: Plane,
  points: [number, number][],
  labels: number[],
  [a, b]: [number, number],
): { label: number; share: number; images: number } | null {
  const reach = 0.04 * (plane.extent[1] - plane.extent[0]);
  const votes = new Map<number, number>();
  let images = 0;
  points.forEach(([x, y], i) => {
    if ((x - a) ** 2 + (y - b) ** 2 > reach ** 2) return;
    images++;
    votes.set(labels[i], (votes.get(labels[i]) ?? 0) + 1);
  });
  if (images < 3) return null;
  const [label, most] = [...votes].sort((p, q) => q[1] - p[1])[0];
  return { label, share: most / images, images };
}

/** base64 to bytes */
export const bytes = (text: string) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

/** Round numbers that cover a range. */
export function ticks(low: number, high: number, about = 4): number[] {
  const rough = (high - low) / about || 1;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough) ?? power;
  const found = [];
  for (let t = Math.ceil(low / step - 1e-9) * step; t <= high + step * 1e-6; t += step)
    found.push(Number(t.toPrecision(6)));
  return found;
}

/** A place where the test images agree on a class, as near to the middle of the sheet as possible. */
export function clearSpot(
  plane: Plane,
  points: [number, number][],
  labels: number[],
): [number, number] {
  let best: [number, number] = [0.5, 0.5];
  let most = -Infinity;
  // Every eighth point is enough to find one, and keeps this fast.
  for (let i = 0; i < points.length; i += 8) {
    const [x, y] = toSheet(plane, points[i]);
    if (x < 0.1 || x > 0.9 || y < 0.1 || y > 0.9) continue;
    const near = around(plane, points, labels, points[i]);
    if (!near || near.images < 8) continue;
    const score = near.share - 0.5 * Math.hypot(x - 0.5, y - 0.5);
    if (score > most) [best, most] = [[x, y], score];
  }
  return best;
}
