"use client";

import { useEffect, useRef } from "react";

import { decode, type Layer } from "@/lib/decoder";
import { toCode, toMap, toSheet } from "@/lib/map";
import type { Run } from "@/lib/types";

import { Picture } from "../film";

const N = 22;
const SIDE = 28;
const SIZE = N * SIDE;

/** The decoder at every place on the map, as one contact sheet, with a loupe to look closer. */
export function Sheet({
  run,
  layers,
  spot,
  onMove,
  picture,
  shown,
  classNames,
}: {
  run: Run;
  layers: Layer[];
  spot: [number, number];
  onMove: (spot: [number, number]) => void;
  picture: Float32Array;
  /** Whose codes are marked: one class, all of them, or none. */
  shown: number | "all" | null;
  classNames: string[];
}) {
  const base = useRef<HTMLCanvasElement>(null);
  const marks = useRef<HTMLCanvasElement>(null);
  const { plane, points, labels } = run.latent;

  useEffect(() => {
    const context = base.current?.getContext("2d");
    if (!context) return;
    let alive = true;
    let row = 0;
    const develop = () => {
      // A few rows at a time, so that the page stays responsive while the sheet develops.
      const until = performance.now() + 30;
      while (alive && row < N && performance.now() < until) {
        const strip = context.createImageData(SIZE, SIDE);
        for (let column = 0; column < N; column++) {
          const at: [number, number] = [(column + 0.5) / N, (row + 0.5) / N];
          const values = decode(layers, toCode(plane, toMap(plane, at)));
          for (let i = 0; i < values.length; i++) {
            const to = 4 * (Math.floor(i / SIDE) * SIZE + column * SIDE + (i % SIDE));
            const v = values[i] * 255;
            strip.data.set([v, v, v, 255], to);
          }
        }
        context.putImageData(strip, 0, row * SIDE);
        row++;
      }
      if (alive && row < N) setTimeout(develop, 0);
    };
    develop();
    return () => {
      alive = false;
    };
  }, [layers, plane]);

  useEffect(() => {
    const context = marks.current?.getContext("2d");
    if (!context) return;
    const size = 2 * SIZE;
    context.clearRect(0, 0, size, size);
    if (shown === null) return;
    context.fillStyle = "rgb(0 0 0 / 0.62)";
    context.fillRect(0, 0, size, size);
    context.fillStyle = "#f0b23c";
    points.forEach((point, i) => {
      if (shown !== "all" && labels[i] !== shown) return;
      const [x, y] = toSheet(plane, point);
      context.beginPath();
      context.arc(x * size, y * size, shown === "all" ? 3.2 : 5, 0, 7);
      context.fill();
    });
  }, [shown, plane, points, labels]);

  const point = (event: React.PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const clamp = (v: number) => Math.min(1, Math.max(0, v));
    onMove([
      clamp((event.clientX - box.left) / box.width),
      clamp((event.clientY - box.top) / box.height),
    ]);
  };
  const STEP: Record<string, [number, number]> = {
    ArrowLeft: [-1, 0],
    ArrowRight: [1, 0],
    ArrowUp: [0, -1],
    ArrowDown: [0, 1],
  };
  return (
    <div
      role="application"
      aria-label={`Map of codes. Arrow keys move the loupe.${shown === null ? "" : ` Marked: ${shown === "all" ? "all test images" : classNames[shown]}.`}`}
      tabIndex={0}
      className="focus-visible:ring-ring relative aspect-square w-full cursor-none touch-none bg-black outline-none select-none focus-visible:ring-3"
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId);
        point(event);
      }}
      onPointerMove={(event) => {
        if (event.pointerType === "mouse" || event.buttons) point(event);
      }}
      onKeyDown={(event) => {
        const step = STEP[event.key];
        if (!step) return;
        event.preventDefault();
        const size = event.shiftKey ? 0.05 : 0.01;
        onMove([
          Math.min(1, Math.max(0, spot[0] + step[0] * size)),
          Math.min(1, Math.max(0, spot[1] + step[1] * size)),
        ]);
      }}
    >
      <canvas ref={base} width={SIZE} height={SIZE} className="absolute inset-0 size-full" />
      <canvas
        ref={marks}
        width={2 * SIZE}
        height={2 * SIZE}
        className="absolute inset-0 size-full"
      />
      <div
        className="pointer-events-none absolute size-24 -translate-1/2 overflow-hidden rounded-full border-[3px] border-[#d9dddf] bg-black shadow-[0_0_0_2px_#141617,0_6px_18px_rgb(0_0_0/0.55)]"
        style={{ left: `${100 * spot[0]}%`, top: `${100 * spot[1]}%` }}
      >
        <Picture pixels={picture} label="" className="size-full" />
      </div>
    </div>
  );
}
