"use client";

import { useEffect, useRef } from "react";

import { bytes } from "@/lib/map";
import { cn } from "@/lib/utils";

/** A 28 x 28 image, given as base64 or as values from 0 to 1. */
export function Picture({
  pixels,
  label,
  className,
}: {
  pixels: string | Float32Array;
  label: string;
  className?: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(28, 28);
    const values = typeof pixels === "string" ? bytes(pixels) : pixels;
    const scale = typeof pixels === "string" ? 1 : 255;
    for (let i = 0; i < 784; i++) {
      const v = values[i] * scale;
      image.data.set([v, v, v, 255], 4 * i);
    }
    context.putImageData(image, 0, 0);
  }, [pixels]);
  return (
    <canvas
      ref={canvas}
      width={28}
      height={28}
      role="img"
      aria-label={label}
      className={cn("block aspect-square w-full bg-black [image-rendering:pixelated]", className)}
    />
  );
}

/** A strip of film. The edge print says what is on it. */
export function FilmStrip({
  edge,
  children,
  className,
}: {
  edge: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("bg-film overflow-x-auto", className)}>
      <div className="w-full min-w-max">
        <div className="holes" />
        <div className="text-print font-edge flex items-baseline gap-4 px-2 pb-1 text-sm font-semibold">
          {edge}
        </div>
        {children}
        <div className="holes" />
      </div>
    </div>
  );
}
