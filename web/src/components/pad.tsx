"use client";

import { useEffect, useRef } from "react";

const SIZE = 560;

/** A white sheet to draw on. `onChange` gets the picture after every stroke. */
export function Pad({
  picture,
  onChange,
}: {
  picture: string | null;
  onChange: (image: string) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const last = useRef<[number, number] | null>(null);
  const own = useRef<string | null>(null);

  useEffect(() => {
    // Nothing to do if the picture is what was just drawn here.
    if (picture !== null && picture === own.current) return;
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    context.fillStyle = "white";
    context.fillRect(0, 0, SIZE, SIZE);
    if (!picture) return;
    let alive = true;
    const image = new Image();
    image.onload = () => {
      if (!alive) return;
      const scale = Math.min(SIZE / image.width, SIZE / image.height);
      const [w, h] = [image.width * scale, image.height * scale];
      context.drawImage(image, (SIZE - w) / 2, (SIZE - h) / 2, w, h);
    };
    image.src = picture;
    return () => {
      alive = false;
    };
  }, [picture]);

  const spot = (event: React.PointerEvent<HTMLCanvasElement>): [number, number] => {
    const box = event.currentTarget.getBoundingClientRect();
    return [
      ((event.clientX - box.left) / box.width) * SIZE,
      ((event.clientY - box.top) / box.height) * SIZE,
    ];
  };
  const line = (to: [number, number]) => {
    const context = canvas.current?.getContext("2d");
    if (!context || !last.current) return;
    context.strokeStyle = "black";
    context.lineWidth = 44;
    context.lineCap = "round";
    context.beginPath();
    context.moveTo(...last.current);
    context.lineTo(...to);
    context.stroke();
    last.current = to;
  };
  const finish = () => {
    if (!last.current || !canvas.current) return;
    last.current = null;
    own.current = canvas.current.toDataURL("image/png");
    onChange(own.current);
  };
  return (
    <canvas
      ref={canvas}
      width={SIZE}
      height={SIZE}
      aria-label="Draw here with the mouse or a finger"
      className="border-input aspect-square w-full cursor-crosshair touch-none rounded-md border bg-white"
      onPointerDown={(event) => {
        if (event.button !== 0) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        last.current = spot(event);
        line(last.current);
      }}
      onPointerMove={(event) => last.current && line(spot(event))}
      onPointerUp={finish}
      onPointerCancel={finish}
    />
  );
}
