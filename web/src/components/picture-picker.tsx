"use client";

import { Pencil, RefreshCw, Upload } from "lucide-react";
import { useId, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import type { Examples, Picture as Chosen } from "@/lib/types";
import { cn } from "@/lib/utils";

import { Picture } from "./film";
import { Pad } from "./pad";

const EACH = 12;

/** One of the test images, a drawing, or a file. */
export function PicturePicker({
  title,
  examples,
  value,
  onChange,
}: {
  title: string;
  examples: Examples;
  value: Chosen;
  onChange: (picture: Chosen) => void;
}) {
  const [round, setRound] = useState(Math.floor((value.example ?? 0) % EACH));
  const [drawing, setDrawing] = useState(false);
  const input = useId();
  const upload = (file: File | undefined) => {
    if (!file) return;
    if (file.size > 5_000_000) {
      toast.error("The file is larger than 5 MB.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => onChange({ image: String(reader.result) });
    reader.readAsDataURL(file);
  };
  return (
    <section aria-label={title}>
      <div className="flex h-10 items-center justify-between">
        <h2 className="font-semibold">{title}</h2>
        <div className="-mr-2 flex">
          {!drawing && (
            <Button
              variant="ghost"
              className="h-10 px-2.5"
              onClick={() => {
                const next = (round + 1) % EACH;
                setRound(next);
                if (value.example !== undefined)
                  onChange({ example: Math.floor(value.example / EACH) * EACH + next });
              }}
            >
              <RefreshCw /> Others
            </Button>
          )}
          <Button
            variant="ghost"
            className="h-10 px-2.5"
            aria-pressed={drawing}
            onClick={() => {
              setDrawing(!drawing);
              if (drawing) onChange({ example: round });
            }}
          >
            {drawing ? (
              "Use an example"
            ) : (
              <>
                <Pencil /> Draw
              </>
            )}
          </Button>
        </div>
      </div>
      {drawing ? (
        <div className="mx-auto max-w-72">
          <Pad picture={value.image ?? null} onChange={(image) => onChange({ image })} />
          <div className="mt-2 flex gap-2">
            <label
              htmlFor={input}
              className="has-focus-visible:ring-ring/50 hover:bg-muted bg-card flex h-10 flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg border font-medium has-focus-visible:ring-3"
            >
              <Upload className="size-4" /> Choose a file
              <input
                id={input}
                type="file"
                accept="image/*"
                className="sr-only"
                onChange={(e) => {
                  upload(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
            </label>
            <Button
              variant="outline"
              className="h-10 px-4"
              disabled={!value.image}
              onClick={() => onChange({})}
            >
              Clear
            </Button>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-5 gap-1">
          {Array.from({ length: examples.pixels.length / EACH }, (_, c) => {
            const example = c * EACH + round;
            return (
              <button
                key={c}
                type="button"
                aria-pressed={value.example === example}
                aria-label={examples.class_names[c]}
                title={examples.class_names[c]}
                onClick={() => onChange({ example })}
                className={cn(
                  "focus-visible:ring-ring/60 cursor-pointer border-[3px] border-transparent outline-none focus-visible:ring-3",
                  value.example === example && "border-mask",
                )}
              >
                <Picture pixels={examples.pixels[example]} label="" />
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
