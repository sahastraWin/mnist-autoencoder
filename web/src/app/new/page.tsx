"use client";

import { useState } from "react";

import { FilmStrip, Picture } from "@/components/film";
import { PageHeader } from "@/components/page-header";
import { RunPicker } from "@/components/run-picker";
import { Failed, Loading } from "@/components/states";
import { Button } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import { percent } from "@/lib/format";
import type { Benchmark, Examples, Frame, Summary } from "@/lib/types";
import { cn } from "@/lib/utils";

const N = 40;

function Roll({
  runs,
  start,
  seed,
  benchmark,
}: {
  runs: Summary[];
  start: Summary;
  seed: number;
  benchmark?: Benchmark;
}) {
  const [id, setId] = useState(start.id);
  const run = runs.find((r) => r.id === id) ?? start;
  const frames = useApi<Frame[]>(`/runs/${run.id}/generate?n=${N}&seed=${seed}`);
  const examples = useApi<Examples>(`/examples/${run.config.dataset}`);
  const real = benchmark?.real_images[run.config.dataset];
  return (
    <section className="min-w-0">
      <RunPicker runs={runs} value={run.id} onChange={setId} />
      <p className="mt-4">
        <span className="figures text-4xl font-semibold tracking-tight">
          {percent(run.generation.recognised, 0)}
        </span>{" "}
        <span className="text-muted-foreground">
          of 5,000 new images are recognised
          {real && `, ${percent(real.recognised, 0)} of real ones`}
        </span>
      </p>
      <p className="text-muted-foreground mt-1">
        Distance to real images: {run.generation.distance.toFixed(1)}
        {real && `. Real images among themselves: ${real.distance.toFixed(1)}`}
      </p>
      <div className="mt-4">
        {frames.error ? (
          <p className="text-destructive py-20 text-center font-medium" role="alert">
            {frames.error}
          </p>
        ) : (
          <FilmStrip
            edge={
              <span>
                {run.config.model_type === "vae"
                  ? "Codes drawn from N(0, 1), as agreed before training"
                  : "Codes drawn from a normal distribution fitted afterwards"}
              </span>
            }
          >
            <div className="grid w-full min-w-72 grid-cols-5 gap-1.5 px-2 sm:grid-cols-8">
              {Array.from({ length: N }, (_, i) => {
                const frame = frames.data?.[i];
                const sure = frame && frame.certainty >= 0.9;
                return (
                  <div key={i}>
                    {frame ? (
                      <Picture pixels={frame.pixels} label={`New image ${i + 1}`} />
                    ) : (
                      <div className="aspect-square bg-white/5" />
                    )}
                    <p
                      className={cn(
                        "font-edge h-5 truncate text-center text-sm font-medium",
                        sure ? "text-print" : "text-white/55",
                      )}
                    >
                      {frame && (sure ? examples.data?.class_names[frame.label] : "?")}
                    </p>
                  </div>
                );
              })}
            </div>
          </FilmStrip>
        )}
      </div>
    </section>
  );
}

export default function New() {
  const [seed, setSeed] = useState(0);
  const runs = useApi<Summary[]>("/runs");
  const benchmark = useApi<Benchmark>("/benchmark");
  if (runs.error) return <Failed message={runs.error} onRetry={runs.reload} />;
  if (!runs.data) return <Loading what="models" />;
  if (!runs.data.length)
    return (
      <p className="text-muted-foreground py-24 text-center">
        There is no model yet. Train one first.
      </p>
    );
  const find = (type: string) =>
    runs.data!.find(
      (r) =>
        r.pretrained &&
        r.config.model_type === type &&
        r.config.latent_dim === 32 &&
        r.config.dataset === "mnist",
    ) ?? runs.data![0];
  return (
    <>
      <PageHeader
        title="Pictures of nothing that exists"
        tab="Invent"
        action={
          <Button className="h-11 px-5" onClick={() => setSeed(seed + 1)}>
            Draw new codes
          </Button>
        }
      >
        Random codes go straight into the decoder. A classifier that was trained on real images
        reads the results. A name means that it is at least 90% certain.
      </PageHeader>
      <div className="grid gap-x-8 gap-y-12 lg:grid-cols-2">
        <Roll runs={runs.data} start={find("vae")} seed={seed} benchmark={benchmark.data} />
        <Roll runs={runs.data} start={find("ae")} seed={seed} benchmark={benchmark.data} />
      </div>
    </>
  );
}
