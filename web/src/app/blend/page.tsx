"use client";

import { useState } from "react";

import { FilmStrip, Picture } from "@/components/film";
import { PageHeader } from "@/components/page-header";
import { PicturePicker } from "@/components/picture-picker";
import { DatasetSwitch } from "@/components/run-picker";
import { Failed, Loading } from "@/components/states";
import { useAnswer } from "@/components/use-answer";
import { useApi } from "@/components/use-api";
import { title } from "@/lib/format";
import type { Dataset, Examples, Picture as Chosen, Strip, Summary } from "@/lib/types";
import { cn } from "@/lib/utils";

const SURE = 0.9;

export default function Blend() {
  const [dataset, setDataset] = useState<Dataset>("mnist");
  const [first, setFirst] = useState<Chosen>({ example: 36 });
  const [second, setSecond] = useState<Chosen>({ example: 96 });
  const runs = useApi<Summary[]>("/runs");
  const examples = useApi<Examples>(`/examples/${dataset}`);
  const models = (runs.data ?? [])
    .filter((r) => r.config.dataset === dataset && r.config.model_type !== "dae")
    .sort(
      (a, b) =>
        Number(b.pretrained) - Number(a.pretrained) ||
        b.config.latent_dim - a.config.latent_dim ||
        a.config.model_type.localeCompare(b.config.model_type),
    )
    .slice(0, 8);
  const empty = [first, second].some((p) => p.example === undefined && !p.image);
  const answer = useAnswer<Strip[]>(
    "/blend",
    models.length && !empty
      ? { dataset, run_ids: models.map((m) => m.id), first, second, steps: 11 }
      : null,
  );
  const error = runs.error ?? examples.error;
  if (error) return <Failed message={error} onRetry={() => window.location.reload()} />;
  if (!runs.data || !examples.data) return <Loading what="models" />;
  const names = examples.data.class_names;
  return (
    <>
      <PageHeader
        title="From one picture to another"
        tab="Blend"
        action={<DatasetSwitch value={dataset} onChange={setDataset} />}
      >
        Each strip walks in a straight line between two codes. A classifier reads every frame. A
        name means that it is at least 90% certain.
      </PageHeader>
      <div className="grid gap-x-12 gap-y-4 sm:grid-cols-2">
        <PicturePicker title="Start" examples={examples.data} value={first} onChange={setFirst} />
        <PicturePicker title="End" examples={examples.data} value={second} onChange={setSecond} />
      </div>
      {answer.error && !empty && (
        <p className="text-destructive mt-6 font-medium" role="alert">
          {answer.error}
        </p>
      )}
      {empty ? (
        <p className="text-muted-foreground py-20 text-center">Draw something in the box.</p>
      ) : (
        <div className="mt-8 grid gap-5">
          {answer.data?.map((strip) => {
            const model = models.find((m) => m.id === strip.run_id);
            if (strip.run_id && !model) return null;
            const read = strip.frames.filter((f) => f.certainty >= SURE).length;
            return (
              <FilmStrip
                key={strip.run_id ?? "pixels"}
                edge={
                  <>
                    <span>
                      {model
                        ? title(model.config, model.pretrained)
                        : "Pixels cross-faded, no model"}
                    </span>
                    <span className="text-print/75 font-medium">
                      {read} of {strip.frames.length} frames recognised
                    </span>
                  </>
                }
              >
                <div className="grid grid-cols-[repeat(11,minmax(4.25rem,1fr))] gap-1.5 px-2">
                  {strip.frames.map((frame, i) => (
                    <div key={i}>
                      <Picture pixels={frame.pixels} label={`Frame ${i + 1}`} />
                      <p
                        className={cn(
                          "font-edge h-5 truncate text-center text-sm font-medium",
                          frame.certainty >= SURE ? "text-print" : "text-white/55",
                        )}
                      >
                        {frame.certainty >= SURE ? names[frame.label] : "?"}
                      </p>
                    </div>
                  ))}
                </div>
              </FilmStrip>
            );
          }) ??
            (!answer.error && <Loading what="strips" />)}
        </div>
      )}
    </>
  );
}
