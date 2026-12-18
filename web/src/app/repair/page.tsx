"use client";

import { useState } from "react";

import { Picture } from "@/components/film";
import { PageHeader } from "@/components/page-header";
import { PicturePicker } from "@/components/picture-picker";
import { DatasetSwitch } from "@/components/run-picker";
import { Failed, Loading } from "@/components/states";
import { Button } from "@/components/ui/button";
import { useAnswer } from "@/components/use-answer";
import { useApi } from "@/components/use-api";
import { title } from "@/lib/format";
import type {
  Damage,
  Dataset,
  Examples,
  Picture as Chosen,
  RepairAnswer,
  Summary,
} from "@/lib/types";
import { cn } from "@/lib/utils";

const DAMAGE: [Damage | "", string][] = [
  ["gaussian", "Grain"],
  ["salt_pepper", "Black and white dots"],
  ["masking", "Lost pixels"],
  ["", "None"],
];

function Print({
  name,
  pixels,
  psnr,
  best,
}: {
  name: string;
  pixels: string;
  psnr?: number;
  best?: boolean;
}) {
  return (
    <figure className={cn("bg-card border p-2", best && "border-mask outline-mask outline")}>
      <Picture pixels={pixels} label={name} />
      <figcaption className="mt-2">
        <span className="block font-medium">{name}</span>
        {psnr !== undefined && (
          <span className={cn("figures text-muted-foreground", best && "text-mask font-semibold")}>
            {psnr >= 100 ? "Identical" : `${psnr.toFixed(1)} dB`}
            {best && ", closest"}
          </span>
        )}
      </figcaption>
    </figure>
  );
}

function Slider({
  label,
  value,
  shown,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  shown: string;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="block">
      <span className="flex justify-between">
        <span className="font-medium">{label}</span>
        <span className="figures text-muted-foreground">{shown}</span>
      </span>
      <input
        type="range"
        className="accent-mask h-8 w-full cursor-pointer"
        min={0}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}

export default function Repair() {
  const [dataset, setDataset] = useState<Dataset>("mnist");
  const [picture, setPicture] = useState<Chosen>({ example: 48 });
  const [damage, setDamage] = useState<Damage | "">("gaussian");
  const [level, setLevel] = useState(0.4);
  const [hole, setHole] = useState(0);
  const [seed, setSeed] = useState(0);
  const runs = useApi<Summary[]>("/runs");
  const examples = useApi<Examples>(`/examples/${dataset}`);

  const order = ["dae", "ae", "vae"];
  const models = (runs.data ?? [])
    .filter((r) => r.config.dataset === dataset)
    .sort(
      (a, b) =>
        Number(b.pretrained) - Number(a.pretrained) ||
        b.config.latent_dim - a.config.latent_dim ||
        order.indexOf(a.config.model_type) - order.indexOf(b.config.model_type),
    )
    .slice(0, 8);
  const empty = picture.example === undefined && !picture.image;
  const answer = useAnswer<RepairAnswer>(
    "/repair",
    models.length && !empty
      ? {
          dataset,
          run_ids: models.map((m) => m.id),
          picture,
          damage: damage || null,
          level,
          hole,
          seed,
        }
      : null,
  );
  const error = runs.error ?? examples.error;
  if (error) return <Failed message={error} onRetry={() => window.location.reload()} />;
  if (!runs.data || !examples.data) return <Loading what="models" />;

  const result = answer.data;
  const best = result && Math.max(...result.repaired.map((r) => r.quality.psnr));
  const improved = result && best! > result.damaged_quality.psnr;
  return (
    <>
      <PageHeader
        title="Damage a picture, get it back"
        tab="Repair"
        action={<DatasetSwitch value={dataset} onChange={setDataset} />}
      >
        Only the denoising model has practised this. The one that comes with the project knows grain
        of strength 0.2 and nothing else.
      </PageHeader>
      <div className="grid gap-8 lg:grid-cols-[19rem_minmax(0,1fr)]">
        <div className="grid content-start gap-6 sm:grid-cols-2 lg:grid-cols-1">
          <PicturePicker
            title="Picture"
            examples={examples.data}
            value={picture}
            onChange={setPicture}
          />
          <div className="grid content-start gap-4">
            <label>
              <span className="mb-1 block font-medium">Damage</span>
              <select
                className="field"
                value={damage}
                onChange={(e) => setDamage(e.target.value as Damage | "")}
              >
                {DAMAGE.map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            {damage && (
              <Slider
                label="Strength"
                value={level}
                shown={
                  damage === "gaussian" ? level.toFixed(2) : `${Math.round(level * 100)}% of pixels`
                }
                max={0.9}
                step={0.05}
                onChange={setLevel}
              />
            )}
            <Slider
              label="Hole"
              value={hole}
              shown={hole ? `${hole} × ${hole} pixels` : "None"}
              max={16}
              step={1}
              onChange={setHole}
            />
            <Button variant="outline" className="h-10" onClick={() => setSeed(seed + 1)}>
              Damage it differently
            </Button>
          </div>
        </div>
        <div className="min-w-0">
          {answer.error && !empty && (
            <p className="text-destructive mb-4 font-medium" role="alert">
              {answer.error}
            </p>
          )}
          {empty ? (
            <p className="text-muted-foreground py-24 text-center">Draw something in the box.</p>
          ) : result ? (
            <>
              <div className="grid max-w-xl grid-cols-2 gap-4">
                <Print name="Original" pixels={result.clean} />
                <Print
                  name="What the models see"
                  pixels={result.damaged}
                  psnr={result.damaged_quality.psnr}
                />
              </div>
              <h2 className="mt-8 text-lg font-semibold">
                {improved
                  ? "What they make of it"
                  : "What they make of it: none is closer to the original than the picture they were given"}
              </h2>
              <p className="text-muted-foreground mt-0.5 mb-3">
                More decibels (dB) mean closer to the original. Ten more is a tenth of the squared
                error.
              </p>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 xl:grid-cols-5">
                {result.repaired.map((r) => {
                  const model = models.find((m) => m.id === r.run_id);
                  return (
                    model && (
                      <Print
                        key={r.run_id}
                        name={title(model.config, model.pretrained)}
                        pixels={r.pixels}
                        psnr={r.quality.psnr}
                        best={improved && r.quality.psnr === best}
                      />
                    )
                  );
                })}
              </div>
            </>
          ) : (
            !answer.error && <Loading what="pictures" />
          )}
        </div>
      </div>
    </>
  );
}
