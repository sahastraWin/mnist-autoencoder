"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { toast } from "sonner";

import { LossChart } from "@/components/loss-chart";
import { PageHeader } from "@/components/page-header";
import { Failed, Loading } from "@/components/states";
import { Button } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import { api } from "@/lib/api";
import { count, DATASET, duration, parameters, parseLayers, title } from "@/lib/format";
import type { Config, Job } from "@/lib/types";

const ABOUT: Record<Config["model_type"], string> = {
  ae: "Copies a picture through a short code",
  dae: "Sees a damaged picture, has to give back the clean one",
  vae: "Keeps its codes close to N(0, 1), so that new ones can be drawn",
};

const STAGE: Record<string, string> = {
  loading: "Loading the images. The first time, they are downloaded.",
  training: "Training",
  measuring: "Measuring the copies, the codes and new images",
};

const LIMITS = {
  latent_dim: [2, 256],
  beta: [0, 100],
  noise_level: [0.01, 0.99],
  learning_rate: [0.000001, 10],
  batch_size: [8, 2048],
  epochs: [1, 200],
  early_stopping_patience: [1, 200],
  seed: [0, 2147483647],
} as const;
type Name = keyof typeof LIMITS;
const FRACTIONS: Name[] = ["beta", "noise_level", "learning_rate"];

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="grid content-start gap-1">
      <span className="font-medium">{label}</span>
      {children}
    </label>
  );
}

function Settings({
  presets,
  onStart,
}: {
  presets: Config[];
  onStart: (config: Config) => Promise<void>;
}) {
  const [config, setConfig] = useState<Config>({ ...presets[0], name: "my model" });
  const [layers, setLayers] = useState(presets[0].hidden_units.join(", "));
  const [numbers, setNumbers] = useState<Partial<Record<Name, string>>>({});
  const [busy, setBusy] = useState(false);

  const hidden = parseLayers(layers);
  const set = (changes: Partial<Config>) => setConfig((c) => ({ ...c, ...changes }));
  const choose = (preset: Config) => {
    setConfig((c) => ({ ...preset, dataset: c.dataset, name: c.name }));
    setLayers(preset.hidden_units.join(", "));
    setNumbers({});
  };
  const used = (name: Name) =>
    name === "beta"
      ? config.model_type === "vae"
      : name !== "noise_level" || config.model_type === "dae";
  const wrong = (name: Name) => {
    const text = numbers[name];
    if (text === undefined || !used(name)) return false;
    const [low, high] = LIMITS[name];
    const value = Number(text);
    return (
      !text.trim() ||
      !(value >= low && value <= high) ||
      (!FRACTIONS.includes(name) && !Number.isInteger(value))
    );
  };
  const number = (name: Name, label: string) => (
    <Field label={label}>
      <input
        className="field figures"
        inputMode="decimal"
        value={numbers[name] ?? String(config[name])}
        aria-invalid={wrong(name)}
        onChange={(e) => {
          const text = e.target.value;
          setNumbers((n) => ({ ...n, [name]: text }));
          if (text.trim() && Number.isFinite(Number(text))) set({ [name]: Number(text) });
        }}
      />
      {wrong(name) && (
        <span className="text-destructive text-xs">
          {FRACTIONS.includes(name) ? "From" : "A whole number from"} {LIMITS[name][0]} to{" "}
          {LIMITS[name][1]}
        </span>
      )}
    </Field>
  );
  const invalid = !hidden || !config.name.trim() || (Object.keys(LIMITS) as Name[]).some(wrong);

  return (
    <form
      className="grid gap-6 lg:grid-cols-[19rem_minmax(0,1fr)]"
      onSubmit={async (event) => {
        event.preventDefault();
        if (invalid || !hidden) return;
        setBusy(true);
        // Values of fields that this kind of model does not have could be out of range.
        const unused = {
          ...(used("beta") ? {} : { beta: 1 }),
          ...(used("noise_level") ? {} : { noise_level: 0.2 }),
        };
        await onStart({ ...config, ...unused, name: config.name.trim(), hidden_units: hidden });
        setBusy(false);
      }}
    >
      <fieldset>
        <legend className="text-base font-semibold">Start from</legend>
        <div className="mt-2 grid gap-1.5">
          {presets.map((p) => (
            <label
              key={p.name}
              className="bg-card has-checked:border-mask has-focus-visible:ring-ring/50 has-checked:outline-mask cursor-pointer rounded-md border px-3 py-2 has-checked:outline has-focus-visible:ring-3"
            >
              <input
                type="radio"
                name="preset"
                className="sr-only"
                defaultChecked={p === presets[0]}
                onChange={() => choose(p)}
              />
              <span className="block font-medium">{title(p)}</span>
              <span className="text-muted-foreground">{ABOUT[p.model_type]}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <div className="bg-card rounded-md border p-4 sm:p-6">
        <h2 className="mb-3 text-base font-semibold">The model</h2>
        <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">
          <Field label="Name">
            <input
              className="field"
              value={config.name}
              maxLength={40}
              onChange={(e) => set({ name: e.target.value.replace(/[^\p{L}\p{N}_ .-]/gu, "") })}
            />
          </Field>
          <Field label="Images">
            <select
              className="field"
              value={config.dataset}
              onChange={(e) => set({ dataset: e.target.value as Config["dataset"] })}
            >
              <option value="mnist">Digits (MNIST)</option>
              <option value="fashion_mnist">Clothes (Fashion-MNIST)</option>
            </select>
          </Field>
          {number("latent_dim", "Numbers in the code")}
          {config.model_type === "vae" && number("beta", "Beta, weight of the KL term")}
          {config.model_type === "dae" && (
            <>
              <Field label="Damage">
                <select
                  className="field"
                  value={config.noise}
                  onChange={(e) => set({ noise: e.target.value as Config["noise"] })}
                >
                  <option value="gaussian">Grain</option>
                  <option value="salt_pepper">Black and white dots</option>
                  <option value="masking">Lost pixels</option>
                </select>
              </Field>
              {number("noise_level", "Strength of the damage")}
            </>
          )}
          <Field label="Hidden layers of the encoder">
            <input
              className="field figures"
              value={layers}
              onChange={(e) => setLayers(e.target.value)}
              aria-invalid={!hidden}
            />
            <span
              className={
                hidden ? "text-muted-foreground figures text-xs" : "text-destructive text-xs"
              }
            >
              {hidden
                ? `${count(parameters(hidden, config.latent_dim, config.model_type))} parameters`
                : "One to four sizes up to 1024, such as 256, 128"}
            </span>
          </Field>
        </div>
        <h2 className="mt-7 mb-3 border-t pt-5 text-base font-semibold">How it learns</h2>
        <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2 xl:grid-cols-3">
          <Field label="Error of the copy">
            <select
              className="field"
              value={config.loss}
              onChange={(e) => set({ loss: e.target.value as Config["loss"] })}
            >
              <option value="bce">Binary cross-entropy</option>
              <option value="mse">Squared error</option>
            </select>
          </Field>
          {number("epochs", "Epochs, at most")}
          {number("learning_rate", "Learning rate")}
          {number("batch_size", "Images per step")}
          {number("early_stopping_patience", "Stop after epochs without progress")}
          {number("seed", "Seed")}
        </div>
        <Button
          type="submit"
          className="mt-6 h-11 w-full px-6 sm:w-auto"
          disabled={invalid || busy}
        >
          Start training
        </Button>
      </div>
    </form>
  );
}

function Progress({ job, onStop }: { job: Job; onStop: () => void }) {
  const { config, epochs } = job;
  if (!config) return null;
  const done = epochs.length;
  const average = done ? epochs.reduce((s, e) => s + e.seconds, 0) / done : 0;
  return (
    <section className="bg-card rounded-md border p-4 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold">
            {title(config, false)} on {DATASET[config.dataset].toLowerCase()}
          </h2>
          <p className="text-muted-foreground figures mt-0.5" aria-live="polite">
            {job.stopping ? "Stopping after this step" : STAGE[job.stage]}
            {job.stage === "training" &&
              !job.stopping &&
              done > 0 &&
              `, epoch ${Math.min(done + 1, config.epochs)} of ${config.epochs}, at most ${duration(average * (config.epochs - done))} left`}
          </p>
        </div>
        {job.stage === "training" && (
          <Button variant="outline" className="h-10 px-4" onClick={onStop} disabled={job.stopping}>
            Stop
          </Button>
        )}
      </div>
      {done > 0 ? (
        <>
          <p className="figures mt-5 mb-6">
            <span className="text-5xl font-semibold tracking-tight">
              {epochs[done - 1].val.reconstruction.toFixed(1)}
            </span>{" "}
            <span className="text-muted-foreground">
              error on new images, {epochs[0].val.reconstruction.toFixed(1)} after the first epoch
            </span>
          </p>
          <LossChart config={config} epochs={epochs} />
        </>
      ) : (
        <p className="text-muted-foreground py-20 text-center">
          The first epoch takes a few seconds.
        </p>
      )}
    </section>
  );
}

export default function Train() {
  const router = useRouter();
  const presets = useApi<Config[]>("/presets");
  const [job, setJob] = useState<Job | null>(null);
  const [watching, setWatching] = useState(false);
  const running = job?.status === "running";

  useEffect(() => {
    if (!presets.data) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const look = async () => {
      const state = await api<Job>("/training").catch(() => null);
      if (!alive) return;
      if (state) {
        setJob(state);
        if (state.status === "running") setWatching(true);
      }
      if (!state || state.status === "running") timer = setTimeout(look, 500);
    };
    void look();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [presets.data, running]);

  useEffect(() => {
    if (watching && job?.status === "done" && job.run_id) router.push(`/runs/${job.run_id}`);
  }, [watching, job, router]);

  if (presets.error) return <Failed message={presets.error} onRetry={presets.reload} />;
  if (!presets.data || !job) return <Loading what="settings" />;
  const call = async (method: "POST" | "DELETE", config?: Config) => {
    try {
      setJob(await api<Job>("/training", config, method));
      if (config) setWatching(true);
    } catch (error) {
      toast.error((error as Error).message);
    }
  };
  return (
    <>
      <PageHeader title="Train a model" tab="Train">
        Choose a starting point, change what you like, and watch the error fall. You can stop at any
        time and keep the best epoch so far.
      </PageHeader>
      {job.status === "failed" && (
        <p className="text-destructive mb-4 font-medium" role="alert">
          {job.problem}
        </p>
      )}
      {running || (watching && job.status === "done") ? (
        <Progress job={job} onStop={() => void call("DELETE")} />
      ) : (
        <Settings presets={presets.data} onStart={(config) => call("POST", config)} />
      )}
    </>
  );
}
