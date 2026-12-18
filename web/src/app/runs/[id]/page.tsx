"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useRef } from "react";
import { toast } from "sonner";

import { LossChart } from "@/components/loss-chart";
import { PageHeader } from "@/components/page-header";
import { Failed, Loading } from "@/components/states";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import { api } from "@/lib/api";
import { count, DATASET, duration, percent, title } from "@/lib/format";
import type { Run, Summary } from "@/lib/types";

/** Where in the image the copy is good. Bright is the same, dark is different. */
function Similarity({ values }: { values: number[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(28, 28);
    const low = Math.min(...values);
    values.forEach((v, i) => {
      const t = (v - low) / (1 - low || 1);
      // From black film to the orange mask to white light
      image.data.set(
        [
          Math.min(1, t * 1.7) * 255,
          Math.max(0, t * 1.25 - 0.2) * 255,
          Math.max(0, t * 2.4 - 1.4) * 255,
          255,
        ],
        4 * i,
      );
    });
    context.putImageData(image, 0, 0);
  }, [values]);
  return (
    <canvas
      ref={canvas}
      width={28}
      height={28}
      role="img"
      aria-label={`Similarity for each pixel, from ${Math.min(...values).toFixed(2)} to ${Math.max(...values).toFixed(2)}`}
      className="aspect-square w-full [image-rendering:pixelated]"
    />
  );
}

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const run = useApi<Run>(`/runs/${encodeURIComponent(id)}`);
  const runs = useApi<Summary[]>("/runs");
  if (run.error)
    return run.error.startsWith("There is no run") ? (
      <div className="py-24 text-center">
        <p>This training does not exist any more.</p>
        <Link
          href="/compare"
          className="text-mask mt-2 inline-block font-medium underline underline-offset-4"
        >
          See all trainings
        </Link>
      </div>
    ) : (
      <Failed message={run.error} onRetry={run.reload} />
    );
  if (!run.data || !runs.data) return <Loading what="the training" />;
  const r = run.data;
  const { config, latent } = r;
  const own = !runs.data.find((s) => s.id === id)?.pretrained;
  const kl = latent.kl_per_dimension;
  const facts: [string, string][] = [
    ["Hidden layers", config.hidden_units.join(", ")],
    ["Parameters", count(r.parameters)],
    ["Learning rate", String(config.learning_rate)],
    ["Images per step", String(config.batch_size)],
    ...(config.model_type === "vae" ? ([["Beta", String(config.beta)]] as [string, string][]) : []),
    ...(config.model_type === "dae"
      ? ([
          ["Damage in training", `${config.noise.replace("_", " and ")} ${config.noise_level}`],
        ] as [string, string][])
      : []),
    [
      "Best epoch",
      `${r.best_epoch} of ${r.epochs.length}${r.cancelled ? ", stopped by hand" : r.early_stopped ? ", stopped early" : ""}`,
    ],
    ["Time", `${duration(r.seconds)}, ${count(Math.round(r.images_per_second))} images per second`],
    ["Seed", String(config.seed)],
  ];
  const remove = async () => {
    try {
      await api(`/runs/${id}`, undefined, "DELETE");
      toast.success("Deleted");
      router.push("/compare");
    } catch (error) {
      toast.error((error as Error).message);
    }
  };
  return (
    <>
      <PageHeader
        tab={title(config, !own)}
        title={
          <>
            {title(config, !own)}{" "}
            <span className="text-muted-foreground font-normal">
              on {DATASET[config.dataset].toLowerCase()}
            </span>
          </>
        }
        action={
          <div className="flex gap-2">
            <Button
              className="h-10 px-4"
              nativeButton={false}
              render={<Link href={`/?run=${id}`} />}
            >
              Open on the map
            </Button>
            {own && (
              <AlertDialog>
                <AlertDialogTrigger render={<Button variant="outline" className="h-10 px-4" />}>
                  Delete
                </AlertDialogTrigger>
                <AlertDialogContent>
                  <AlertDialogHeader>
                    <AlertDialogTitle>Delete this training?</AlertDialogTitle>
                    <AlertDialogDescription>
                      The model and its measurements are removed for good.
                    </AlertDialogDescription>
                  </AlertDialogHeader>
                  <AlertDialogFooter>
                    <AlertDialogCancel>Keep it</AlertDialogCancel>
                    <AlertDialogAction variant="destructive" onClick={() => void remove()}>
                      Delete
                    </AlertDialogAction>
                  </AlertDialogFooter>
                </AlertDialogContent>
              </AlertDialog>
            )}
          </div>
        }
      />
      {r.warning && (
        <p
          className="border-destructive text-destructive bg-card mt-4 border px-4 py-3 font-medium"
          role="alert"
        >
          {r.warning}
        </p>
      )}
      <dl className="figures grid grid-cols-3 items-start gap-x-6 gap-y-5 sm:flex sm:flex-wrap sm:items-end sm:gap-x-12">
        <div className="col-span-3">
          <dd className="text-5xl font-semibold tracking-tight">{r.quality.psnr.toFixed(1)} dB</dd>
          <dt className="text-muted-foreground mt-1">PSNR of the copies of 10,000 test images</dt>
        </div>
        <div>
          <dd className="text-xl font-semibold">{r.quality.ssim.toFixed(3)}</dd>
          <dt className="text-muted-foreground mt-1">SSIM</dt>
        </div>
        <div>
          <dd className="text-xl font-semibold">{percent(latent.knn_accuracy)}</dd>
          <dt className="text-muted-foreground mt-1">right by the 5 nearest codes</dt>
        </div>
        <div>
          <dd className="text-xl font-semibold">{percent(r.generation.recognised, 0)}</dd>
          <dt className="text-muted-foreground mt-1">of new images recognised</dt>
        </div>
      </dl>
      <section className="mt-10">
        <h2 className="mb-4 text-lg font-semibold">How it learned</h2>
        <LossChart config={config} epochs={r.epochs} />
      </section>
      <div className="mt-12 grid grid-cols-1 gap-10 sm:grid-cols-[15rem_minmax(0,1fr)]">
        <section>
          <h2 className="mb-1 text-lg font-semibold">Where copies are true</h2>
          <p className="text-muted-foreground mb-3">
            SSIM for each pixel. Light is the same as the original. The darkest place has{" "}
            {Math.min(...r.ssim_map).toFixed(2)}.
          </p>
          <Similarity values={r.ssim_map} />
        </section>
        <section className="min-w-0">
          {kl && (
            <div className="mb-10">
              <h2 className="mb-1 text-lg font-semibold">
                {latent.active_dimensions} of {kl.length} numbers are in use
              </h2>
              <p className="text-muted-foreground mb-3">
                KL of each number of the code, in nats. One at zero always says the same, and the
                decoder has learned to ignore it.
              </p>
              <div
                className="flex h-28 items-end gap-[3px] border-b"
                role="img"
                aria-label={`From ${kl[0].toFixed(2)} down to ${kl.at(-1)!.toFixed(2)}`}
              >
                {kl.map((v, i) => (
                  <span
                    key={i}
                    title={`${v.toFixed(2)} nats`}
                    className={
                      v > 0.01
                        ? "bg-mask min-w-0 max-w-12 flex-1"
                        : "bg-grey min-w-0 max-w-12 flex-1"
                    }
                    style={{ height: `${Math.max((100 * v) / kl[0], 1.5)}%` }}
                  />
                ))}
              </div>
            </div>
          )}
          <h2 className="mb-2 text-lg font-semibold">Settings</h2>
          <dl className="figures grid gap-x-10 sm:grid-cols-2">
            {facts.map(([name, value]) => (
              <div key={name} className="flex justify-between gap-4 border-b py-2">
                <dt className="text-muted-foreground">{name}</dt>
                <dd className="text-right">{value}</dd>
              </div>
            ))}
          </dl>
        </section>
      </div>
    </>
  );
}
