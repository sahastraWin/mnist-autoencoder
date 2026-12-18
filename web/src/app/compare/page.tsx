"use client";

import Link from "next/link";
import { useState } from "react";

import { LineChart } from "@/components/charts";
import { PageHeader } from "@/components/page-header";
import { DatasetSwitch } from "@/components/run-picker";
import { Failed, Loading } from "@/components/states";
import { useApi } from "@/components/use-api";
import { CONFIG_NAME, DATASET, moment, percent, title } from "@/lib/format";
import type { Benchmark, BenchmarkRow, Dataset, Spread, Summary } from "@/lib/types";
import { cn } from "@/lib/utils";

const LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5];

type Column = {
  key: "psnr" | "ssim" | "knn_accuracy" | "recognised" | "distance";
  name: string;
  about: string;
  show: (value: number) => string;
  lowest?: boolean;
};
const COLUMNS: Column[] = [
  { key: "psnr", name: "Copy", about: "PSNR, dB", show: (v) => v.toFixed(1) },
  { key: "ssim", name: "Structure", about: "SSIM", show: (v) => v.toFixed(3) },
  {
    key: "knn_accuracy",
    name: "Order of codes",
    about: "class of the 5 nearest",
    show: (v) => percent(v),
  },
  { key: "recognised", name: "New images", about: "recognised", show: (v) => percent(v, 0) },
  {
    key: "distance",
    name: "New images",
    about: "distance to real",
    show: (v) => v.toFixed(1),
    lowest: true,
  },
];

function Results({ benchmark, dataset }: { benchmark: Benchmark; dataset: Dataset }) {
  const rows = benchmark.configs.filter((r) => r.dataset === dataset);
  const find = (name: string) => rows.find((r) => r.config === name);
  const after = (row: BenchmarkRow | undefined): [number, number][] =>
    row
      ? LEVELS.map((l) => [
          l,
          (row as Record<string, unknown>)[`psnr_after_noise_${l}`] as Spread,
        ]).map(([l, s]) => [l as number, (s as Spread).mean])
      : [];
  const plain = find("vanilla_ae");
  const before: [number, number][] = plain
    ? LEVELS.map((l) => [
        l,
        ((plain as Record<string, unknown>)[`psnr_before_noise_${l}`] as Spread).mean,
      ])
    : [];
  // Models that are closer together than the seeds are apart share the first place.
  const isBest = (row: BenchmarkRow, c: Column) => {
    const sign = c.lowest ? -1 : 1;
    const top = rows.reduce((x, y) => (sign * (y[c.key].mean - x[c.key].mean) > 0 ? y : x));
    const apart = Math.abs(top[c.key].mean - row[c.key].mean);
    return apart <= Math.max(top[c.key].std, row[c.key].std) || row === top;
  };
  const sweep = [...benchmark.beta_sweep].sort((a, b) => a.beta - b.beta);
  const vae = benchmark.configs.find((r) => r.dataset === "mnist" && r.config === "vae_32d");
  const curve = [
    ...sweep.map((s) => ({ beta: s.beta, kl: s.kl, psnr: s.psnr })),
    ...(vae ? [{ beta: 1, kl: vae.kl.mean, psnr: vae.psnr.mean }] : []),
  ].sort((a, b) => b.kl - a.kl);
  return (
    <>
      <div className="bg-card overflow-x-auto border">
        <table className="w-full min-w-2xl text-right">
          <thead>
            <tr className="border-b align-bottom">
              <th scope="col" className="bg-card sticky left-0 px-4 py-3 text-left font-semibold">
                Model
              </th>
              {COLUMNS.map((c) => (
                <th key={c.key} scope="col" className="px-4 py-3 font-semibold">
                  {c.name}
                  <span className="text-muted-foreground block font-normal">{c.about}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.config} className="border-b last:border-0">
                <th
                  scope="row"
                  className="bg-card sticky left-0 max-w-36 px-4 py-3 text-left font-medium sm:max-w-none"
                >
                  {CONFIG_NAME[r.config] ?? r.config}
                </th>
                {COLUMNS.map((c) => (
                  <td
                    key={c.key}
                    className={cn("px-4 py-3", isBest(r, c) && "text-mask font-semibold")}
                  >
                    {c.show(r[c.key].mean)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-muted-foreground mt-2">
        The best of each column is orange.{" "}
        {rows[0]?.seeds > 1
          ? `Means of ${rows[0].seeds} trainings with different seeds, on 10,000 test images.`
          : "One training each, on 10,000 test images."}{" "}
        Real images get {percent(benchmark.real_images[dataset].recognised, 0)} and{" "}
        {benchmark.real_images[dataset].distance.toFixed(1)} in the last two columns.
      </p>
      <div className="mt-10 grid gap-x-10 gap-y-10 lg:grid-cols-2">
        <section className="min-w-0">
          <h2 className="text-lg font-semibold">Practice in repairing pays off with more grain</h2>
          <p className="text-muted-foreground mt-1 mb-4">
            The same network with the same code length, trained on clean and on damaged images.
          </p>
          <LineChart
            x="Grain (standard deviation)"
            y="PSNR against the clean image, dB"
            lines={[
              {
                name: "Denoising",
                points: after(find("denoising_ae")),
                color: "var(--mask)",
                dots: true,
              },
              { name: "Plain", points: after(plain), color: "var(--ink)", dots: true },
              { name: "Nothing done", points: before, color: "var(--grey)", dashed: true },
            ]}
          />
        </section>
        <section className="min-w-0">
          <h2 className="text-lg font-semibold">What beta buys and what it costs</h2>
          <p className="text-muted-foreground mt-1 mb-4">
            The variational model with 32 numbers on digits. Each point is one value of beta: the
            higher it is, the less the code may say, and the less sharp the copy is.
          </p>
          <LineChart
            x="Information in the code (KL, nats)"
            y="PSNR of the copy, dB"
            labels={curve.map((c) => `β ${c.beta}`)}
            range={[0, Math.max(...curve.map((c) => c.kl)) * 1.1]}
            lines={[
              {
                name: "beta",
                points: curve.map((c) => [c.kl, c.psnr]),
                color: "var(--mask)",
                dots: true,
              },
            ]}
          />
        </section>
      </div>
    </>
  );
}

export default function Compare() {
  const [dataset, setDataset] = useState<Dataset>("mnist");
  const benchmark = useApi<Benchmark>("/benchmark");
  const runs = useApi<Summary[]>("/runs");
  if (runs.error) return <Failed message={runs.error} onRetry={runs.reload} />;
  if (!runs.data || (!benchmark.data && !benchmark.error)) return <Loading what="measurements" />;
  return (
    <>
      <PageHeader
        title="No model is best at everything"
        tab="Compare"
        action={<DatasetSwitch value={dataset} onChange={setDataset} />}
      >
        Two numbers against 32 shows what a short code costs. Plain against variational with the
        same length shows what order among the codes costs.
      </PageHeader>
      {benchmark.data ? (
        <Results benchmark={benchmark.data} dataset={dataset} />
      ) : (
        <p className="text-muted-foreground py-10">{benchmark.error}</p>
      )}
      <section className="mt-12">
        <h2 className="text-lg font-semibold">Single trainings</h2>
        <ul className="mt-3 grid gap-x-10 sm:grid-cols-2">
          {runs.data
            .filter((r) => r.config.dataset === dataset)
            .map((r) => (
              <li key={r.id} className="border-b">
                <Link
                  href={`/runs/${r.id}`}
                  className="hover:text-mask focus-visible:ring-ring/50 flex min-h-12 items-center justify-between gap-4 py-2 outline-none focus-visible:ring-3"
                >
                  <span>
                    <span className="font-medium">{title(r.config, r.pretrained)}</span>
                    <span className="text-muted-foreground">
                      {r.pretrained ? ", comes with the project" : `, ${moment(r.created_at)}`}
                    </span>
                  </span>
                  <span className="figures shrink-0">{r.quality.psnr.toFixed(1)} dB</span>
                </Link>
              </li>
            ))}
          {!runs.data.some((r) => r.config.dataset === dataset) && (
            <li className="text-muted-foreground py-3">
              None on {DATASET[dataset].toLowerCase()} yet.
            </li>
          )}
        </ul>
      </section>
    </>
  );
}
