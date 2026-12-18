"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useState } from "react";

import { Picture } from "@/components/film";
import { Sheet } from "@/components/map/sheet";
import { PageHeader } from "@/components/page-header";
import { RunPicker } from "@/components/run-picker";
import { Failed, Loading } from "@/components/states";
import { useApi } from "@/components/use-api";
import { apiFile } from "@/lib/api";
import { decode, type Layer, readLayers } from "@/lib/decoder";
import { percent } from "@/lib/format";
import { around, clearSpot, toCode, toMap } from "@/lib/map";
import type { Examples, Run, Summary } from "@/lib/types";

function Code({ values }: { values: number[] }) {
  const most = Math.max(...values.map(Math.abs), 3);
  if (values.length <= 4)
    return (
      <p className="figures mt-1 flex gap-6 text-2xl font-medium">
        {values.map((v, i) => (
          <span key={i} className="min-w-20">
            {v < 0 ? "\u2212" : "+"}
            {Math.abs(v).toFixed(2)}
          </span>
        ))}
      </p>
    );
  return (
    <div className="mt-2 flex h-16 items-stretch gap-px" aria-hidden>
      {values.map((v, i) => (
        <span key={i} className="relative min-w-0 flex-1">
          <span
            className="bg-mask absolute inset-x-0"
            style={{
              height: `${Math.max((50 * Math.abs(v)) / most, 1)}%`,
              [v >= 0 ? "bottom" : "top"]: "50%",
            }}
          />
        </span>
      ))}
    </div>
  );
}

function Map({ run, layers, names }: { run: Run; layers: Layer[]; names: string[] }) {
  const { plane, points, labels } = run.latent;
  const [spot, setSpot] = useState(() => clearSpot(plane, points, labels));
  const [shown, setShown] = useState<number | "all" | null>(null);
  const at = toMap(plane, spot);
  const code = toCode(plane, at);
  const key = code.join();
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `key` stands for the numbers in `code`
  const picture = useMemo(() => decode(layers, code), [layers, key]);
  const near = around(plane, points, labels, at);
  const choices: [number | "all" | null, string][] = [
    [null, "None"],
    ["all", "All"],
    ...names.map((n, i): [number, string] => [i, n]),
  ];
  return (
    <div className="grid gap-x-8 gap-y-5 lg:grid-cols-[minmax(0,calc(100dvh-12rem))_minmax(19rem,1fr)]">
      <div className="bg-film mx-auto w-full max-w-[calc(100dvh-12rem)] min-w-0 px-3 sm:min-w-[min(100%,30rem)]">
        <div className="holes -mx-3" />
        <Sheet
          run={run}
          layers={layers}
          spot={spot}
          onMove={setSpot}
          picture={picture}
          shown={shown}
          classNames={names}
        />
        <div className="holes -mx-3" />
      </div>
      <div className="grid content-start gap-5 sm:grid-cols-2 lg:grid-cols-1">
        <div className="bg-card grid grid-cols-[7rem_minmax(0,1fr)] gap-x-4 border p-3 sm:block lg:max-w-sm">
          <Picture pixels={picture} label="What the decoder makes of this code" />
          <p className="min-h-14 self-center sm:mt-3" aria-live="polite">
            {near ? (
              <>
                <span className="text-base font-semibold">{names[near.label]}</span>
                <span className="text-muted-foreground block">
                  {percent(near.share, 0)} of the test images with a code near here
                </span>
              </>
            ) : (
              <>
                <span className="text-base font-semibold">No man&apos;s land</span>
                <span className="text-muted-foreground block">
                  Hardly any test image has a code here. The decoder is guessing.
                </span>
              </>
            )}
          </p>
        </div>
        <div>
          <h2 className="font-semibold">The code: {code.length} numbers instead of 784 pixels</h2>
          <Code values={code} />
          {plane.explained < 1 && (
            <p className="text-muted-foreground mt-2">
              The sheet is a flat cut through {code.length} dimensions. It follows the two
              directions in which codes differ most, {percent(plane.explained, 0)} of all
              differences.
            </p>
          )}
          <fieldset className="mt-5">
            <legend className="font-semibold">Mark the codes of test images</legend>
            <div className="mt-2 flex max-w-sm flex-wrap gap-1">
              {choices.map(([value, label]) => (
                <label
                  key={label}
                  className="bg-card has-checked:bg-foreground has-checked:text-background has-focus-visible:ring-ring/60 flex h-9 min-w-9 cursor-pointer items-center justify-center rounded-md border px-2.5 font-medium has-focus-visible:ring-3"
                >
                  <input
                    type="radio"
                    name="shown"
                    className="sr-only"
                    checked={shown === value}
                    onChange={() => setShown(value)}
                  />
                  {label}
                </label>
              ))}
            </div>
          </fieldset>
        </div>
      </div>
    </div>
  );
}

function Page() {
  const router = useRouter();
  const wanted = useSearchParams().get("run");
  const runs = useApi<Summary[]>("/runs");
  const chosen =
    runs.data?.find((r) => r.id === wanted) ??
    runs.data?.find(
      (r) =>
        r.pretrained &&
        r.config.model_type === "vae" &&
        r.config.latent_dim === 2 &&
        r.config.dataset === "mnist",
    ) ??
    runs.data?.[0];
  const run = useApi<Run>(chosen ? `/runs/${chosen.id}` : null);
  const examples = useApi<Examples>(chosen ? `/examples/${chosen.config.dataset}` : null);
  const [decoder, setDecoder] = useState<{ id: string; layers?: Layer[]; error?: string }>();
  const id = chosen?.id;
  useEffect(() => {
    if (!id) return;
    let alive = true;
    apiFile(`/runs/${id}/decoder`)
      .then((file) => alive && setDecoder({ id, layers: readLayers(file) }))
      .catch((error: Error) => alive && setDecoder({ id, error: error.message }));
    return () => {
      alive = false;
    };
  }, [id]);

  const error = runs.error ?? run.error ?? examples.error ?? decoder?.error;
  if (error) return <Failed message={error} onRetry={() => window.location.reload()} />;
  if (runs.data && !chosen)
    return (
      <p className="text-muted-foreground py-24 text-center">
        There is no model yet. Train one first.
      </p>
    );
  const ready = run.data && examples.data && decoder?.id === id && decoder?.layers;
  return (
    <>
      <PageHeader
        title="Every code is a picture"
        tab="Map"
        action={
          runs.data &&
          chosen && (
            <RunPicker
              runs={runs.data}
              value={chosen.id}
              onChange={(next) => router.replace(`/?run=${next}`, { scroll: false })}
            />
          )
        }
      >
        An autoencoder squeezes 784 pixels into a few numbers, then draws the picture again from
        those alone. Move the loupe to see what each code becomes.
      </PageHeader>
      {ready ? (
        <Map
          key={id}
          run={run.data!}
          layers={decoder!.layers!}
          names={examples.data!.class_names}
        />
      ) : (
        <Loading what="the model" />
      )}
    </>
  );
}

export default function Home() {
  return (
    <Suspense>
      <Page />
    </Suspense>
  );
}
