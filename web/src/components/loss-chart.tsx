import type { Config, Epoch } from "@/lib/types";

import { LineChart } from "./charts";

/** Training and validation loss. A variational model also gets a chart of its KL term. */
export function LossChart({ config, epochs }: { config: Config; epochs: Epoch[] }) {
  const range: [number, number] = [1, Math.max(config.epochs, 2)];
  const of = (pick: (e: Epoch) => number): [number, number][] =>
    epochs.map((e) => [e.epoch, pick(e)]);
  return (
    <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
      <LineChart
        x="Epoch"
        y={
          config.loss === "bce"
            ? "Error of the copy, nats per image"
            : "Squared error of the copy, per image"
        }
        range={range}
        lines={[
          { name: "New images", points: of((e) => e.val.reconstruction), color: "var(--mask)" },
          {
            name: "Training images",
            points: of((e) => e.train.reconstruction),
            color: "var(--grey)",
            dashed: true,
          },
        ]}
      />
      {config.model_type === "vae" && (
        <LineChart
          x="Epoch"
          y="KL, the information in the code, nats per image"
          range={range}
          lines={[{ name: "KL", points: of((e) => e.val.kl), color: "var(--ink)" }]}
        />
      )}
    </div>
  );
}
