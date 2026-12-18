import { DATASET, moment, title } from "@/lib/format";
import type { Summary } from "@/lib/types";

/** Models by dataset, in a native select so that it works with any keyboard or phone. */
export function RunPicker({
  runs,
  value,
  onChange,
  label = "Model",
}: {
  runs: Summary[];
  value: string;
  onChange: (id: string) => void;
  label?: string;
}) {
  return (
    <label className="flex w-full items-center gap-3 sm:w-auto">
      <span className="text-muted-foreground">{label}</span>
      <select
        className="field min-w-0 font-medium sm:w-auto"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {(["mnist", "fashion_mnist"] as const).map((dataset) => {
          const group = runs.filter((r) => r.config.dataset === dataset);
          return (
            group.length > 0 && (
              <optgroup key={dataset} label={DATASET[dataset]}>
                {group.map((r) => (
                  <option key={r.id} value={r.id}>
                    {title(r.config, r.pretrained)} ({DATASET[dataset].toLowerCase()}
                    {!r.pretrained && `, ${moment(r.created_at)}`})
                  </option>
                ))}
              </optgroup>
            )
          );
        })}
      </select>
    </label>
  );
}

export function DatasetSwitch({
  value,
  onChange,
}: {
  value: Summary["config"]["dataset"];
  onChange: (dataset: Summary["config"]["dataset"]) => void;
}) {
  return (
    <fieldset className="flex rounded-md border">
      <legend className="sr-only">Images</legend>
      {(["mnist", "fashion_mnist"] as const).map((d) => (
        <label
          key={d}
          className="has-checked:bg-foreground has-checked:text-background has-focus-visible:ring-ring/60 flex h-10 cursor-pointer items-center px-4 font-medium first-of-type:rounded-l-md last-of-type:rounded-r-md has-focus-visible:ring-3"
        >
          <input
            type="radio"
            name="dataset"
            className="sr-only"
            checked={value === d}
            onChange={() => onChange(d)}
          />
          {DATASET[d]}
        </label>
      ))}
    </fieldset>
  );
}
