import type { Config } from "./types.ts";

export const DATASET: Record<Config["dataset"], string> = {
  mnist: "Digits",
  fashion_mnist: "Clothes",
};

export const percent = (share: number, digits = 1) => `${(100 * share).toFixed(digits)}%`;

export const count = (n: number) => n.toLocaleString("en-US");

const KIND = { ae: "Plain", dae: "Denoising", vae: "Variational" };

/** Own runs keep the name they were given. The others are called by what they are. */
export function title(config: Config, pretrained = true): string {
  if (!pretrained) return config.name.charAt(0).toUpperCase() + config.name.slice(1);
  return `${KIND[config.model_type]}, ${config.latent_dim} numbers`;
}

export const CONFIG_NAME: Record<string, string> = {
  vanilla_ae: "Plain, 32 numbers",
  denoising_ae: "Denoising, 32 numbers",
  vae_32d: "Variational, 32 numbers",
  ae_2d: "Plain, 2 numbers",
  vae: "Variational, 2 numbers",
};

export function duration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

/** "16 Dec, 10:32" */
export const moment = (time: string) =>
  new Date(time).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });

/** Weights and biases of the encoder and decoder that a config describes. */
export function parameters(
  hidden: number[],
  latent: number,
  kind: Config["model_type"],
  pixels = 784,
): number {
  const chain = (sizes: number[]) =>
    sizes.slice(1).reduce((sum, size, i) => sum + (sizes[i] + 1) * size, 0);
  const heads = kind === "vae" ? 2 * latent : latent;
  return chain([pixels, ...hidden, heads]) + chain([latent, ...hidden.toReversed(), pixels]);
}

/** "256, 128" to [256, 128]. Null if it is not a list of layer sizes. */
export function parseLayers(text: string): number[] | null {
  const sizes = text
    .split(/[\s,]+/)
    .filter(Boolean)
    .map(Number);
  const valid = sizes.every((n) => Number.isInteger(n) && n >= 1 && n <= 1024);
  return valid && sizes.length >= 1 && sizes.length <= 4 ? sizes : null;
}
