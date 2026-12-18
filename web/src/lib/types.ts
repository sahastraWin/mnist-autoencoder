export type Dataset = "mnist" | "fashion_mnist";
export type Damage = "gaussian" | "salt_pepper" | "masking";

export interface Config {
  name: string;
  model_type: "ae" | "dae" | "vae";
  dataset: Dataset;
  latent_dim: number;
  hidden_units: number[];
  noise: Damage;
  noise_level: number;
  beta: number;
  loss: "bce" | "mse";
  learning_rate: number;
  batch_size: number;
  epochs: number;
  early_stopping_patience: number;
  clip_norm: number;
  seed: number;
}

export interface Terms {
  total: number;
  reconstruction: number;
  kl: number;
}

export interface Quality {
  mse: number;
  psnr: number;
  ssim: number;
}

export interface Epoch {
  epoch: number;
  train: Terms;
  val: Terms;
  grad_norm: number;
  clipped_share: number;
  seconds: number;
}

export interface Summary {
  id: string;
  created_at: string;
  config: Config;
  pretrained: boolean;
  epochs: number;
  best_epoch: number;
  seconds: number;
  parameters: number;
  test: Terms;
  quality: Quality;
  noise: { level: number; before: number; after: number }[];
  generation: { recognised: number; distance: number };
  knn_accuracy: number;
  active_dimensions: number | null;
  warning: string | null;
}

export interface Plane {
  origin: number[];
  right: number[];
  up: number[];
  /** Left, right, bottom, top */
  extent: [number, number, number, number];
  explained: number;
}

export interface Run extends Omit<Summary, "epochs" | "pretrained"> {
  epochs: Epoch[];
  early_stopped: boolean;
  cancelled: boolean;
  images_per_second: number;
  ssim_map: number[];
  latent: {
    plane: Plane;
    points: [number, number][];
    labels: number[];
    knn_accuracy: number;
    kl_per_dimension: number[] | null;
    active_dimensions: number | null;
  };
}

export interface Job {
  status: "idle" | "running" | "done" | "failed";
  stage: string;
  config: Config | null;
  epochs: Epoch[];
  run_id: string | null;
  problem: string | null;
  stopping: boolean;
}

export interface Examples {
  pixels: string[];
  labels: number[];
  class_names: string[];
}

export interface Picture {
  example?: number;
  image?: string;
}

export interface RepairAnswer {
  clean: string;
  damaged: string;
  damaged_quality: Quality;
  repaired: { run_id: string; pixels: string; quality: Quality }[];
}

export interface Frame {
  pixels: string;
  label: number;
  certainty: number;
}

export interface Strip {
  run_id: string | null;
  frames: Frame[];
}

export interface Spread {
  mean: number;
  std: number;
}

export type BenchmarkRow = {
  dataset: Dataset;
  config: string;
  seeds: number;
  parameters: number;
} & Record<
  | "psnr"
  | "ssim"
  | "reconstruction"
  | "kl"
  | "knn_accuracy"
  | "active_dimensions"
  | "recognised"
  | "distance"
  | "seconds"
  | `psnr_after_noise_${number}`
  | `psnr_before_noise_${number}`,
  Spread
>;

export interface Benchmark {
  measured_at: string;
  machine: string;
  tensorflow: string;
  real_images: Record<Dataset, { judge_accuracy: number; recognised: number; distance: number }>;
  configs: BenchmarkRow[];
  beta_sweep: {
    beta: number;
    psnr: number;
    kl: number;
    reconstruction: number;
    active_dimensions: number;
    recognised: number;
    distance: number;
  }[];
}
