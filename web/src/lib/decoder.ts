/**
 * The decoder runs in the browser, so that the picture under the loupe follows the pointer
 * without asking the server. The file holds, for each layer: inputs, outputs, weights, biases.
 */
export interface Layer {
  inputs: number;
  outputs: number;
  weights: Float32Array;
  biases: Float32Array;
}

export function readLayers(file: ArrayBuffer): Layer[] {
  const numbers = new Float32Array(file);
  const layers: Layer[] = [];
  let at = 0;
  while (at < numbers.length) {
    const [inputs, outputs] = [numbers[at], numbers[at + 1]];
    const weights = numbers.subarray(at + 2, at + 2 + inputs * outputs);
    at += 2 + inputs * outputs;
    const biases = numbers.subarray(at, at + outputs);
    at += outputs;
    if (!(inputs > 0) || biases.length !== outputs) throw new Error("The decoder is incomplete.");
    layers.push({ inputs, outputs, weights, biases });
  }
  return layers;
}

/** 784 values from 0 to 1. */
export function decode(layers: Layer[], code: ArrayLike<number>): Float32Array {
  let x: ArrayLike<number> = code;
  let y = new Float32Array(0);
  layers.forEach((layer, index) => {
    y = Float32Array.from(layer.biases);
    for (let i = 0; i < layer.inputs; i++) {
      const value = x[i];
      // After ReLU about half of the values are zero and change nothing.
      if (value === 0) continue;
      const row = i * layer.outputs;
      for (let j = 0; j < layer.outputs; j++) y[j] += value * layer.weights[row + j];
    }
    const last = index === layers.length - 1;
    for (let j = 0; j < y.length; j++) y[j] = last ? 1 / (1 + Math.exp(-y[j])) : Math.max(y[j], 0);
    x = y;
  });
  return y;
}
