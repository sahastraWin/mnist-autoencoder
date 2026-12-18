import assert from "node:assert/strict";
import { test } from "node:test";

import { decode, readLayers } from "./decoder.ts";
import { duration, parameters, parseLayers } from "./format.ts";
import { around, bytes, clearSpot, ticks, toCode, toMap, toSheet } from "./map.ts";
import type { Plane } from "./types.ts";

const plane: Plane = {
  origin: [1, 1, 1],
  right: [1, 0, 0],
  up: [0, 0, 1],
  extent: [-2, 2, -2, 2],
  explained: 0.5,
};

test("a decoder file is read and calculated like on the server", () => {
  // 2 inputs, 2 hidden units with ReLU, 1 output with sigmoid
  const file = new Float32Array([2, 2, 1, -1, 2, 1, 0.5, 0, 2, 1, 3, 5, -1]);
  const layers = readLayers(file.buffer);
  assert.deepEqual(
    layers.map((l) => [l.inputs, l.outputs]),
    [
      [2, 2],
      [2, 1],
    ],
  );
  // hidden: [1 + 0.5, -1] becomes [1.5, 0], output: sigmoid(1.5 * 3 - 1)
  assert.ok(Math.abs(decode(layers, [1, 0])[0] - 1 / (1 + Math.exp(-3.5))) < 1e-6);
  assert.throws(() => readLayers(file.slice(0, 9).buffer));
});

test("sheet and map turn into each other, and up is up", () => {
  assert.deepEqual(toSheet(plane, [-2, 2]), [0, 0]);
  assert.deepEqual(toMap(plane, toSheet(plane, [0.5, -1])), [0.5, -1]);
  assert.deepEqual(toCode(plane, [2, -1]), [3, 1, 0]);
});

test("the class around a place", () => {
  const points: [number, number][] = [
    [0, 0],
    [0.05, 0],
    [0, 0.05],
    [1.5, 1.5],
  ];
  assert.deepEqual(around(plane, points, [3, 3, 8, 1], [0, 0]), {
    label: 3,
    share: 2 / 3,
    images: 3,
  });
  assert.equal(around(plane, points, [3, 3, 8, 1], [1.5, 1.5]), null);
});

test("the loupe starts where the test images agree", () => {
  const mixed = Array.from({ length: 16 }, (): [number, number] => [0, 0]);
  const alike = Array.from({ length: 16 }, (): [number, number] => [1, 1]);
  const labels = [...mixed.map((_, i) => i % 2), ...alike.map(() => 7)];
  assert.deepEqual(clearSpot(plane, [...mixed, ...alike], labels), [0.75, 0.25]);
  assert.deepEqual(clearSpot(plane, [], []), [0.5, 0.5]);
});

test("parameters of the plain and the variational model", () => {
  assert.equal(parameters([256, 128], 32, "ae"), 476_720);
  assert.equal(parameters([256, 128], 32, "vae") - parameters([256, 128], 32, "ae"), 129 * 32);
});

test("layers, ticks, times and pixels", () => {
  assert.deepEqual(parseLayers("256, 128"), [256, 128]);
  for (const wrong of ["", "0", "a", "1.5", "9999", "1 1 1 1 1"])
    assert.equal(parseLayers(wrong), null);
  assert.deepEqual(ticks(0, 1), [0, 0.5, 1]);
  assert.deepEqual(ticks(14.2, 23.1), [15, 20]);
  assert.equal(duration(125.4), "2 min 5 s");
  assert.deepEqual([...bytes("AP8=")], [0, 255]);
});
