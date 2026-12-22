import assert from "node:assert/strict";
import { test } from "node:test";
import { fromX, inverse, locate, phaseOf, ringOrder, toX } from "../src/maths.ts";
import { parseRun, type RunInfo } from "../src/data.ts";

test("inverse undoes multiplication on the clock", () => {
  for (let k = 1; k < 113; k++) assert.equal((k * inverse(k, 113)) % 113, 1);
});

test("neighbours on a ring are one small turn apart", () => {
  const order = ringOrder(41, 113);
  assert.equal(new Set(order).size, 113);
  for (let j = 0; j < 112; j++) {
    assert.equal((41 * (order[j + 1] - order[j] + 113)) % 113, 1);
  }
});

test("locate finds the snapshots around a step", () => {
  assert.deepEqual(locate([0, 100, 300], 200), { i: 1, t: 0.5 });
  assert.deepEqual(locate([0, 100, 300], 300), { i: 2, t: 0 });
});

test("the time scale can be undone", () => {
  assert.ok(Math.abs(fromX(toX(1234, 15000), 15000) - 1234) < 1e-9);
});

test("phases follow the two accuracies", () => {
  assert.equal(phaseOf(0.01, 0.01), "guessing");
  assert.equal(phaseOf(1, 0.1), "memorised");
  assert.equal(phaseOf(1, 1), "understood");
});

test("a file of the wrong size is refused", () => {
  const info = { file: "x", snap_steps: [0], ring_freqs: [1], config: { p: 5 } } as RunInfo;
  const right = 25 * 3 + 4 * (2 + 5 * 2);
  assert.equal(parseRun(info, new ArrayBuffer(right)).rings.length, 10);
  assert.throws(() => parseRun(info, new ArrayBuffer(right + 1)), /expected/);
});
