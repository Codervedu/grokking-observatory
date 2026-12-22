/** Small pure functions, kept apart from the page so they can be tested. */

/** The x such that k * x = 1 on a clock with p hours. p must be prime. */
export function inverse(k: number, p: number): number {
  for (let x = 1; x < p; x++) if ((k * x) % p === 1) return x;
  throw new Error(`${k} has no inverse mod ${p}`);
}

/**
 * The numbers 0..p-1 in the order they sit around the ring of frequency k.
 * Joining them in this order gives a clean circle once the network has learned
 * the frequency, and a scribble before that.
 */
export function ringOrder(k: number, p: number): number[] {
  const step = inverse(k, p);
  return Array.from({ length: p }, (_, j) => (j * step) % p);
}

/** Steps are drawn on a square-root scale, so that the fast start is visible. */
export const toX = (step: number, total: number) => Math.sqrt(step / total);
export const fromX = (x: number, total: number) => x * x * total;

/** Where a step falls between snapshots: the one before it, and how far past. */
export function locate(steps: number[], step: number): { i: number; t: number } {
  let i = steps.findLastIndex((s) => s <= step);
  i = Math.max(0, i);
  if (i >= steps.length - 1) return { i: steps.length - 1, t: 0 };
  return { i, t: (step - steps[i]) / (steps[i + 1] - steps[i]) };
}

export type Phase = "guessing" | "memorising" | "memorised" | "clicking" | "understood";

export function phaseOf(trainAcc: number, testAcc: number): Phase {
  if (testAcc >= 0.99) return "understood";
  if (testAcc >= 0.5) return "clicking";
  if (trainAcc >= 0.99) return "memorised";
  return trainAcc < 0.05 ? "guessing" : "memorising";
}
