/** Loading a recorded run. The file layout is documented in grok/export.py. */

export interface Summary {
  seed: number;
  memorised_at: number | null;
  generalised_at: number | null;
  train_acc: number;
  test_acc: number;
  key_frequencies: number[];
  key_share: number;
}

export interface RunInfo {
  id: string;
  title: string;
  file: string;
  config: { p: number; train_frac: number; weight_decay: number; shuffle_labels: boolean; steps: number };
  summary: Summary;
  snap_steps: number[];
  ring_freqs: number[];
  curve: { step: number[]; train_acc: number[]; test_acc: number[]; weights: number[] };
}

export interface Run extends RunInfo {
  /** 1 where the question was in the training set. */
  seen: Uint8Array;
  answers: Uint8Array;
  /** Predictions for snapshot s start at s * p * p. */
  preds: Uint8Array;
  spectrum: Float32Array;
  rings: Float32Array;
}

export function parseRun(info: RunInfo, buf: ArrayBuffer): Run {
  const { p } = info.config;
  const cells = p * p;
  const snaps = info.snap_steps.length;
  const freqs = (p - 1) / 2;
  const ringSize = snaps * info.ring_freqs.length * p * 2;
  const floatsAt = cells * (2 + snaps);
  const expected = floatsAt + 4 * (snaps * freqs + ringSize);
  if (buf.byteLength !== expected) {
    throw new Error(`${info.file} is ${buf.byteLength} bytes, expected ${expected}`);
  }
  // Copy the floats out, because their offset may not be a multiple of four.
  const floats = new Float32Array(buf.slice(floatsAt));
  return {
    ...info,
    seen: new Uint8Array(buf, 0, cells),
    answers: new Uint8Array(buf, cells, cells),
    preds: new Uint8Array(buf, 2 * cells, snaps * cells),
    spectrum: floats.subarray(0, snaps * freqs),
    rings: floats.subarray(snaps * freqs),
  };
}

export async function loadRun(info: RunInfo): Promise<Run> {
  const res = await fetch(`data/${info.file}`);
  if (!res.ok) throw new Error(`Could not load data/${info.file} (${res.status})`);
  const packed = Uint8Array.from(atob(await res.json()), (c) => c.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
  const buf = await new Response(stream).arrayBuffer();
  return parseRun(info, buf);
}
