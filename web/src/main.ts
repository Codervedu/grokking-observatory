import { loadRun, type Run, type RunInfo } from "./data.ts";
import { fromX, locate, phaseOf, ringOrder, toX } from "./maths.ts";

const PLAY_SECONDS = 14;
const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;
const pct = (x: number) => (x > 0.99 && x < 1 ? `${Math.floor(x * 1000) / 10}%` : `${Math.round(x * 100)}%`);
const num = (x: number) => x.toLocaleString("en");

const map = $<HTMLCanvasElement>("map");
const ringCanvas = $<HTMLCanvasElement>("ring");
const scrub = $<HTMLInputElement>("scrub");
const playButton = $<HTMLButtonElement>("play");
const stage = $("stage");
const colours = getComputedStyle(stage);
const colour = (name: string) => colours.getPropertyValue(`--${name}`).trim();

let infos: RunInfo[] = [];
let run: Run | null = null;
let step = 0;
let ringIndex = 0;
let playing = false;
let picked: { a: number; b: number } | null = null;
let hover: { a: number; b: number } | null = null;
const cache = new Map<string, Promise<Run>>();

// ---------------------------------------------------------------- drawing

function sized(canvas: HTMLCanvasElement) {
  const size = Math.round(canvas.clientWidth * Math.min(devicePixelRatio || 1, 2));
  if (canvas.width !== size) canvas.width = canvas.height = size;
  return { ctx: canvas.getContext("2d")!, size };
}

function rgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [n >> 16, (n >> 8) & 255, n & 255];
}

const small = document.createElement("canvas");

function drawMap(r: Run, snap: number) {
  const { p } = r.config;
  small.width = small.height = p;
  const sctx = small.getContext("2d")!;
  const img = sctx.createImageData(p, p);
  const [seen, unseen, empty] = [rgb(colour("seen")), rgb(colour("unseen")), rgb(colour("empty"))];
  const at = snap * p * p;
  for (let i = 0; i < p * p; i++) {
    const right = r.preds[at + i] === r.answers[i];
    const c = right ? (r.seen[i] ? seen : unseen) : empty;
    // Row i = a * p + b. Draw a across and b upwards.
    const x = Math.floor(i / p);
    const y = p - 1 - (i % p);
    img.data.set([c[0], c[1], c[2], 255], (y * p + x) * 4);
  }
  sctx.putImageData(img, 0, 0);

  const { ctx, size } = sized(map);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(small, 0, 0, size, size);
  const mark = hover ?? picked;
  if (mark) {
    const cell = size / p;
    ctx.strokeStyle = colour("ink");
    ctx.lineWidth = Math.max(2, size / 250);
    const grow = cell * 0.9;
    ctx.strokeRect(mark.a * cell - grow, (p - 1 - mark.b) * cell - grow, cell + 2 * grow, cell + 2 * grow);
  }
}

/** Positions of all numbers on ring r, blended between two snapshots. */
function ringPoints(r: Run, ring: number, i: number, t: number): Float32Array {
  const { p } = r.config;
  const len = p * 2;
  const start = (s: number) => (s * r.ring_freqs.length + ring) * len;
  const from = start(i);
  const to = start(Math.min(i + 1, r.snap_steps.length - 1));
  const out = new Float32Array(len);
  for (let j = 0; j < len; j++) out[j] = r.rings[from + j] * (1 - t) + r.rings[to + j] * t;
  return out;
}

function drawRing(canvas: HTMLCanvasElement, r: Run, ring: number, i: number, t: number, big: boolean) {
  const { p } = r.config;
  const { ctx, size } = sized(canvas);
  const pts = ringPoints(r, ring, i, t);
  let far = 0;
  for (let n = 0; n < p; n++) far = Math.max(far, Math.hypot(pts[2 * n], pts[2 * n + 1]));
  const scale = (size * (big ? 0.43 : 0.45)) / far;
  const x = (n: number) => size / 2 + pts[2 * n] * scale;
  const y = (n: number) => size / 2 - pts[2 * n + 1] * scale;
  const unit = size / 460;

  ctx.clearRect(0, 0, size, size);
  ctx.lineJoin = "round";
  ctx.strokeStyle = colour("thread");
  ctx.lineWidth = big ? 1.6 * unit : 5 * unit;
  ctx.beginPath();
  ringOrder(r.ring_freqs[ring], p).forEach((n, j) => (j ? ctx.lineTo(x(n), y(n)) : ctx.moveTo(x(n), y(n))));
  ctx.closePath();
  ctx.stroke();
  if (!big) return;

  ctx.fillStyle = colour("ink");
  for (let n = 0; n < p; n++) {
    ctx.beginPath();
    ctx.arc(x(n), y(n), 2.6 * unit, 0, 7);
    ctx.fill();
  }
  const mark = hover ?? picked;
  if (!mark) return;
  ctx.font = `700 ${19 * unit}px "Alegreya Sans", sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const n of new Set([mark.a, mark.b])) {
    ctx.fillStyle = "#13233f";
    ctx.strokeStyle = colour("ink");
    ctx.lineWidth = 2 * unit;
    ctx.beginPath();
    ctx.arc(x(n), y(n), 15 * unit, 0, 7);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = colour("ink");
    ctx.fillText(String(n), x(n), y(n) + unit);
  }
}

const M = { left: 44, right: 12, top: 12, bottom: 24 };

function curvePath(r: RunInfo, values: number[], w: number, h: number, m: typeof M) {
  const total = r.config.steps;
  return r.curve.step
    .map((s, i) => {
      const px = m.left + toX(s, total) * (w - m.left - m.right);
      const py = m.top + (1 - values[i]) * (h - m.top - m.bottom);
      return `${i ? "L" : "M"}${px.toFixed(1)} ${py.toFixed(1)}`;
    })
    .join("");
}

function drawCurve(r: RunInfo) {
  const svg = $<SVGSVGElement>("curve");
  const w = svg.clientWidth;
  const h = svg.clientHeight;
  const total = r.config.steps;
  const px = (s: number) => M.left + toX(s, total) * (w - M.left - M.right);
  const py = (v: number) => M.top + (1 - v) * (h - M.top - M.bottom);
  const ticks = [0, 100, 1000, 3000, 6000, 10000, total].filter((s) => w > 500 || [0, 1000, 6000, total].includes(s));
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.innerHTML =
    [0, 0.5, 1]
      .map((v) => `<line class="grid" x1="${M.left}" x2="${w - M.right}" y1="${py(v)}" y2="${py(v)}"/>
        <text x="${M.left - 8}" y="${py(v) + 5}" text-anchor="end">${v * 100}%</text>`)
      .join("") +
    ticks
      .map((s) => `<text x="${px(s)}" y="${h - 4}" text-anchor="${s === total ? "end" : s ? "middle" : "start"}">${s ? num(s) : "step 0"}</text>`)
      .join("") +
    `<path class="seen-line" d="${curvePath(r, r.curve.train_acc, w, h, M)}"/>
     <path class="unseen-line" d="${curvePath(r, r.curve.test_acc, w, h, M)}"/>
     <line class="head" id="head" y1="${M.top - 6}" y2="${h - M.bottom}"/>
     <circle class="seen-dot" id="dot-seen" r="5"/><circle class="unseen-dot" id="dot-unseen" r="5"/>`;
  // Line the slider up with the plot: its thumb is about 16px wide.
  scrub.style.marginLeft = `${M.left - 8}px`;
  scrub.style.width = `${w - M.left - M.right + 16}px`;
}

function drawSpectrum(r: Run, i: number, t: number) {
  const svg = $<SVGSVGElement>("spectrum");
  const w = svg.clientWidth;
  const h = svg.clientHeight;
  const n = (r.config.p - 1) / 2;
  const next = Math.min(i + 1, r.snap_steps.length - 1);
  // One fixed scale for the whole run, so bars can be compared through time.
  let top = 0;
  for (const v of r.spectrum) top = Math.max(top, v);
  const cellW = (w - 40) / n;
  const keys = new Set(r.summary.key_frequencies);
  let out = "";
  for (let k = 0; k < n; k++) {
    const v = r.spectrum[i * n + k] * (1 - t) + r.spectrum[next * n + k] * t;
    const bh = Math.max(1, (v / top) * (h - 46));
    const isKey = keys.has(k + 1);
    out += `<rect class="bar${isKey ? " on" : ""}" x="${40 + k * cellW + 1}" y="${h - 24 - bh}" width="${Math.max(1, cellW - 2)}" height="${bh}" rx="2"><title>Rhythm ${k + 1}: ${(v * 100).toFixed(1)}%</title></rect>`;
    if (isKey) out += `<text class="name" text-anchor="middle" x="${40 + (k + 0.5) * cellW}" y="${h - 6}">${k + 1}</text>`;
  }
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.innerHTML =
    `<line class="grid" x1="40" x2="${w}" y1="${h - 24}" y2="${h - 24}"/><line class="grid" x1="40" x2="${w}" y1="22" y2="22"/>
     <text x="34" y="27" text-anchor="end">${Math.round(top * 100)}%</text><text x="34" y="${h - 19}" text-anchor="end">0%</text>` + out;
}

// ---------------------------------------------------------------- playback

function valueAt(r: RunInfo, values: number[], s: number) {
  const { i, t } = locate(r.curve.step, s);
  return values[i] * (1 - t) + (values[i + 1] ?? values[i]) * t;
}

function describe(r: Run, seen: number, unseen: number): [string, string] {
  const scores = `${pct(seen)} right on practised sums, ${pct(unseen)} on new ones.`;
  const done = step >= r.config.steps;
  switch (phaseOf(seen, unseen)) {
    case "guessing":
      return ["Guessing.", scores];
    case "memorising":
      return ["Memorising.", scores];
    case "clicking":
      return ["Something is clicking.", scores];
    case "understood":
      return ["It has learned the rule.", scores];
    case "memorised":
      return [done ? "Training ends here, before it found the rule." : "It knows its practice sums by heart.", scores];
  }
}

function render() {
  if (!run) return;
  const r = run;
  const total = r.config.steps;
  const { i, t } = locate(r.snap_steps, step);
  const seen = valueAt(r, r.curve.train_acc, step);
  const unseen = valueAt(r, r.curve.test_acc, step);

  drawMap(r, t < 0.5 ? i : Math.min(i + 1, r.snap_steps.length - 1));
  drawRing(ringCanvas, r, ringIndex, i, t, true);
  document.querySelectorAll<HTMLCanvasElement>("#small-rings canvas").forEach((c, n) => drawRing(c, r, n, i, t, false));

  const [phase, detail] = describe(r, seen, unseen);
  $("phase").textContent = phase;
  $("phase-detail").textContent = detail;

  const svg = $<SVGSVGElement>("curve");
  const x = M.left + toX(step, total) * (svg.clientWidth - M.left - M.right);
  const y = (v: number) => M.top + (1 - v) * (svg.clientHeight - M.top - M.bottom);
  $("head").setAttribute("x1", String(x));
  $("head").setAttribute("x2", String(x));
  for (const [id, v] of [["dot-seen", seen], ["dot-unseen", unseen]] as const) {
    $(id).setAttribute("cx", String(x));
    $(id).setAttribute("cy", String(y(v)));
  }
  scrub.value = String(toX(step, total) * 1000);
  scrub.setAttribute("aria-valuetext", `Step ${num(Math.round(step))}. ${phase} ${detail}`);
  drawSpectrum(r, i, t);
  $("spec-step").textContent = num(Math.round(step));
  showAnswer(r, t < 0.5 ? i : Math.min(i + 1, r.snap_steps.length - 1));
}

function showAnswer(r: Run, snap: number) {
  const mark = hover ?? picked;
  if (!mark) {
    $("answer").textContent = "Pick a cell in the square to ask the network that sum.";
    return;
  }
  const { p } = r.config;
  const i = mark.a * p + mark.b;
  const guess = r.preds[snap * p * p + i];
  const right = r.answers[i];
  const seen = r.seen[i] ? "It practised this one" : "It has never seen this one";
  const verdict = guess === right ? "right" : `wrong, the answer is ${right}`;
  const rule = r.config.shuffle_labels ? " (answers here are random)" : "";
  $("answer").textContent = `${mark.a} + ${mark.b} on the clock: it says ${guess}, ${verdict}. ${seen}${rule}.`;
}

let last = 0;
function tick(now: number) {
  if (!playing || !run) return;
  const total = run.config.steps;
  const x = Math.min(1, toX(step, total) + Math.min(now - last, 100) / 1000 / PLAY_SECONDS);
  last = now;
  step = fromX(x, total);
  if (x >= 1) {
    step = total;
    setPlaying(false);
  }
  render();
  requestAnimationFrame(tick);
}

function setPlaying(on: boolean) {
  playing = on;
  playButton.textContent = on ? "Pause" : run && step >= run.config.steps ? "Replay" : "Play";
  if (on) {
    last = performance.now();
    requestAnimationFrame(tick);
  }
}

function seek(s: number) {
  step = s;
  setPlaying(false);
  render();
}

// ---------------------------------------------------------------- choosing a run

const BLURB: Record<string, string> = {
  baseline: "30% of the sums to practise on, weight decay 1.",
  "no-decay": "Nothing pushes the weights to shrink.",
  "gentle-decay": "Weight decay 0.3 instead of 1.",
  "less-data": "20% of the sums to practise on.",
  "more-data": "60% of the sums to practise on.",
  "no-rule": "Answers dealt out at random, so there is no rule.",
};

function result(r: RunInfo): string {
  const s = r.summary;
  if (s.generalised_at !== null) return `Learned the rule by step ${num(s.generalised_at)}.`;
  return `Did not learn the rule in ${num(r.config.steps)} steps. ${pct(s.test_acc)} on new sums at the end.`;
}

function buildGallery() {
  const m = { left: 2, right: 2, top: 4, bottom: 4 };
  $("recipes").innerHTML = infos
    .map(
      (r) => `<button type="button" class="recipe" data-id="${r.id}" aria-pressed="false">
        <b>${r.title}</b><span class="what">${BLURB[r.id] ?? ""}</span>
        <svg viewBox="0 0 320 76" preserveAspectRatio="none" aria-hidden="true">
          <line class="grid" x1="0" x2="320" y1="72" y2="72" vector-effect="non-scaling-stroke"/>
          <path class="seen-line" vector-effect="non-scaling-stroke" d="${curvePath(r, r.curve.train_acc, 320, 76, m)}"/>
          <path class="unseen-line" vector-effect="non-scaling-stroke" d="${curvePath(r, r.curve.test_acc, 320, 76, m)}"/>
        </svg><span class="result">${result(r)}</span></button>`,
    )
    .join("");
  const at = (v: number | null) => (v === null ? "never" : num(v));
  $("table").innerHTML =
    `<thead><tr><th>Network</th><th>Practised sums 99% right</th><th>New sums 99% right</th><th>New sums at the end</th></tr></thead><tbody>` +
    infos
      .map((r) => `<tr><td>${r.title}</td><td>step ${at(r.summary.memorised_at)}</td><td>${r.summary.generalised_at === null ? "" : "step "}${at(r.summary.generalised_at)}</td><td>${(r.summary.test_acc * 100).toFixed(1)}%</td></tr>`)
      .join("") +
    "</tbody>";
  $("recipes").addEventListener("click", (e) => {
    const id = (e.target as Element).closest<HTMLElement>("[data-id]")?.dataset.id;
    if (!id) return;
    stage.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    void choose(id, true);
  });
}

let wanted = "";
async function choose(id: string, play: boolean) {
  const info = infos.find((r) => r.id === id) ?? infos[0];
  wanted = info.id;
  setPlaying(false);
  $("phase").textContent = "Loading the recording";
  $("phase-detail").textContent = "";
  if (!cache.has(info.id)) cache.set(info.id, loadRun(info));
  let loaded: Run;
  try {
    loaded = await cache.get(info.id)!;
  } catch (err) {
    cache.delete(info.id);
    if (wanted === info.id) $("phase").textContent = `${(err as Error).message}. Reload the page to try again.`;
    return;
  }
  if (wanted !== info.id) return; // another run was picked while this one loaded
  run = loaded;
  step = 0;
  ringIndex = 0;
  document.querySelectorAll<HTMLElement>(".recipe").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === info.id)));
  $("run-name").textContent = info.title;
  history.replaceState(null, "", info.id === infos[0].id ? "#" : `#${info.id}`);
  $("small-rings").innerHTML = info.ring_freqs
    .map((k, n) => `<button type="button" data-ring="${n}" aria-pressed="${n === 0}"><canvas></canvas>Rhythm ${k}</button>`)
    .join("");
  drawCurve(info);
  render();
  if (play) setPlaying(true);
}

// ---------------------------------------------------------------- controls

function cellAt(e: MouseEvent) {
  if (!run) return null;
  const { p } = run.config;
  const box = map.getBoundingClientRect();
  const clamp = (v: number) => Math.min(p - 1, Math.max(0, Math.floor(v * p)));
  return { a: clamp((e.clientX - box.left) / box.width), b: p - 1 - clamp((e.clientY - box.top) / box.height) };
}

function wire() {
  playButton.addEventListener("click", () => {
    if (!run) return;
    if (!playing && step >= run.config.steps) step = 0;
    setPlaying(!playing);
  });
  scrub.addEventListener("input", () => run && seek(fromX(Number(scrub.value) / 1000, run.config.steps)));

  const curve = $<SVGSVGElement>("curve");
  const drag = (e: PointerEvent) => {
    if (!run) return;
    const box = curve.getBoundingClientRect();
    const x = (e.clientX - box.left - M.left) / (box.width - M.left - M.right);
    seek(fromX(Math.min(1, Math.max(0, x)), run.config.steps));
  };
  curve.addEventListener("pointerdown", (e) => {
    curve.setPointerCapture(e.pointerId);
    drag(e);
  });
  curve.addEventListener("pointermove", (e) => curve.hasPointerCapture(e.pointerId) && drag(e));

  map.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    hover = cellAt(e);
    if (!playing) render();
  });
  map.addEventListener("pointerleave", () => {
    hover = null;
    if (!playing) render();
  });
  map.addEventListener("click", (e) => {
    picked = cellAt(e);
    if (!playing) render();
  });
  map.addEventListener("keydown", (e) => {
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!move || !run) return;
    e.preventDefault();
    const { p } = run.config;
    const from = picked ?? { a: 56, b: 56 };
    picked = { a: (from.a + move[0] + p) % p, b: (from.b + move[1] + p) % p };
    if (!playing) render();
  });
  $("small-rings").addEventListener("click", (e) => {
    const button = (e.target as Element).closest<HTMLElement>("[data-ring]");
    if (!button) return;
    ringIndex = Number(button.dataset.ring);
    document.querySelectorAll("[data-ring]").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
    if (!playing) render();
  });
  addEventListener("resize", () => {
    if (!run) return;
    drawCurve(run);
    render();
  });
}

async function start() {
  try {
    const res = await fetch("data/index.json");
    if (!res.ok) throw new Error(String(res.status));
    infos = (await res.json()).runs;
  } catch {
    $("phase").textContent = "Could not load the recordings. If you opened this file directly, serve the docs folder instead: python -m http.server -d docs";
    return;
  }
  buildGallery();
  const base = infos[0].summary as RunInfo["summary"] & Record<string, number>;
  $("ablation").textContent =
    `We can test it by surgery on the finished baseline network. Keep only its ${base.key_frequencies.length} strongest rhythms ` +
    `and it still gets ${pct(base.test_acc_only_keys)} of new sums right. Remove just those and it drops to ${pct(base.test_acc_without_keys)}. ` +
    `Remove the same number of other rhythms instead and it scores ${pct(base.test_acc_without_random_others)}.`;
  wire();
  await document.fonts.ready;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  await choose(location.hash.slice(1) || infos[0].id, !still);
}

// Lets the README recorder step the page frame by frame.
Object.assign(window, { observatory: { seek, steps: () => run?.config.steps ?? 0, ready: () => run !== null } });

void start();
