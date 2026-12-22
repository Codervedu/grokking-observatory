// Record the README animation and preview image from the real page.
//
//   python -m http.server 8000 -d docs
//   cd web && npm install --no-save playwright-core
//   node ../tools/record.mjs http://localhost:8000 /usr/bin/google-chrome
//
// Needs ffmpeg. Writes docs/grokking.gif and docs/preview.png.
import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(join(process.cwd(), "package.json"))("playwright-core");
const [url, executablePath] = process.argv.slice(2);
const docs = fileURLToPath(new URL("../docs/", import.meta.url));
const FRAMES = 90;

const browser = await chromium.launch({ executablePath, args: ["--no-sandbox"] });
const page = await browser.newPage({ viewport: { width: 1000, height: 900 }, reducedMotion: "reduce" });
await page.goto(url);
await page.waitForFunction(() => window.observatory?.ready());
// The animation has no pointer, so leave out what needs one.
await page.addStyleTag({ content: "#answer,#play,.run-name,.small-rings{display:none!important}.asked{justify-content:flex-end}.views{grid-template-columns:repeat(2,minmax(0,1fr))!important}.player{grid-template-columns:1fr!important}" });
await page.evaluate(() => dispatchEvent(new Event("resize")));

const stage = page.locator("#stage");
const frames = mkdtempSync(join(tmpdir(), "grok-"));
const total = await page.evaluate(() => window.observatory.steps());
for (let f = 0; f < FRAMES; f++) {
  await page.evaluate((s) => window.observatory.seek(s), (f / (FRAMES - 1)) ** 2 * total);
  await stage.screenshot({ path: join(frames, `${String(f).padStart(3, "0")}.jpg`), type: "jpeg", quality: 92 });
}
await browser.close();

const input = ["-y", "-v", "error", "-framerate", "10", "-i", join(frames, "%03d.jpg")];
// Hold the last frame for two seconds before the loop restarts.
const filter = "tpad=stop_mode=clone:stop_duration=2,scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle";
execFileSync("ffmpeg", [...input, "-filter_complex", filter, join(docs, "grokking.gif")]);
const last = join(frames, `${String(Math.round(FRAMES * 0.62)).padStart(3, "0")}.jpg`);
execFileSync("ffmpeg", ["-y", "-v", "error", "-i", last, join(docs, "preview.png")]);
