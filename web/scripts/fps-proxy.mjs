// Proxy for the phone fps check (not part of CI). Run against a production
// build with the API up:   node scripts/fps-proxy.mjs
// Throttles the CPU 4x through CDP, orbits the camera by mouse drag for 5 s and
// counts requestAnimationFrame frames, at two heavy venues.
import { chromium } from "@playwright/test";

const BASE = process.env.BASE_URL ?? "http://localhost:3000";
const API = process.env.API_URL ?? "http://localhost:8000";
const RATE = Number(process.env.CPU_RATE ?? 4);
const SECONDS = 5;

const venues = await (await fetch(`${API}/venues`)).json();
const targets = ["motera", "chinnaswamy"].map((k) => venues.find((v) => v.key === k));

const browser = await chromium.launch({
  args: process.env.GL_ARGS ? process.env.GL_ARGS.split(" ") : ["--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=d3d11"], // real GPU on Windows; GL_ARGS="--enable-unsafe-swiftshader" for software GL (~20 fps, meaningless)
});
// a phone-sized viewport and pixel ratio
const ctx = await browser.newContext({
  viewport: { width: 412, height: 915 },
  deviceScaleFactor: 2.6,
});
const page = await ctx.newPage();
const cdp = await ctx.newCDPSession(page);

await page.goto(BASE);
await page.locator("[data-ground3d]").waitFor({ timeout: 60_000 });
const gl = await page.evaluate(() => {
  const c = document.createElement("canvas").getContext("webgl2");
  const e = c?.getExtension("WEBGL_debug_renderer_info");
  return e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : "unknown";
});
console.log(`renderer: ${gl}; cpu throttle: ${RATE}x`);
await cdp.send("Emulation.setCPUThrottlingRate", { rate: RATE });

for (const v of targets) {
  await page.locator(`button[title="${v.label}, ${v.city}"]`).click();
  const g = page.locator("[data-ground3d]");
  await page.waitForFunction(
    (key) => {
      const el = document.querySelector("[data-ground3d]");
      return el?.dataset.venue === key && el.dataset.flying === "false";
    },
    v.key,
    { timeout: 120_000 },
  );
  await g.scrollIntoViewIfNeeded();
  const box = await g.boundingBox();
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  await page.evaluate(() => {
    window.__frames = 0;
    const tick = () => {
      window.__frames++;
      window.__raf = requestAnimationFrame(tick);
    };
    window.__raf = requestAnimationFrame(tick);
  });
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  const t0 = Date.now();
  let a = 0;
  while (Date.now() - t0 < SECONDS * 1000) {
    a += 0.15;
    await page.mouse.move(cx + Math.sin(a) * 90, cy + Math.cos(a) * 40);
  }
  await page.mouse.up();
  const frames = await page.evaluate(() => {
    cancelAnimationFrame(window.__raf);
    return window.__frames;
  });
  const secs = (Date.now() - t0) / 1000;
  console.log(`${v.key}: ${frames} frames in ${secs.toFixed(1)} s = ${(frames / secs).toFixed(1)} fps`);
}
await browser.close();
