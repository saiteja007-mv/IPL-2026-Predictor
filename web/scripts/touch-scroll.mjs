// Checks that a one-finger vertical swipe over the 3D ground scrolls the page
// on a phone (not part of CI). Production build + API up:  node scripts/touch-scroll.mjs
import { chromium } from "@playwright/test";

const BASE = process.env.BASE_URL ?? "http://localhost:3000";
const browser = await chromium.launch({
  args: ["--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=d3d11"],
});
let failed = false;
for (const [w, h] of [[375, 812], [740, 360]]) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  const cdp = await ctx.newCDPSession(page);
  await page.goto(BASE);
  const g = page.locator("[data-ground3d]");
  await g.waitFor({ timeout: 60_000 });
  const touchAction = await page.locator("canvas").evaluate((c) => { const out = []; for (let e = c; e && e !== document.body; e = e.parentElement) if (getComputedStyle(e).touchAction !== "auto") out.push(e.tagName + ":" + getComputedStyle(e).touchAction); return out.join(",") || "auto"; });
  if (process.env.FORCE_NONE) await page.evaluate(() => document.querySelectorAll("[data-ground3d] div, [data-ground3d] canvas").forEach((e) => (e.style.touchAction = "none")));
  const box0 = await g.boundingBox();
  // bring the canvas into view, then swipe up from its middle
  await page.evaluate(() => document.querySelector("[data-ground3d]").scrollIntoView({ block: "center" }));
  await page.waitForTimeout(300);
  const box = await g.boundingBox();
  const before = await page.evaluate(() => scrollY);
  // a real one-finger swipe through the input pipeline, so touch-action is honoured
  const x = Math.round(box.x + box.width / 2);
  const y0 = Math.round(Math.min(h - 60, Math.max(60, box.y + box.height / 2)));
  const touch = (type, y) =>
    cdp.send("Input.dispatchTouchEvent", { type, touchPoints: type === "touchEnd" ? [] : [{ x, y }] });
  await touch("touchStart", y0);
  for (let i = 1; i <= 12; i++) {
    await touch("touchMove", y0 - i * 12);
    await page.waitForTimeout(16);
  }
  await touch("touchEnd", 0);
  await page.waitForTimeout(500);
  const after = await page.evaluate(() => scrollY);
  const ok = after > before;
  failed ||= !ok;
  console.log(`${w}x${h}: canvas ${Math.round(box0.width)}x${Math.round(box0.height)} px, touch-action ${touchAction}, scrollY ${before} -> ${after} (${ok ? "scrolled" : "STUCK"})`);
  await ctx.close();
}
await browser.close();
process.exit(failed ? 1 : 0);
