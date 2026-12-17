import fs from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

// Renders every venue's 3D ground through the real app and writes a contact
// sheet to docs/superpowers/venue-signoff/ for comparison with the satellite
// reference. Needs the web app on BASE_URL and the API on API_URL.
const API = process.env.API_URL ?? "http://localhost:8000";
const OUT = path.resolve(__dirname, "../../docs/superpowers/venue-signoff");
const GROUND = '[data-ground3d]';

test("venue sign-off sheet", async ({ page, request }) => {
  const venues: { key: string; label: string; city: string }[] = await (
    await request.get(`${API}/venues`)
  ).json();
  fs.mkdirSync(OUT, { recursive: true });

  await page.goto("/");
  await page.locator(GROUND).waitFor({ timeout: 60_000 });

  const rows: string[] = [];
  for (const v of venues) {
    await page
      .locator(`button[title="${v.label}, ${v.city}"]`)
      .click();
    await expect(page.locator(GROUND)).toHaveAttribute("data-venue", v.key, {
      timeout: 60_000,
    });
    await expect(page.locator(GROUND)).toHaveAttribute("data-flying", "false", {
      timeout: 60_000,
    });
    await page.waitForTimeout(1500); // let damping and the first shadow pass settle
    await page.locator(GROUND).screenshot({ path: path.join(OUT, `${v.key}.png`) });
    rows.push(
      `<figure><img src="${v.key}.png" alt="${v.label}" width="520"><figcaption>${v.label}</figcaption></figure>`,
    );
  }

  fs.writeFileSync(
    path.join(OUT, "index.html"),
    `<!doctype html><meta charset="utf-8"><title>IPL 3D ground sign-off</title>
<style>body{font:14px system-ui;margin:16px;background:#fafaf7}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:16px}figure{margin:0}img{max-width:100%;height:auto;border-radius:12px}figcaption{font-weight:700;margin-top:4px}</style>
<h1>IPL 3D ground sign-off</h1><main>${rows.join("")}</main>`,
  );
  expect(fs.readdirSync(OUT).filter((f) => f.endsWith(".png"))).toHaveLength(venues.length);
});
