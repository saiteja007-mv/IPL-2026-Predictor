import { expect, test, type Page, type Route } from "@playwright/test";

// End-to-end checks against a production build and the real API on :8000.
// Supabase auth and /history* are answered with page.route (the app is built
// with a fake NEXT_PUBLIC_SUPABASE_URL). /predict, /squads, /venues and
// /points-table use the real API.
//
// Tests tagged @readonly never write anything, so a smoke run can use
// `--grep @readonly` against production.

const API_ORIGIN = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const OSM = "© OpenStreetMap contributors";
const SIGN_IN_TO_SAVE = "Sign in to save predictions.";
const STALE = "Can't reach the prediction server. Showing the last result.";

function cors(route: Route) {
  const origin = route.request().headers()["origin"] ?? "*";
  return {
    "access-control-allow-origin": origin,
    "access-control-allow-headers": "*",
    "access-control-allow-methods": "GET, POST, DELETE, OPTIONS",
  };
}

type SavedRow = Record<string, unknown>;

/** Answers Supabase auth and the /history endpoints; returns the saved rows. */
async function mockBackend(page: Page): Promise<SavedRow[]> {
  const saved: SavedRow[] = [];

  await page.route("**/auth/v1/**", async (route) => {
    const url = route.request().url();
    const headers = cors(route);
    if (route.request().method() === "OPTIONS") {
      return route.fulfill({ status: 204, headers });
    }
    if (url.includes("/token")) {
      return route.fulfill({
        status: 200,
        headers,
        contentType: "application/json",
        body: JSON.stringify({
          access_token: "test-token",
          token_type: "bearer",
          expires_in: 3600,
          expires_at: Math.floor(Date.now() / 1000) + 3600,
          refresh_token: "test-refresh",
          user: {
            id: "00000000-0000-4000-8000-000000000001",
            aud: "authenticated",
            role: "authenticated",
            email: "fan@example.com",
            app_metadata: {},
            user_metadata: { display_name: "Test Fan" },
            created_at: "2026-01-01T00:00:00Z",
          },
        }),
      });
    }
    return route.fulfill({ status: 204, headers });
  });

  // Only the API origin: web-origin /history requests (page, RSC fetches) go through.
  await page.route(`${API_ORIGIN}/history**`, async (route) => {
    const req = route.request();
    const headers = cors(route);
    if (req.method() === "OPTIONS") {
      return route.fulfill({ status: 204, headers });
    }
    if (req.method() === "POST") {
      const body = req.postDataJSON() as SavedRow;
      saved.push({
        id: saved.length + 1,
        created_at: "2026-05-01T10:00:00Z",
        venue: "Wankhede Stadium",
        outcome: null,
        ...body,
      });
      return route.fulfill({
        status: 201,
        headers,
        contentType: "application/json",
        body: JSON.stringify({ id: saved.length }),
      });
    }
    return route.fulfill({
      status: 200,
      headers,
      contentType: "application/json",
      body: JSON.stringify(saved),
    });
  });

  return saved;
}

async function openMatch(page: Page) {
  await page.goto("/");
  await expect(page.getByTestId("score-team1")).toHaveText(/\d+%/);
}

async function pickTeams(page: Page, team1: string, team2: string) {
  // Set team 1 first; picking a team that is already team 2 swaps them.
  await page.getByLabel("Team 1").selectOption(team1);
  await page.getByLabel("Team 2").selectOption(team2);
  await expect(page.getByLabel("Team 1")).toHaveValue(team1);
  await expect(page.getByLabel("Team 2")).toHaveValue(team2);
}

const tile = (page: Page, name: string) =>
  page.locator(`[data-player-tile="${name}"]`).getByRole("button").first();

const OVERSEAS = '[data-player-tile]:has([title="Overseas player"])';
const INDIAN = '[data-player-tile]:not(:has([title="Overseas player"]))';

/** First player tile name in a region, found from the rendered page. */
async function firstTile(page: Page, region: string, selector: string) {
  const name = await page
    .getByRole("region", { name: region })
    .locator(selector)
    .first()
    .getAttribute("data-player-tile");
  expect(name, `a player matching ${selector} in ${region}`).toBeTruthy();
  return name!;
}

test("picking RCB v KKR changes the win chance @readonly", async ({ page }) => {
  await openMatch(page);
  const first = await page.getByTestId("score-team1").innerText();

  const predicted = page.waitForResponse(
    (r) =>
      r.url().endsWith("/predict") &&
      r.request().method() === "POST" &&
      r.request().postData()?.includes('"team1":"RCB"') === true &&
      r.request().postData()?.includes('"team2":"KKR"') === true,
  );
  await pickTeams(page, "RCB", "KKR");
  const res = (await (await predicted).json()) as { t1_prob: number };
  const shown = `${Math.round(res.t1_prob * 100)}%`;

  await expect(page.getByTestId("score-team1")).toHaveText(shown);
  await expect(page.getByTestId("score-team2")).toHaveText(
    `${100 - Math.round(res.t1_prob * 100)}%`,
  );
  expect(shown, "RCB v KKR should differ from MI v CSK").not.toBe(first);
});

test("swapping a card moves the player into the XI @readonly", async ({ page }) => {
  await openMatch(page);
  await pickTeams(page, "RCB", "KKR");

  const xi = page.getByRole("region", { name: "RCB Playing XI" });
  const out = await firstTile(page, "RCB Playing XI", INDIAN);
  const incoming = await firstTile(page, "RCB Bench", INDIAN);

  await tile(page, out).click();
  await expect(tile(page, out)).toHaveAttribute("aria-pressed", "true");
  await tile(page, incoming).click();

  await expect(page.getByText(`Swapped ${out} out for ${incoming}.`)).toBeVisible();
  await expect(xi.locator(`[data-player-tile="${incoming}"]`)).toBeVisible();
  await expect(xi.locator(`[data-player-tile="${out}"]`)).toHaveCount(0);
});

test("a 5th overseas player is refused @readonly", async ({ page }) => {
  await openMatch(page);
  await pickTeams(page, "RCB", "KKR");

  // Fill the XI with overseas players until it has four, then try a fifth.
  const xiRegion = page.getByRole("region", { name: "RCB Playing XI" });
  for (let n = await xiRegion.locator(OVERSEAS).count(); n < 4; n++) {
    const out = await firstTile(page, "RCB Playing XI", INDIAN);
    const incoming = await firstTile(page, "RCB Bench", OVERSEAS);
    await tile(page, out).click();
    await tile(page, incoming).click();
    await expect(xiRegion.locator(OVERSEAS)).toHaveCount(n + 1);
  }
  const out = await firstTile(page, "RCB Playing XI", INDIAN);
  const fifth = await firstTile(page, "RCB Bench", OVERSEAS);
  await tile(page, out).click();
  await tile(page, fifth).click();

  await expect(page.getByText("already has 4 overseas players")).toBeVisible();
  await expect(
    page
      .getByRole("region", { name: "RCB Playing XI" })
      .locator(`[data-player-tile="${fifth}"]`),
  ).toHaveCount(0);
});

test("changing the venue to Eden moves aria-pressed @readonly", async ({ page }) => {
  await openMatch(page);
  const venues = page.getByRole("group", { name: "Venue" });
  const wankhede = venues.getByRole("button", { name: "Wankhede Stadium" });
  const eden = venues.getByRole("button", { name: "Eden Gardens" });

  await expect(wankhede).toHaveAttribute("aria-pressed", "true");
  await expect(eden).toHaveAttribute("aria-pressed", "false");
  await eden.click();
  await expect(eden).toHaveAttribute("aria-pressed", "true");
  await expect(wankhede).toHaveAttribute("aria-pressed", "false");
});

test("the 3D ground draws nothing while idle and again after a venue change @readonly", async ({
  page,
}) => {
  await page.addInitScript(() => {
    window.localStorage.removeItem("ground3d");
    // Count GL draw calls: a canvas that renders every frame makes thousands in a few seconds.
    const w = window as unknown as { __draws: number };
    w.__draws = 0;
    for (const name of ["drawElements", "drawArrays", "drawElementsInstanced", "drawArraysInstanced"]) {
      const proto = WebGL2RenderingContext.prototype as unknown as Record<string, (...a: unknown[]) => unknown>;
      const orig = proto[name];
      proto[name] = function (this: unknown, ...args: unknown[]) {
        w.__draws += 1;
        return orig.apply(this, args);
      };
    }
  });
  await openMatch(page);
  const ground = page.locator("[data-ground3d]");
  await expect(ground).toBeVisible({ timeout: 60_000 });
  await expect(ground).toHaveAttribute("data-flying", "false");

  const draws = () => page.evaluate(() => (window as unknown as { __draws: number }).__draws);
  await page.waitForTimeout(1500); // let the ball and orbit damping settle
  const before = await draws();
  await page.waitForTimeout(2000);
  expect((await draws()) - before).toBeLessThan(5);

  await page.getByRole("group", { name: "Venue" }).getByRole("button", { name: "Eden Gardens" }).click();
  await expect(ground).toHaveAttribute("data-venue", "eden", { timeout: 30_000 });
  await expect(ground).toHaveAttribute("data-flying", "false", { timeout: 30_000 });
  expect(await draws()).toBeGreaterThan(before + 20); // the flight did draw
});

test("the OpenStreetMap credit shows in 3D mode and with 3D off @readonly", async ({
  page,
}) => {
  await page.addInitScript(() => window.localStorage.removeItem("ground3d"));
  await openMatch(page);

  await expect(page.locator("[data-ground3d]")).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(OSM)).toBeVisible();

  await page.getByRole("button", { name: "3D on" }).click();
  await expect(page.getByRole("button", { name: "3D off" })).toBeVisible();
  await expect(page.locator("[data-ground3d]")).toHaveCount(0);
  await expect(page.getByText(OSM)).toBeVisible();
});

test("a guest Save asks to sign in @readonly", async ({ page }) => {
  await openMatch(page);
  const save = page.getByRole("button", { name: "Save prediction" });
  await expect(save).toBeEnabled();
  await save.click();
  await expect(page.getByRole("dialog")).toContainText(SIGN_IN_TO_SAVE);
});

test("a signed-in Save shows Saved and History lists the row", async ({ page }) => {
  await mockBackend(page);
  await openMatch(page);

  const save = page.getByRole("button", { name: "Save prediction" });
  await expect(save).toBeEnabled();
  await save.click();

  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText(SIGN_IN_TO_SAVE);
  await dialog.getByLabel("Email").fill("fan@example.com");
  await dialog.getByLabel("Password").fill("not-a-real-password");
  await dialog.getByRole("button", { name: "Sign in" }).last().click();
  await expect(dialog).toBeHidden();
  await expect(page.getByText("Signed in as")).toBeVisible();

  await expect(save).toBeEnabled();
  await save.click();
  await expect(page.getByRole("button", { name: "Saved" })).toBeVisible();

  await page.getByRole("link", { name: "History" }).click();
  await expect(page.getByRole("heading", { name: "History" })).toBeVisible();
  await expect(page.getByText("MI vs CSK")).toBeVisible();
  await expect(page.getByText("Not played yet")).toBeVisible();
});

test("an unreachable prediction server shows the stale banner and keeps controls enabled @readonly", async ({
  page,
}) => {
  await openMatch(page);
  await page.route("**/predict", (route) => route.abort());

  // Same matchup: the last result stays on screen, flagged.
  await page
    .getByRole("group", { name: "Venue" })
    .getByRole("button", { name: "Eden Gardens" })
    .click();
  await expect(page.getByText(STALE)).toBeVisible();
  await expect(page.getByTestId("score-team1")).toHaveText(/\d+%/);

  // Different matchup: the old number must not show under the new teams.
  await page.getByRole("button", { name: "Swap teams" }).click();
  await expect(page.getByText(STALE)).toHaveCount(0);
  await expect(page.getByText("Can't reach the prediction server.")).toBeVisible();
  await expect(page.getByTestId("score-team1")).toHaveText("–");

  await expect(page.getByLabel("Team 1")).toBeEnabled();
  await expect(page.getByLabel("Team 2")).toBeEnabled();
  await expect(page.getByRole("button", { name: "Swap teams" })).toBeEnabled();
  await expect(
    page.getByRole("group", { name: "Venue" }).getByRole("button", { name: "Eden Gardens" }),
  ).toBeEnabled();
});
