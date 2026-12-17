import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

// WCAG 2.2 AA scan of every page with axe, plus a keyboard-only swap.
// Runs against a production build with the API on :8000.

const TAGS = ["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"];

async function scan(page: Page) {
  const { violations } = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  expect(
    violations.map((v) => ({
      id: v.id,
      impact: v.impact,
      nodes: v.nodes.map((n) => n.target.join(" ")),
    })),
  ).toEqual([]);
}

test("/ has no axe violations @readonly", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("score-team1")).toHaveText(/\d+%/);
  await expect(page.locator("[data-ground3d]")).toBeVisible({ timeout: 60_000 });
  await scan(page);
});

test("/ with 3D off has no axe violations @readonly", async ({ page }) => {
  await page.addInitScript(() => window.localStorage.setItem("ground3d", "off"));
  await page.goto("/");
  await expect(page.getByTestId("score-team1")).toHaveText(/\d+%/);
  await scan(page);
});

test("/history has no axe violations @readonly", async ({ page }) => {
  await page.goto("/history");
  await expect(page.getByText("Sign in to see your saved predictions.")).toBeVisible();
  await scan(page);
});

test("/points-table has no axe violations @readonly", async ({ page }) => {
  await page.goto("/points-table");
  await expect(page.getByRole("table")).toBeVisible();
  await scan(page);
});

test("the sign-in dialog has no axe violations @readonly", async ({ page }) => {
  await page.goto("/history");
  await page.getByRole("button", { name: "Sign in" }).first().click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await scan(page);
});

test("the swap flow works with the keyboard alone @readonly", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("score-team1")).toHaveText(/\d+%/);

  const card = (name: string) =>
    page.locator(`[data-player-tile="${name}"]`).getByRole("button").first();
  const xi = page.getByRole("region", { name: "MI Playing XI" });
  const out = (await xi
    .locator('[data-player-tile]:not(:has([title="Overseas player"]))')
    .first()
    .getAttribute("data-player-tile"))!;
  const bench = page.getByRole("region", { name: "MI Bench" });
  // An Indian bench player, so the 4-overseas rule cannot refuse the swap.
  const incoming = (await bench
    .locator('[data-player-tile]:not(:has([title="Overseas player"]))')
    .first()
    .getAttribute("data-player-tile"))!;

  // Tab into the page from the top until the XI card has focus; no pointer at all.
  await page.keyboard.press("Tab");
  for (let i = 0; i < 80; i++) {
    if (await card(out).evaluate((el) => el === document.activeElement)) break;
    await page.keyboard.press("Tab");
  }
  await expect(card(out)).toBeFocused();
  expect(await card(out).evaluate((el) => el.matches(":focus-visible"))).toBe(true);
  await page.keyboard.press("Enter");
  await expect(card(out)).toHaveAttribute("aria-pressed", "true");

  for (let i = 0; i < 80; i++) {
    if (await card(incoming).evaluate((el) => el === document.activeElement)) break;
    await page.keyboard.press("Tab");
  }
  await expect(card(incoming)).toBeFocused();
  await page.keyboard.press("Enter");

  await expect(page.getByText(`Swapped ${out} out for ${incoming}.`)).toBeVisible();
  await expect(xi.locator(`[data-player-tile="${incoming}"]`)).toBeVisible();
});
