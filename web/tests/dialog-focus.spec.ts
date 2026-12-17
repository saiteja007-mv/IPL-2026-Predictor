import { expect, test } from "@playwright/test";

// A guest Save opens the sign-in dialog; focus must stay inside it however
// often Tab / Shift+Tab are pressed. Runs with the rest of the suite.
test("sign-in dialog traps focus and returns it to Save @readonly", async ({ page }) => {
  await page.goto("/");
  const save = page.getByRole("button", { name: "Save prediction" });
  await expect(save).toBeEnabled({ timeout: 60_000 });
  await save.click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();

  const inside = () =>
    page.evaluate(() => {
      const d = document.querySelector("[role=dialog]");
      return !!d && d.contains(document.activeElement);
    });
  expect(await inside()).toBe(true);
  for (const key of ["Tab", "Tab", "Tab", "Tab", "Shift+Tab", "Shift+Tab", "Shift+Tab", "Shift+Tab", "Tab"]) {
    await page.keyboard.press(key);
    expect(await inside(), `after ${key}`).toBe(true);
  }
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(save).toBeFocused();
});
