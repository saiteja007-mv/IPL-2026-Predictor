import { defineConfig } from "@playwright/test";

// Run against a production build with the API on :8000 (CI does exactly this):
//   NEXT_PUBLIC_API_URL=http://localhost:8000 \
//   NEXT_PUBLIC_SUPABASE_URL=http://localhost:54321 NEXT_PUBLIC_SUPABASE_ANON_KEY=test-anon-key \
//   npm run build && npm start
//   npx playwright test
// The Supabase values are fakes: the specs answer auth and /history calls with
// page.route, so no real project is ever contacted.
//
// venue-signoff.spec.ts writes screenshots into docs/ and stays manual:
//   npx playwright test tests/venue-signoff.spec.ts
export default defineConfig({
  testDir: "tests",
  testIgnore: ["**/venue-signoff.spec.ts"],
  outputDir: "test-results",
  timeout: 90_000,
  expect: { timeout: 30_000 },
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: process.env.BASE_URL ?? "http://localhost:3000",
    viewport: { width: 1280, height: 1000 },
    launchOptions: {
      args: ["--ignore-gpu-blocklist", "--enable-unsafe-swiftshader"],
    },
  },
});
