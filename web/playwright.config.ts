import { defineConfig } from "@playwright/test";

// Not part of CI. Run against a production build:
//   npm run build && npm start   (and the API on :8000)
//   npx playwright test tests/venue-signoff.spec.ts
export default defineConfig({
  testDir: "tests",
  outputDir: "test-results",
  timeout: 300_000,
  reporter: "list",
  use: {
    baseURL: process.env.BASE_URL ?? "http://localhost:3000",
    viewport: { width: 1280, height: 1000 },
    launchOptions: {
      args: ["--ignore-gpu-blocklist", "--enable-unsafe-swiftshader"],
    },
  },
});
