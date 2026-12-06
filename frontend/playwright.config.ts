import { defineConfig } from "@playwright/test";

const baseURL = process.env.E2E_BASE_URL;
if (!baseURL || !process.env.E2E_INSTALLED_ROOT || !process.env.E2E_OWNER_PASSWORD) {
  throw new Error("run installed-wheel browser tests through npm run test:e2e");
}

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  // Keep parallel sign-ins within the app's two-slot Argon2 work budget.
  workers: 2,
  reporter: "list",
  use: {
    baseURL,
    headless: true,
    trace: "retain-on-failure",
  },
});
