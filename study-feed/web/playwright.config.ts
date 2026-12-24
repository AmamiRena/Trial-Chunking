import { defineConfig } from "@playwright/test";

const url = "http://127.0.0.1:8771"; // not the port of the app, which may be open
const data = "test-data/made up"; // never your own folder study-data

export default defineConfig({
  testDir: "e2e",
  workers: 1, // all tests use the same data
  use: {
    baseURL: url,
    actionTimeout: 5000,
    channel: "chrome", // the Chrome installed here: Playwright's own browser needs macOS 14
  },
  webServer: {
    command: `rm -rf "${data}" && exec ../.venv/bin/study-feed start --no-browser --port 8771 --data "${data}"`,
    env: { STUDY_FEED_TODAY: "2026-12-24" },
    url,
  },
});
