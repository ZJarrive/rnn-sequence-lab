const { defineConfig } = require("@playwright/test");

const baseURL = "http://127.0.0.1:4186";
module.exports = defineConfig({
  testDir: "./tests",
  use: { baseURL, channel: process.env.PLAYWRIGHT_CHANNEL || undefined },
  webServer: {
    command: "python -m http.server 4186 --bind 127.0.0.1",
    url: baseURL,
    timeout: 15000,
  },
});
