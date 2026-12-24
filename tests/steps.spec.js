const { test, expect } = require("@playwright/test");
const report = require("../results.json");

test.beforeEach(async ({ page }) => {
  await page.route("https://fonts.googleapis.com/**", (route) => route.abort());
  await page.goto("/");
  await expect(page.locator("#results")).toBeVisible();
});

test("each pattern and step displays the exported model values", async ({
  page,
}) => {
  const sample = page.locator("#sample");
  const step = page.locator("#step");
  const options = await sample.locator("option").allTextContents();
  expect(new Set(options).size).toBe(6);
  await expect(step.locator("option")).toHaveCount(report.test_steps);
  for (const [i, data] of report.examples.entries()) {
    await sample.selectOption(String(i));
    for (let t = 0; t < report.test_steps; t++) {
      await step.selectOption(String(t + 1));
      const values = await page.locator("#example").evaluate((example) => {
        const read = (selector) =>
          Array.from(
            example.querySelectorAll(selector),
            (el) => el.textContent,
          );
        return {
          tokens: read(".token.selected"),
          probabilities: read(".probability b"),
          row: read(".selected .row-number"),
          hidden: read(".selected .cell"),
        };
      });
      expect(values, `pattern ${i}, step ${t + 1}`).toEqual({
        tokens: [data.tokens[t], data.target[t], data.prediction[t]].map(
          String,
        ),
        probabilities: data.probabilities[t].map(
          (p) => (100 * p).toFixed(1) + "%",
        ),
        row: [String(t + 1)],
        hidden: data.hidden[t].map((value) => value.toFixed(2)),
      });
    }
  }
});

test("opposite directions can be compared at the same step on a phone", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 700 });
  const step = page.locator("#step");
  const sample = page.locator("#sample");
  const scores = page.locator(".probability b");
  const details = page.locator("#step-details");
  await expect(step).toHaveValue("2");
  await step.selectOption("1");
  const first = await scores.allTextContents();
  await sample.selectOption("1");
  await expect(step).toHaveValue("1");
  await expect(scores).toHaveText(first);
  await expect(details).toContainText("不计分");
  await step.selectOption("2");
  await expect(details).not.toContainText("不计分");
  const second = await scores.allTextContents();
  await sample.selectOption("0");
  await expect(step).toHaveValue("2");
  expect(await scores.allTextContents()).not.toEqual(second);
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(320);
});
