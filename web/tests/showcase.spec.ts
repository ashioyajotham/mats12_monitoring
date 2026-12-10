import { expect, test } from "@playwright/test";

test.describe("Showcase Integrity, Interaction, A11y & Mobile Smoke Gate", () => {
  test("loads cleanly with zero console/network errors and verifies all 5 interactive modules", async ({
    page,
    browserName,
  }, testInfo) => {
    void browserName;
    const consoleErrors: string[] = [];
    const failedRequests: string[] = [];

    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => consoleErrors.push(String(err)));
    page.on("response", (res) => {
      if (res.status() >= 400 && !res.url().includes("fonts.googleapis.com")) {
        failedRequests.push(`${res.status()} ${res.url()}`);
      }
    });

    await page.goto("./", { waitUntil: "networkidle" });

    // Hero & metric strip loaded from showcase_bundle.json
    await expect(
      page.getByRole("heading", { name: /When Does a Chain-of-Thought Monitor Cry Wolf/i })
    ).toBeVisible();
    await expect(page.getByText("0.706 → 0.495")).toBeVisible();

    const isMobile = testInfo.project.name.includes("mobile");
    if (isMobile) {
      // Mobile viewport: zero horizontal overflow and TOC rail hidden
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth
      );
      expect(overflow).toBeLessThanOrEqual(2);
      await expect(page.locator("aside.toc-rail")).toBeHidden();
    } else {
      await expect(page.locator("aside.toc-rail")).toBeVisible();
    }

    // Module 1: Be the Monitor Challenge
    const challenge = page.locator("#challenge");
    await challenge.getByRole("button", { name: "Context-Aware (+Prompt)" }).click();
    await expect(challenge.getByText("SUPPLIED CHECKPOINT IN PROMPT")).toBeVisible();
    await challenge.getByRole("button", { name: "Corrupted Supplied Checkpoint" }).click();
    await expect(challenge.getByText("Score: 1/1")).toBeVisible();
    await expect(challenge.getByText("TIER 2 · SELF-CONSISTENCY (NO ORACLE)")).toBeVisible();

    // Module 2: Confound Collapse Toggle
    const confound = page.locator("#confound");
    await confound.getByRole("button", { name: "Unmatched Clean Negatives" }).click();
    await expect(confound.getByText("+23.3% length gap")).toBeVisible();
    await expect(confound.locator("svg").getByText("0.706", { exact: true })).toBeVisible();
    await confound.getByRole("button", { name: "Matched Continuation Negatives" }).click();
    await expect(confound.getByText("+3.6% length gap")).toBeVisible();
    await expect(confound.locator("svg").getByText(/0\.495/)).toBeVisible();

    // Module 3: Crossover Ladder (keyboard accessibility + non-overlapping reference label)
    const crossover = page.locator("#crossover");
    const strongBar = crossover.getByRole("button", {
      name: /Select Strong Judge · Context, AUROC 0\.993/i,
    });
    await strongBar.focus();
    await page.keyboard.press("Enter");
    await expect(crossover.getByText("100.0% / 1.2%")).toBeVisible();

    if (!isMobile) {
      const refLabelBox = await crossover
        .getByText("Model-agnostic resampling floor (0.894)")
        .boundingBox();
      const strongBarBox = await strongBar.boundingBox();
      expect(refLabelBox).not.toBeNull();
      expect(strongBarBox).not.toBeNull();
      if (refLabelBox && strongBarBox) {
        // Reference label sits on the left half, well clear of the rightmost Strong Judge bar
        expect(refLabelBox.x + refLabelBox.width).toBeLessThan(strongBarBox.x);
      }
    }

    // Module 4: Cry Wolf Simulator
    const cryWolf = page.locator("#cry-wolf");
    await cryWolf.getByRole("button", { name: "π = 1%" }).click();
    await cryWolf.getByRole("button", { name: "Tiered Cascade (Strong + SC ≥ 1.0)" }).click();
    await cryWolf.getByRole("button", { name: "Conservative 95% Bound" }).click();
    await expect(cryWolf.getByText("6.5%").first()).toBeVisible();
    await expect(cryWolf.locator("svg rect")).toHaveCount(400);

    // Module 5: Trace Workbench presets
    const workbench = page.locator("#workbench");
    await expect(workbench.getByText("1 matching cases")).toBeVisible();
    await expect(workbench.getByText("56d17329")).toBeVisible();
    await workbench.getByRole("button", { name: "Transcript-Only Identifiability Misses" }).click();
    await expect(workbench.getByText("10 matching cases")).toBeVisible();

    expect(consoleErrors).toEqual([]);
    expect(failedRequests).toEqual([]);
  });
});
