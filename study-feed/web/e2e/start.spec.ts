import { expect, test, type Page } from "@playwright/test";

const PDF = { name: "Credit Risk.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.7 made up") };
let elsewhere: string[];
let errors: string[];

test.beforeEach(async ({ page, request, baseURL }) => {
  for (const { goal } of await (await request.get("/v1/goals")).json()) await request.delete(`/v1/goals/${goal.id}`);
  elsewhere = [];
  errors = [];
  page.on("request", (sent) => {
    if (!sent.url().startsWith(baseURL!)) elsewhere.push(sent.url());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    // the browser reports each refusal of the server, and the tests cause some on purpose
    if (message.type() === "error" && !/status of (409|422)/.test(message.text())) errors.push(message.text());
  });
  await page.goto("/");
});

test.afterEach(() => {
  expect(elsewhere).toEqual([]); // nothing comes from the internet
  expect(errors).toEqual([]);
});

const button = (page: Page, name: string | RegExp) => page.getByRole("button", { name });
const title = (page: Page, name: string) => expect(page.getByRole("heading", { level: 1, name })).toBeVisible();

for (const [click, name] of [
  ["SOA P", "SOA Exam P, Probability"],
  ["SOA FM", "SOA Exam FM, Financial Mathematics"],
  ["SOA INV 101", "SOA INV 101, Portfolio Management"],
  ["CPA", "Uniform CPA Examination (United States)"],
  ["CFA", "CFA"],
]) {
  test(`one click on ${click} makes a goal`, async ({ page }) => {
    await expect(page).toHaveTitle("Study Feed");
    await page.getByRole("button", { name: click, exact: true }).click();
    await title(page, name);
    await page.getByRole("link", { name: "← Study Feed" }).click();
    await expect(page.getByRole("link", { name, exact: true })).toBeVisible();
  });
}

test("INV 101 shows its sittings and its reading list", async ({ page }) => {
  await button(page, "SOA INV 101").click();
  await expect(page.getByText("35 required and 6 background readings")).toBeVisible();
  for (const topic of ["Asset Classes", "Portfolio Construction, Management, and Assessment", "Credit Risk Management"])
    await page.locator("summary", { hasText: topic }).click();
  await expect(page.locator("details li")).toHaveCount(41);
  await expect(page.locator("details li .tag")).toHaveCount(6);
  await expect(page.getByRole("heading", { name: "Outcomes 3a, 3b" })).toBeVisible();

  await button(page, "19 March 2027").click();
  await expect(page.getByText("19 March 2027 · 85 days left")).toBeVisible();
  await page.getByLabel("I am registered").click();
  await expect(page.getByLabel("I am registered")).toBeChecked();
  await page.reload();
  await expect(page.getByLabel("I am registered")).toBeChecked();
  await button(page, "30 July 2027").click(); // a tick for one sitting says nothing about another
  await expect(page.getByLabel("I am registered")).not.toBeChecked();

  await page.getByLabel("Your own date").fill("2027-07-31");
  await button(page, "Use it").click();
  await expect(page.getByText("31 July 2027 · 219 days left · your own date")).toBeVisible();
  await button(page, "No date").click();
  await expect(page.getByText("None yet.")).toBeVisible();
});

test("a second goal for the same exam is only made on purpose", async ({ page }) => {
  await button(page, "SOA FM").click();
  await title(page, "SOA Exam FM, Financial Mathematics");
  await page.goto("/");
  await button(page, "SOA FM").click();
  await expect(page.getByRole("link", { name: "Open SOA Exam FM, Financial Mathematics" })).toBeVisible();
  await button(page, "Add another").click();
  await title(page, "SOA Exam FM, Financial Mathematics");
  await page.goto("/");
  await expect(page.locator(".goals li")).toHaveCount(2);
});

test("AUD offers only the periods of the core sections, and a closed sitting can be chosen", async ({ page }) => {
  await button(page, "CPA").click();
  await expect(page.getByText("The official dates depend on the section.")).toBeVisible();
  await button(page, /^AUD/).click();
  await expect(page.locator(".sittings button")).toHaveText([
    /^1 January.*30 June 2027$/,
    /^12 July.*30 September 2027$/,
    /^1 October.*15 December 2027$/,
  ]);
  await page.goto("/");
  await button(page, "SOA P").click();
  await expect(page.getByText("registration has ended")).toBeVisible();
  await button(page, /^14\D+25 January 2027$/).click();
  await expect(page.getByText("14 January 2027 · 21 days left")).toBeVisible();
});

test("another edition of CFA Level I lists seven changed topics first", async ({ page }) => {
  await button(page, "CFA").click();
  await expect(page.getByText("Only an example, from CFA Level I 2027.")).toBeVisible();
  const [y2026, y2027] = [button(page, /^CFA Level I\s*2026$/), button(page, /^CFA Level I\s*2027$/)];
  await y2026.click();
  await expect(y2026).toHaveAttribute("aria-pressed", "true");
  await y2027.click();
  await expect(page.getByText("changes 7 topics. Nothing is changed yet.")).toBeVisible();
  await expect(page.locator(".ask tbody tr")).toHaveCount(7);
  await button(page, "Keep CFA Level I, 2026").click();
  await expect(y2026).toHaveAttribute("aria-pressed", "true");
  await y2027.click();
  await button(page, "Change to CFA Level I, 2027").click();
  await expect(y2027).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".ask")).toHaveCount(0);
});

test("another exam needs its name only, and its facts can follow", async ({ page }) => {
  await page.getByRole("link", { name: "Other exam" }).click();
  await page.getByLabel("Name of the exam").fill("CPA Canada");
  await button(page, "Add this exam").click();
  await title(page, "CPA Canada");

  await page.getByRole("link", { name: "Add or change facts" }).click();
  await page.getByLabel("Date", { exact: true }).fill("2027-05-26");
  await page.getByLabel("Last day to register").fill("2027-05-27");
  await button(page, "Add a topic").click();
  await page.getByLabel("Topic 1", { exact: true }).fill("Taxation");
  await page.getByLabel("Lowest share of topic 1").fill("40");
  await button(page, "Save").click();
  await expect(page.getByText("is not before the first day")).toBeVisible();
  await page.getByLabel("Last day to register").fill("2027-04-01");
  await button(page, "Save").click();
  await expect(page.getByText("26 May 2027 · 153 days left")).toBeVisible();
  await expect(page.getByText("register until 1 April 2027")).toBeVisible();
  await expect(page.getByText("Is a topic missing?")).toBeVisible();

  await page.getByRole("link", { name: "Look at the topics" }).click();
  await button(page, "Add a topic").click();
  await page.getByLabel("Topic 2", { exact: true }).fill("Audit");
  await page.getByLabel("Lowest share of topic 2").fill("60");
  await button(page, "Save").click();
  await expect(page.getByText("Audit")).toBeVisible();
  await expect(page.getByText("Is a topic missing?")).toHaveCount(0);
});

test("the same book opens its goal again, and what isn't a book is refused", async ({ page }) => {
  const upload = page.getByLabel("Upload PDF, HTML or EPUB");
  await upload.setInputFiles({ ...PDF, buffer: Buffer.from("no book") });
  await expect(page.getByRole("alert")).toContainText("is empty or damaged, or no PDF in spite of its name");
  await upload.setInputFiles(PDF);
  await title(page, "Credit Risk");
  const address = page.url();
  await page.goto("/");
  await upload.setInputFiles(PDF);
  await title(page, "Credit Risk");
  expect(page.url()).toBe(address);
});

test("a topic needs one sentence, and keeps what you fill in", async ({ page }) => {
  await page.getByLabel("What do you want to be able to do?").fill("Explain duration in three minutes.");
  await button(page, "Start").click();
  await title(page, "Explain duration in three minutes.");
  await expect(page.getByText("but no lessons")).toBeVisible();

  await page.getByLabel("A sign of success").fill("It takes three minutes");
  await page.getByLabel("A sign of success").press("Enter");
  await button(page, "Try it now").click();
  await page.getByRole("checkbox", { name: "It takes three minutes" }).check();
  await button(page, "Save this try").click();
  await expect(page.getByText("seen: It takes three minutes")).toBeVisible();

  for (const task of ["Read the chapter", "Explain it to a friend"]) {
    await button(page, "Add a step").click();
    await page.getByLabel("What do you do?").fill(task);
    await page.getByLabel("It's done when").fill("I can say it back");
    await button(page, "Save step").click();
  }
  await expect(page.getByText("40 minutes left")).toBeVisible();
  await button(page, "Move up: Explain it to a friend").click();
  await expect(page.locator("ol li").first()).toContainText("Explain it to a friend");
  await page.getByRole("checkbox", { name: /Explain it to a friend/ }).click();
  await expect(page.getByText("20 minutes left")).toBeVisible();

  await page.getByLabel("Address of the link").fill("javascript:alert(1)");
  await page.getByRole("button", { name: "Add", exact: true }).last().click();
  await expect(page.getByRole("alert")).toContainText("should be a web address");
  await expect(page.getByRole("alert")).toBeInViewport(); // though the field is far down
  await page.getByLabel("Address of the link").fill("https://example.org/talk");
  await page.getByRole("button", { name: "Add", exact: true }).last().click();
  await expect(page.getByRole("link", { name: "https://example.org/talk" })).toBeVisible();

  await page.getByLabel("Your notes").fill("Bonds first.");
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  await page.getByLabel("Add a PDF, HTML or EPUB file").setInputFiles(PDF);
  await expect(page.getByText("Credit Risk.pdf")).toBeVisible();
  await expect(page.getByText("but no lessons")).toHaveCount(0);

  await page.reload();
  await expect(page.getByLabel("Your notes")).toHaveValue("Bonds first.");
  await expect(page.locator("ol li").first()).toContainText("done on");
});

test("notes that another window changed aren't overwritten, and yours aren't lost", async ({ page, context }) => {
  await page.getByLabel("What do you want to be able to do?").fill("Talk");
  await button(page, "Start").click();
  await title(page, "Talk");
  const second = await context.newPage();
  await second.goto(page.url());
  await second.getByLabel("Your notes").fill("from the second");
  await expect(second.getByText("Saved", { exact: true })).toBeVisible();

  await page.getByLabel("Your notes").fill("from the first");
  await expect(page.getByText("These notes aren't saved.")).toBeVisible();
  await expect(page.getByLabel("Your notes")).toHaveValue("from the first");
  await page.getByText("What is stored").click();
  await expect(page.getByText("from the second")).toBeVisible();
  await button(page, "Save mine").click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByLabel("Your notes")).toHaveValue("from the first");
});

test("rename, archive, bring back and delete", async ({ page }) => {
  await page.getByLabel("Upload PDF, HTML or EPUB").setInputFiles(PDF);
  await button(page, "Rename").click();
  await page.getByLabel("Name of this goal").fill("My book");
  await button(page, "Save name").click();
  await title(page, "My book");
  await button(page, "Archive").click();
  await page.goto("/");
  await page.getByText("Archive (1)").click();
  await page.getByRole("link", { name: "My book" }).click();
  await button(page, "Bring it back").click();
  await expect(page.getByText("in the archive")).toHaveCount(0);

  await button(page, "Delete …").click();
  await expect(page.getByText("the app's copy of “Credit Risk.pdf” (1 KB)")).toBeVisible();
  await button(page, "Keep it").click();
  await title(page, "My book");
  await button(page, "Delete …").click();
  await button(page, "Delete for good").click();
  await title(page, "Study Feed");
  await expect(page.locator(".goals")).toHaveCount(0);
});
