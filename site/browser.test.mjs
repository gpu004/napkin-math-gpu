import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { extname } from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";
import { chromium } from "playwright-core";

const dist = fileURLToPath(new URL("dist", import.meta.url));
const source = readFileSync(`${dist}/visits.js`, "utf8");
const constant = (name) => source.match(new RegExp(`${name} = "([^"]+)"`))[1];
const SITE = `https://${constant("PRODUCTION_HOST")}`;
const DUMMY_TOKEN = "phc_dummy_token_for_tests";
const POLICY = readFileSync(`${dist}/_headers`, "utf8").match(/Content-Security-Policy: (.+)/)[1];
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".wasm": "application/wasm", ".woff2": "font/woff2" };
const SETTLE_MS = 4000;

const HIDE_AUTOMATION_FROM_BOT_FILTER = "--disable-blink-features=AutomationControlled";

let browser;
let humanAgent;
before(async () => {
  browser = await chromium.launch({ channel: "chrome", args: [HIDE_AUTOMATION_FROM_BOT_FILTER] });
  const page = await browser.newPage();
  humanAgent = (await page.evaluate(() => navigator.userAgent)).replace("Headless", "");
  await page.close();
});
after(() => browser.close());

function readEvents(request) {
  let body = request.postDataBuffer() ?? Buffer.alloc(0);
  if (body[0] === 0x1f && body[1] === 0x8b) body = gunzipSync(body);
  let text = body.toString();
  if (text.startsWith("data=")) text = Buffer.from(decodeURIComponent(text.slice(5)), "base64").toString();
  const payload = JSON.parse(text);
  return [payload.batch ?? payload].flat();
}

async function visit({ path = "/", origin = SITE, brokenPostHog = false } = {}) {
  const context = await browser.newContext({ reducedMotion: "reduce", userAgent: humanAgent });
  const events = [];
  const strays = [];
  const problems = [];
  const dialogs = [];
  let loaded = false;
  await context.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    if (url.origin === origin) {
      const file = url.pathname === "/" ? "/index.html" : url.pathname;
      if (file === "/posthog.js") {
        loaded = true;
        if (brokenPostHog) return route.abort();
      }
      if (!existsSync(dist + file)) return route.fulfill({ status: 404 });
      const body = file === "/visits.js" ? source.replace(constant("TOKEN"), DUMMY_TOKEN) : readFileSync(dist + file);
      return route.fulfill({ body, contentType: TYPES[extname(file)], headers: { "content-security-policy": POLICY } });
    }
    if (url.hostname.endsWith("posthog.com")) {
      if (url.pathname === "/e/" || url.pathname === "/i/v0/e/") events.push(...readEvents(route.request()));
      else strays.push(url.href);
      return route.fulfill({ json: {}, headers: { "access-control-allow-origin": "*" } });
    }
    return route.fulfill({ body: "elsewhere", contentType: "text/html" });
  });
  const page = await context.newPage();
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("dialog", (dialog) => {
    dialogs.push(dialog.message());
    dialog.accept();
  });
  await page.goto(origin + path);
  await page.locator("#guess-game").waitFor();
  return {
    context,
    page,
    strays,
    problems,
    dialogs,
    loaded: () => loaded,
    raw: () => JSON.stringify(events),
    async sent() {
      await new Promise((done) => setTimeout(done, SETTLE_MS));
      return events.map(({ event, properties }) => (event === "link_opened" ? `${event} ${properties.link}` : event));
    },
    events,
  };
}

test("one page view, even when moving between sections, and nothing else", async () => {
  const { page, sent, strays, problems, events, context } = await visit();
  await page.keyboard.type("gr");
  await page.locator("nav a", { hasText: "Numbers" }).click();
  assert.deepEqual(await sent(), ["$pageview"]);
  assert.deepEqual(strays, []);
  assert.deepEqual(problems, []);
  assert.equal(events[0].properties.token, DUMMY_TOKEN);
  assert.equal(events[0].properties.$host, new URL(SITE).host);
  await context.close();
});

for (const [how, open] of [
  ["a click", (page) => page.locator('nav [data-link="github"]').click()],
  ["a middle click", (page) => page.locator('nav [data-link="github"]').click({ button: "middle" })],
  ["Enter", (page) => page.locator('nav [data-link="github"]').press("Enter")],
  ["the gh shortcut", (page) => page.keyboard.type("gh")],
]) {
  test(`${how} on GitHub is counted once`, async () => {
    const { page, sent, context } = await visit();
    await page.waitForTimeout(SETTLE_MS);
    await open(page);
    assert.deepEqual(await sent(), ["$pageview", "link_opened github"]);
    await context.close();
  });
}

test("a right click opens nothing and is not counted", async () => {
  const { page, sent, context } = await visit();
  await page.locator('nav [data-link="github"]').click({ button: "right" });
  assert.deepEqual(await sent(), ["$pageview"]);
  await context.close();
});

test("commands and guesses are never sent", async () => {
  const { page, sent, raw, context } = await visit();
  await page.fill("#command", "estimate --gpu h100 --flops 123454321 --bytes 1GB");
  await page.press("#command", "Enter");
  await page.locator("#guess-check").click();
  assert.deepEqual(await sent(), ["$pageview"]);
  assert.ok(!raw().includes("123454321"));
  await context.close();
});

test("/?me stops counting this browser until /?me=off", async () => {
  const { page, sent, dialogs, loaded, context } = await visit({ path: "/?me&from=x#rules" });
  assert.equal(page.url(), `${SITE}/?from=x#rules`);
  await page.goto(`${SITE}/`);
  await page.locator('nav [data-link="github"]').click();
  assert.deepEqual(await sent(), []);
  assert.equal(loaded(), false);
  await page.goto(`${SITE}/?me=off`);
  assert.equal(page.url(), `${SITE}/`);
  assert.deepEqual(await sent(), ["$pageview"]);
  assert.deepEqual(dialogs, ["Visits from this browser are no longer counted.", "Visits from this browser are counted again."]);
  await context.close();
});

test("PostHog does not load outside production", async () => {
  const { sent, loaded, context } = await visit({ origin: "http://localhost:4320" });
  assert.deepEqual(await sent(), []);
  assert.equal(loaded(), false);
  await context.close();
});

test("the page works when PostHog is blocked", async () => {
  const { page, loaded, context } = await visit({ brokenPostHog: true });
  assert.equal(loaded(), true);
  await page.fill("#command", "gpus");
  await page.press("#command", "Enter");
  await page.locator("#output", { hasText: "B300" }).waitFor();
  await page.locator('nav [data-link="github"]').click();
  assert.equal(new URL(page.url()).host, "github.com");
  await context.close();
});
