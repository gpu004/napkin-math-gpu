import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { QUESTIONS } from "./src/content.js";
import { formatSeconds, parseEstimate, parseTable } from "./src/output.js";
import { runCli } from "./src/wasi.js";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const cli = new WebAssembly.Module(read("dist/napkin.wasm"));
const run = (command) => runCli(cli, command.split(" "));

test("the browser build prints what the README's native examples print", () => {
  const examples = [...`${read("../README.md")}`.matchAll(/<!-- napkin example (.+) -->\n```text\n\$ .+\n([\s\S]*?)```/g)];
  assert.ok(examples.length > 5);
  for (const [, command, expected] of examples) assert.equal(run(command).text, expected, command);
});

test("a bad command reports the CLI's own error", () => {
  const { ok, text } = run("estimate --gpu h9000 --flops 1 --bytes 1");
  assert.equal(ok, false);
  assert.match(text, /h9000/);
});

test("the CLI's help reaches the page", () => {
  const { ok, text } = run("--help");
  assert.equal(ok, true);
  assert.match(text, /estimate/);
});

test("each question's arithmetic lands within 15% of the CLI", () => {
  for (const { ask, command, napkin, work } of QUESTIONS) {
    const { total } = parseEstimate(run(command).text);
    assert.ok(Math.abs(napkin / total.seconds - 1) < 0.15, `${ask} napkin ${napkin}, CLI ${total.seconds}`);
    assert.ok(work.some((line) => line.includes(formatWork(napkin))), `${ask} never reaches ${formatWork(napkin)}`);
  }
});

const formatWork = (seconds) => (seconds >= 1 ? `${seconds} s` : `${Number((seconds * 1e3).toPrecision(3))} ms`);

test("every stage and the total are read from an estimate", () => {
  const { stages, total } = parseEstimate(
    run("estimate --gpu h100 --flops 1T --bytes 1GB --h2d 1GB --h2d-copies 9 --d2h 1GB --g2g 1GB --host 1GB --launches 20 --copy-mode async").text,
  );
  assert.deepEqual(stages.map(({ name }) => name), ["compute", "memory", "host", "h2d", "d2h", "g2g", "launch"]);
  assert.match(stages[3].label, /^≥ /);
  assert.ok(total.seconds > stages[3].seconds);
});

test("a command without a total has no lanes", () => {
  assert.equal(parseEstimate(run("fit --gpu h100 --params 70B --bits 16").text), undefined);
});

test("the summary table keeps one latency and one throughput per row", () => {
  const rows = parseTable(run("summary --gpu h100").text);
  assert.ok(rows.length >= 8);
  for (const row of rows) assert.equal(row.length, 3, row.join());
});

test("guesses are shown with one digit and the right unit", () => {
  assert.equal(formatSeconds(1.15e-6), "1 μs");
  assert.equal(formatSeconds(4.2e-4), "400 μs");
  assert.equal(formatSeconds(8.7), "9 s");
});

test("every outbound link has a name to count it by", () => {
  const links = `${read("src/index.html")}`.match(/<a [^>]*href="(?:https?:|mailto:)[^>]*>/g);
  const names = links.map((link) => link.match(/data-link="([^"]+)"/)?.[1]);
  assert.ok(names.every(Boolean), links.join("\n"));
  assert.equal(new Set(names).size, names.length);
});
