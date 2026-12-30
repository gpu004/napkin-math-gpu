import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { CACHED_COMMANDS, FIRST_PRESET, GPUS, PRESETS, RACE, raceCommand, summaryCommand } from "./src/content.js";
import { parseEstimate, renderRows } from "./src/output.js";
import { runCli } from "./src/wasi.js";

const TARGET = "wasm32-wasip1";
const site = fileURLToPath(new URL(".", import.meta.url));
const root = fileURLToPath(new URL("..", import.meta.url));
const dist = `${site}dist`;

try {
  execFileSync("cargo", ["build", "--release", "--locked", "-p", "napkin", "--target", TARGET, "--target-dir", "target"], {
    cwd: root,
    stdio: "inherit",
    env: {
      ...process.env,
      CARGO_PROFILE_RELEASE_OPT_LEVEL: "s",
      CARGO_PROFILE_RELEASE_LTO: "true",
      CARGO_PROFILE_RELEASE_STRIP: "true",
      CARGO_PROFILE_RELEASE_PANIC: "abort",
    },
  });
} catch {
  console.error(`The build needs Rust from rustup with the ${TARGET} target: rustup target add ${TARGET}. Homebrew's Rust has no such target.`);
  process.exit(1);
}

const wasm = readFileSync(`${root}target/${TARGET}/release/napkin.wasm`);
const cli = new WebAssembly.Module(wasm);
const answers = Object.fromEntries(
  CACHED_COMMANDS.map((command) => {
    const { ok, text } = runCli(cli, command.split(" "));
    if (!ok) throw new Error(`napkin ${command}\n${text}`);
    return [command, text];
  }),
);

const [hbm, , host] = RACE.map((lane) => {
  const output = answers[raceCommand(GPUS[0], lane)];
  return parseEstimate(output).stages.find(({ name }) => name === lane.stage);
});
const first = PRESETS[FIRST_PRESET].command;
const measured = answers[first].match(/napkin-bench (\d{4}-\d{2}-\d{2})/)[1];
const values = {
  hbm: hbm.label,
  host: host.label,
  ratio: Number((host.seconds / hbm.seconds).toPrecision(1)),
  rows: renderRows(answers[summaryCommand(GPUS[0])]),
  command: first,
  output: answers[first],
  date: new Date(measured).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }),
};

rmSync(dist, { recursive: true, force: true });
mkdirSync(dist);
cpSync(`${site}src`, dist, { recursive: true });
writeFileSync(`${dist}/napkin.wasm`, wasm);
cpSync(`${site}node_modules/posthog-js/dist/module.no-external.js`, `${dist}/posthog.js`);
writeFileSync(`${dist}/answers.js`, `export const answers = ${JSON.stringify(answers, null, 1)};\n`);
const page = readFileSync(`${site}src/index.html`, "utf8").replace(/\{\{(\w+)\}\}/g, (_, name) => {
  if (!(name in values)) throw new Error(`index.html asks for {{${name}}}, which build.mjs does not define`);
  return values[name];
});
writeFileSync(`${dist}/index.html`, page);
