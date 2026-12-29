import { answers } from "./answers.js";
import { FIRST_PRESET, GPUS, PRESETS, QUESTIONS, RACE, raceCommand, summaryCommand } from "./content.js";
import { STAGES, formatSeconds, parseEstimate, renderRows } from "./output.js";
import { runCli } from "./wasi.js";

const $ = (id) => document.getElementById(id);
const nextFrame = () => new Promise(requestAnimationFrame);
const still = matchMedia("(prefers-reduced-motion: reduce)");

function addCells(row, count) {
  row.innerHTML = "<i></i>".repeat(count);
  return [...row.children];
}

function buildLane(name, count) {
  const lane = document.createElement("div");
  lane.className = "lane";
  lane.innerHTML = `<span>${name}</span><div class="cells"></div><span class="time"></span>`;
  return { lane, cells: addCells(lane.querySelector(".cells"), count), time: lane.querySelector(".time") };
}

function buttons(parent, names, pick) {
  parent.innerHTML = names.map((name) => `<button type="button">${name}</button>`).join("");
  [...parent.children].forEach((button, i) => (button.onclick = () => pick(i)));
}

function press(parent, index) {
  [...parent.children].forEach((button, i) => button.setAttribute("aria-pressed", i === index));
}

const RACE_CELLS = 60;
const SLOWDOWN = 200;
const raceLanes = RACE.map(({ name }) => buildLane(name, RACE_CELLS));
$("race").replaceChildren(...raceLanes.map(({ lane }) => lane));
let gpu = 0;
let race = 0;

function raceTimes() {
  return RACE.map((lane) => {
    const { stages } = parseEstimate(answers[raceCommand(GPUS[gpu], lane)]);
    return stages.find(({ name }) => name === lane.stage);
  });
}

function paintRace(times, now) {
  raceLanes.forEach(({ cells, time }, i) => {
    const done = now >= times[i].seconds;
    const reached = done ? RACE_CELLS : Math.floor((now / times[i].seconds) * RACE_CELLS);
    cells.forEach((cell, x) => (cell.className = x < reached ? RACE[i].color : x === reached ? "head" : ""));
    time.textContent = times[i].label;
    time.classList.toggle("done", done);
  });
}

function showRaceAtRest() {
  const times = raceTimes();
  const [, link, host] = times;
  paintRace(times, link.seconds);
  const percent = Math.round((link.seconds / host.seconds) * 100);
  $("race-say").textContent = `After ${link.label}, the GPU to GPU copy is done and the host copy is ${percent}% done.`;
}

async function playRace() {
  const me = ++race;
  const times = raceTimes();
  const [hbm, , host] = times;
  $("race-play").textContent = "replay";
  $("race-say").textContent = `1 GB on ${GPUS[gpu].toUpperCase()}, slowed down ${SLOWDOWN}×.`;
  const start = performance.now();
  for (let now = 0; now < host.seconds; now = (performance.now() - start) / 1000 / SLOWDOWN) {
    paintRace(times, now);
    await nextFrame();
    if (me !== race) return;
  }
  paintRace(times, host.seconds);
  $("race-say").textContent = `The host copy took ${Math.round(host.seconds / hbm.seconds)}× as long as the one inside HBM.`;
}

function pickGpu(index) {
  gpu = index;
  race++;
  document.querySelectorAll(".gpus").forEach((group) => press(group, index));
  $("rows").innerHTML = renderRows(answers[summaryCommand(GPUS[gpu])]);
  showRaceAtRest();
}

document.querySelectorAll(".gpus").forEach((group) => {
  buttons(group, GPUS.map((name) => name.toUpperCase()), (index) => {
    pickGpu(index);
    if (group.closest(".stage") && !still.matches) playRace();
  });
});
$("race-play").hidden = false;
$("race-play").onclick = playRace;
pickGpu(0);
if (!still.matches) playRace();

const DECADES = ["1 μs", "10 μs", "100 μs", "1 ms", "10 ms", "100 ms", "1 s"];
const PER_DECADE = 8;
const FASTEST = 1e-6;
const CLOSE = 3;
const guessCells = addCells($("guess-cells"), DECADES.length * PER_DECADE);
const range = $("guess-range");
range.max = guessCells.length - 1;
$("ticks").innerHTML = DECADES.map((tick) => `<span>${tick}</span>`).join("");
const secondsAt = (cell) => FASTEST * 10 ** ((cell + 0.5) / PER_DECADE);
const cellAt = (seconds) => Math.floor(Math.log10(seconds / FASTEST) * PER_DECADE);
let question = 0;
let checked = false;
let close = 0;

function paintGuess(answer = NaN) {
  const guess = Number(range.value);
  const [low, high] = [Math.min(guess, answer), Math.max(guess, answer)];
  guessCells.forEach((cell, x) => {
    cell.className = x === answer ? "answer" : x === guess ? "head" : x > low && x < high ? "between" : "";
  });
  range.setAttribute("aria-valuetext", formatSeconds(secondsAt(guess)));
}

function askQuestion() {
  checked = false;
  $("ask").textContent = QUESTIONS[question].ask;
  $("work").textContent = "";
  $("guess-check").textContent = "check";
  range.disabled = false;
  range.value = Math.floor(guessCells.length / 2);
  paintGuess();
  $("guess-say").textContent = "Drag to your guess, then check it.";
}

function describeGuess(guess, actual) {
  const off = Math.max(guess, actual) / Math.min(guess, actual);
  if (off <= CLOSE) return "Good guess.";
  return `Your guess is ${Number(off.toPrecision(off < 10 ? 1 : 2)).toLocaleString("en")}× too ${guess > actual ? "long" : "short"}.`;
}

function checkGuess() {
  checked = true;
  const { command, work, lesson } = QUESTIONS[question];
  const { total } = parseEstimate(answers[command]);
  const guess = secondsAt(Number(range.value));
  if (Math.max(guess / total.seconds, total.seconds / guess) <= CLOSE) close++;
  range.disabled = true;
  paintGuess(cellAt(total.seconds));
  const last = question === QUESTIONS.length - 1;
  const score = last ? ` You got ${close} of ${QUESTIONS.length} within ${CLOSE}×.` : "";
  $("guess-say").textContent = `napkin says ${total.label}. ${describeGuess(guess, total.seconds)}${score}`;
  $("work").textContent = `${work.join("\n")}\n\n${lesson}`;
  $("guess-check").textContent = last ? "start again" : "next";
}

range.oninput = () => {
  paintGuess();
  $("guess-say").textContent = `Your guess: ${formatSeconds(secondsAt(Number(range.value)))}`;
};
range.onkeydown = (event) => {
  if (event.key === "Enter") $("guess-check").click();
};
$("guess-check").onclick = () => {
  if (!checked) return checkGuess();
  question = (question + 1) % QUESTIONS.length;
  if (question === 0) close = 0;
  askQuestion();
};
$("guess-game").hidden = false;
askQuestion();

const STAGE_CELLS = 60;
let cli;
let latestRun = 0;

function loadCli() {
  cli ??= fetch("/napkin.wasm")
    .then((response) => {
      if (!response.ok) throw new Error(`status ${response.status}`);
      return response.arrayBuffer();
    })
    .then((bytes) => WebAssembly.compile(bytes))
    .catch((error) => {
      cli = undefined;
      throw error;
    });
  return cli;
}

async function answer(command) {
  if (Object.hasOwn(answers, command)) return { ok: true, text: answers[command] };
  try {
    return runCli(await loadCli(), command.split(" ").filter(Boolean));
  } catch (error) {
    return { ok: false, text: `The command-line tool did not load (${error.message}). Try again.` };
  }
}

function paintStages(estimate) {
  $("stages").hidden = !estimate;
  if (!estimate) return;
  const longest = Math.max(...estimate.stages.map(({ seconds }) => seconds));
  const lanes = estimate.stages.map(({ name, seconds, label }) => {
    const { lane, cells, time } = buildLane(name, STAGE_CELLS);
    const reached = seconds && Math.max(1, Math.round((seconds / longest) * STAGE_CELLS));
    cells.slice(0, reached).forEach((cell) => (cell.className = STAGES[name]));
    time.textContent = label;
    time.classList.toggle("done", seconds === longest);
    return lane;
  });
  $("stages").replaceChildren(...lanes);
}

async function runCommand() {
  const me = ++latestRun;
  const command = $("command").value.trim().replace(/\s+/g, " ").replace(/^(\$ )?napkin /, "");
  $("command").value = command;
  const preset = PRESETS.findIndex((example) => example.command === command);
  press($("presets"), preset);
  const { ok, text } = await answer(command);
  if (me !== latestRun) return;
  const estimate = ok ? parseEstimate(text) : undefined;
  $("cli-say").textContent = PRESETS[preset]?.say ?? (estimate ? `${estimate.total.label}, ${estimate.total.verdict}.` : "");
  paintStages(estimate);
  $("output").textContent = text;
  $("output").classList.toggle("failed", !ok);
}

buttons($("presets"), PRESETS.map(({ name }) => name), (index) => {
  $("command").value = PRESETS[index].command;
  runCommand();
});
$("cli").onsubmit = (event) => {
  event.preventDefault();
  runCommand();
};
$("command").onfocus = () => loadCli().catch(() => {});
$("command").onkeydown = (event) => {
  if (event.key !== "Enter" || event.isComposing) return;
  event.preventDefault();
  runCommand();
};
$("command").value = PRESETS[FIRST_PRESET].command;
runCommand();

document.querySelectorAll("[data-paint]").forEach((row) => {
  const cells = addCells(row, 24);
  let at = 0;
  for (const part of row.dataset.paint.split(" ")) {
    const [kind, count] = part.split(":");
    for (const end = at + Number(count); at < end; at++) cells[at].className = kind;
  }
});

const shortcuts = new Map();
document.querySelectorAll("nav [data-keys]").forEach((link) => {
  shortcuts.set(link.dataset.keys, link);
  link.insertAdjacentHTML("afterbegin", `<kbd aria-hidden="true">${link.dataset.keys}</kbd>`);
});
let lastKey = { key: "", at: 0 };
addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey || event.target.matches("textarea")) return;
  const recent = event.timeStamp - lastKey.at < 1000 ? lastKey.key : "";
  const link = shortcuts.get(recent + event.key);
  lastKey = { key: link ? "" : event.key, at: event.timeStamp };
  link?.click();
});
