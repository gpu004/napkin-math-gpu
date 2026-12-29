const SECONDS = { ns: 1e-9, "μs": 1e-6, ms: 1e-3, s: 1, min: 60, h: 3600 };

export const STAGES = {
  compute: "compute",
  memory: "memory",
  host: "host",
  h2d: "host",
  d2h: "host",
  g2g: "link",
  launch: "launch",
};

export function parseEstimate(text) {
  const stages = [];
  let total;
  for (const line of text.split("\n")) {
    const match = line.match(/^(\w+) +(≥ )?([\d.e-]+) (ns|μs|ms|s|min|h)(?= |$)(?: +(.*))?/);
    if (!match) continue;
    const [, name, bound = "", number, unit, rest] = match;
    const time = { name, seconds: number * SECONDS[unit], label: `${bound}${number} ${unit}` };
    if (name === "total") total = { ...time, verdict: rest };
    else if (name in STAGES) stages.push(time);
  }
  return total && { stages, total };
}

export function parseTable(markdown) {
  return markdown
    .split("\n")
    .filter((line) => line.startsWith("| "))
    .map((line) => line.slice(2, -1).split("|").map((cell) => cell.trim()))
    .filter((cells) => !cells[0].startsWith("---"))
    .slice(1);
}

export function resourceOf(operation) {
  if (operation.startsWith("HBM")) return "memory";
  if (operation.startsWith("Host")) return "host";
  if (operation.startsWith("GPU") || operation.startsWith("AllReduce")) return "link";
  if (operation.includes("GEMM")) return "compute";
  return "launch";
}

export function renderRows(markdown) {
  return parseTable(markdown)
    .map(([name, ...cells]) => {
      const values = cells.map((cell) => `<td>${cell.replace(/ ‡$/, '<span class="varies">‡</span>')}</td>`).join("");
      return `<tr><th scope="row"><i class="swatch ${resourceOf(name)}"></i>${name}</th>${values}</tr>`;
    })
    .join("");
}

export function formatSeconds(seconds) {
  const [unit, scale] = Object.entries({ s: 1, ms: 1e-3, "μs": 1e-6 }).find(([, size]) => seconds >= size * 0.9995) ?? ["ns", 1e-9];
  return `${Number((seconds / scale).toPrecision(1))} ${unit}`;
}
