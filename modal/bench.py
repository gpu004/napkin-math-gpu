"""Launch napkin-bench on Modal GPUs.

Usage:
    modal run modal/bench.py --gpu h100
    modal run modal/bench.py --gpu a100 --quick

    modal run modal/bench.py --gpu h100 --repeat 3

    modal run modal/bench.py --gpu h100 --ab main

Full runs write profiles/<gpu>.measured.json. Quick runs print to stdout only.
Full --merge-shapes runs preserve scalar profile data and write target/modal/<gpu>.run.json.
--repeat N starts N full runs at once, one per container (max_inputs=1, or Modal
may feed every run to one container and so one machine), and writes each to
profiles/repeats/<gpu>/ with the host it ran on; the canonical profile is left
alone.

Every run records the commit it was built from as `harness_commit`. A run that
writes a profile refuses to request a GPU while this launcher or a file it
copies into the image differs from that commit. A --quick run then records
"not recorded".

--ab REF shows which metrics a harness change moved. It builds the harness of
the commit REF (base) and of this checkout (head) into one image and runs them
as base, head, head, base in one container, so both use the same GPUs and a
steady drift adds the same to both. --ab-rounds N repeats those four runs N
times (default 2). The raw JSON and a report go to target/evidence/, never to
profiles/, so head may have uncommitted changes; the report then says so.

--ab HEAD on a clean checkout compares the harness with itself. Whatever moves
there is noise, so run it to see how much of an --ab report to believe.
--ab with --quick runs both sides quickly: use it to try the command out, not
to judge a change. The oldest harness shown to build this way is e15abed, the
first one in Rust.
"""

import argparse
import atexit
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import modal

GPUS = {"a100": "A100-80GB:2", "h100": "H100!:2", "b200": "B200:2", "b300": "B300:2"}

ROOT = Path(__file__).resolve().parent.parent

IMAGE_FILES = ("rust-toolchain.toml", "Cargo.toml", "Cargo.lock")
IMAGE_DIRS = ("crates",)
HARNESS_PATHS = (*IMAGE_FILES, *IMAGE_DIRS, "modal/bench.py")
FINDER_FILES = "**/.DS_Store"

NOT_RECORDED = "not recorded"

RUN_TIMEOUT = 20 * 60
MODAL_MAX_TIMEOUT = 24 * 60 * 60

AB_ORDER = ("base", "head", "head", "base")
AB_ROUNDS = 2
AB_MAX_ROUNDS = MODAL_MAX_TIMEOUT // (RUN_TIMEOUT * len(AB_ORDER))


def _git(*args: str) -> str:
    """Run git on the repository that holds this file.

    Git sets GIT_DIR and GIT_INDEX_FILE for its hooks, and they override `cwd`.
    Without dropping them, a launch from a hook would describe the repository
    being committed to, which can be a different one.
    """
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    return subprocess.run(
        ["git", *args], cwd=ROOT, env=env, capture_output=True, text=True, check=True
    ).stdout


def _read_harness() -> tuple[str, str]:
    """The commit that HARNESS_PATHS match and "", or NOT_RECORDED and the reason.

    Read once, as this file loads and before Modal copies the image files. The
    image build takes minutes, and a commit read after it could name edits made
    meanwhile.

    Ignored files count as differences too: Modal copies whole directories, so
    a file that .gitignore hides still reaches the image. FINDER_FILES, which
    macOS creates in any folder that is opened, are left out of both.
    """
    try:
        commit = _git("rev-parse", "HEAD").strip()
        changes = _git(
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--ignored",
            "--",
            *HARNESS_PATHS,
            f":(exclude,glob){FINDER_FILES}",
        )
    except subprocess.CalledProcessError as error:
        return NOT_RECORDED, f"git cannot name the harness commit: {error.stderr.strip()}"
    except OSError as error:
        return NOT_RECORDED, f"git cannot name the harness commit: {error}"
    if changes:
        return NOT_RECORDED, f"these harness files differ from commit {commit}:\n{changes}"
    return commit, ""


class Harness(NamedTuple):
    """One side of an --ab comparison."""

    tree: Path
    app_dir: str
    version: str
    arguments: list[str]


class Comparison(NamedTuple):
    ref: str
    rounds: int
    base: Harness
    head: Harness

    def order(self) -> tuple[str, ...]:
        return AB_ORDER * self.rounds


def _harness(tree: Path, app_dir: str, commit: str, version: str) -> Harness:
    """Pass only the arguments that this harness knows: it exits on any other."""
    source = (tree / "crates/napkin-bench/src/main.rs").read_text()
    arguments = []
    if '"--harness-commit"' in source:
        arguments += ["--harness-commit", commit]
    if '"--evidence"' in source:
        arguments.append("--evidence")
    return Harness(tree, app_dir, version, arguments)


def _check_out_base(ref: str) -> Harness:
    """Copy the harness of `ref` to a temporary directory.

    `git archive` reads the commit itself, so the working tree and the index
    stay as they are. A tree from before rust-toolchain.toml gets head's, so
    that the compiler is not a second difference. Harnesses from before the
    crate napkin-profile embed files from profiles/.
    """
    try:
        commit = _git("rev-parse", "--verify", f"{ref}^{{commit}}").strip()
    except subprocess.CalledProcessError as error:
        raise ValueError(f"--ab {ref!r} names no commit: {error.stderr.strip()}") from error
    if not _git("ls-tree", commit, "--", "crates/napkin-bench/src/main.rs"):
        raise ValueError(f"--ab {ref!r} is commit {commit}, which has no crates/napkin-bench")
    scratch = Path(tempfile.mkdtemp(prefix="napkin-ab-"))
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    wanted = (*IMAGE_FILES, *IMAGE_DIRS, "profiles")
    present = _git("ls-tree", "--name-only", commit, "--", *wanted).splitlines()
    _git("archive", f"--output={scratch / 'base.tar'}", commit, "--", *present)
    tree = scratch / "base"
    shutil.unpack_archive(scratch / "base.tar", tree, filter="data")
    version = f"commit {commit}"
    if "rust-toolchain.toml" not in present:
        shutil.copy(ROOT / "rust-toolchain.toml", tree)
        version += ", which pins no Rust version and was built with head's"
    return _harness(tree, "/base", commit, version)


def _read_comparison(argv: list[str]) -> Comparison | None:
    """The comparison that --ab asks for.

    Modal builds the image before it calls `main`, so waiting for the options
    that `main` receives would be too late to add a second harness to it.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--ab")
    parser.add_argument("--ab-rounds", type=int, default=AB_ROUNDS)
    options, _ = parser.parse_known_args(argv)
    if options.ab is None:
        return None
    if not 1 <= options.ab_rounds <= AB_MAX_ROUNDS:
        raise ValueError(f"--ab-rounds must be from 1 to {AB_MAX_ROUNDS}")
    version = f"commit {HARNESS_COMMIT}"
    if HARNESS_PROBLEM:
        version = f"dirty, {HARNESS_PROBLEM.rstrip()}"
    return Comparison(
        options.ab,
        options.ab_rounds,
        _check_out_base(options.ab),
        _harness(ROOT, "/app", HARNESS_COMMIT, version),
    )


def _add_harness(
    image: modal.Image, tree: Path, app_dir: str, directories: Iterable[str]
) -> modal.Image:
    for path in IMAGE_FILES:
        image = image.add_local_file(tree / path, f"{app_dir}/{path}", copy=True)
    image = image.run_commands(f"cd {app_dir} && /root/.cargo/bin/rustup toolchain install")
    for path in directories:
        image = image.add_local_dir(
            tree / path, f"{app_dir}/{path}", copy=True, ignore=[FINDER_FILES]
        )
    return image.run_commands(
        f"cd {app_dir} && /root/.cargo/bin/cargo build --release -p napkin-bench"
    )


def _build_image(comparison: Comparison | None) -> modal.Image:
    """HARNESS_PATHS must name every file this copies from ROOT, so copy only from there."""
    image = (
        modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.12")
        .apt_install("curl", "build-essential")
        .run_commands(
            "curl https://sh.rustup.rs -sSf | sh -s -- -y --default-toolchain none --profile minimal"
        )
    )
    image = _add_harness(image, ROOT, "/app", IMAGE_DIRS)
    if comparison:
        base = comparison.base
        directories = sorted(path.name for path in base.tree.iterdir() if path.is_dir())
        image = _add_harness(image, base.tree, base.app_dir, directories)
    return image


HARNESS_COMMIT, HARNESS_PROBLEM = _read_harness() if modal.is_local() else (NOT_RECORDED, "")

COMPARISON = _read_comparison(sys.argv[1:]) if modal.is_local() else None

app = modal.App("gpu-napkin-math", image=_build_image(COMPARISON))


def _execute(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    out = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
    sys.stderr.write(out.stderr)
    return out


def _run(quick: bool, gpu_request: str, harness_commit: str) -> str:
    cmd = [
        "/app/target/release/napkin-bench",
        "--gpu-request",
        gpu_request,
        "--harness-commit",
        harness_commit,
    ]
    if quick:
        cmd.append("--quick")
    out = _execute(cmd)
    if out.returncode != 0:
        raise RuntimeError(f"napkin-bench exited {out.returncode}")
    return out.stdout


def _host() -> dict:
    """What identifies the machine this container runs on.

    Modal exposes no machine ID inside a container. GPU UUIDs are unique per
    physical GPU, so two runs with different UUIDs used different GPUs; two
    2-GPU containers can still share one 8-GPU node unless the provider or
    region differs.
    """
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        "cloud_provider": os.environ["MODAL_CLOUD_PROVIDER"],
        "region": os.environ["MODAL_REGION"],
        "task_id": os.environ["MODAL_TASK_ID"],
        "gpu_uuids": sorted(line.strip() for line in smi.stdout.splitlines() if line.strip()),
    }


def _run_on_host(gpu_request: str, harness_commit: str) -> dict:
    measured = json.loads(_run(False, gpu_request, harness_commit))
    return {"host": _host(), "measured": measured}


def _run_in_turn(commands: list[list[str]]) -> dict:
    """Run each command in this one container, up to the first that fails.

    A failed run spoils the order that cancels drift, so the rest would only
    cost GPU time. A run that hangs is stopped here, because Modal's own timeout
    would end the container and lose the runs before it.
    """
    host = _host()
    runs = []
    for cmd in commands:
        try:
            out = _execute(cmd, RUN_TIMEOUT)
        except subprocess.TimeoutExpired as hung:
            stderr = (hung.stderr or b"").decode(errors="replace")
            runs.append({"exit_code": None, "stdout": "", "stderr": stderr})
            break
        runs.append({"exit_code": out.returncode, "stdout": out.stdout, "stderr": out.stderr})
        if out.returncode != 0:
            break
    return {"host": host, "runs": runs}


def _function(name: str, request: str, body, timeout: int = RUN_TIMEOUT, **options):
    return app.function(
        gpu=request,
        cpu=8.0,
        memory=8192,
        timeout=timeout,
        name=name,
        **options,
    )(body)


FUNCS = {name: _function(f"bench_{name}", request, _run) for name, request in GPUS.items()}
REPEAT_FUNCS = {
    name: _function(f"repeat_{name}", request, _run_on_host, max_inputs=1)
    for name, request in GPUS.items()
}
AB_FUNCS = {
    name: _function(
        f"ab_{name}", request, _run_in_turn, timeout=RUN_TIMEOUT * len(COMPARISON.order())
    )
    for name, request in GPUS.items()
    if COMPARISON
}


def _write_repeats(gpu: str, repeats: int) -> None:
    out_dir = ROOT / "profiles" / "repeats" / gpu
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in REPEAT_FUNCS[gpu].starmap([(GPUS[gpu], HARNESS_COMMIT)] * repeats):
        stamp = run["measured"]["captured_at"].replace(":", "")
        out = out_dir / f"{stamp}-{run['host']['task_id']}.json"
        out.write_text(json.dumps(run, indent=2) + "\n")
        print(f"Wrote {out}")


class Metric(NamedTuple):
    """One number of the output, with a value from each run that reported it."""

    name: str
    base: list[float]
    head: list[float]

    def ratio(self) -> float:
        base = statistics.median(self.base)
        return statistics.median(self.head) / base if base else math.nan

    def disjoint(self) -> bool:
        return max(self.base) < min(self.head) or max(self.head) < min(self.base)

    def rank(self) -> tuple[bool, float]:
        """Sorts disjoint ranges first, and then the largest change first."""
        ratio = self.ratio()
        return not self.disjoint(), -abs(math.log(ratio)) if ratio > 0 else -math.inf


def _numbers(run: dict) -> dict[str, float]:
    """The numeric metrics of one run, e.g. h2d_latency_us or compute_tflops.fp16.

    Raw samples, the GPU state of each round, and the settings of each GEMM
    shape stay in the JSON. The first harnesses with GEMM shapes wrote a plain
    list of them.
    """
    found = dict(run)
    for name, value in run.items():
        if isinstance(value, dict):
            found.update({f"{name}.{key}": inner for key, inner in value.items()})
    suite = run.get("gemm_shapes") or []
    for shape in suite["shapes"] if isinstance(suite, dict) else suite:
        found[f"gemm_shapes.{shape['name']}.{shape['dtype']}"] = shape["tflops"]
    return {
        name: value
        for name, value in found.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def _collect(base_runs: list[dict], head_runs: list[dict]) -> list[Metric]:
    base = [_numbers(run) for run in base_runs]
    head = [_numbers(run) for run in head_runs]
    names = dict.fromkeys(name for run in base + head for name in run)
    return [
        Metric(
            name,
            [run[name] for run in base if name in run],
            [run[name] for run in head if name in run],
        )
        for name in names
    ]


def _span(values: list[float], runs: int) -> str:
    low, high = min(values), max(values)
    spread = f" ({high / low - 1:.1%})" if low > 0 else ""
    missing = f", in {len(values)} of {runs} runs" if len(values) < runs else ""
    return f"{low:.4g} to {high:.4g}{spread}{missing}"


def _tables(base_runs: list[dict], head_runs: list[dict]) -> list[str]:
    metrics = _collect(base_runs, head_runs)
    both = [metric for metric in metrics if metric.base and metric.head]
    constant = [metric for metric in both if len({*metric.base, *metric.head}) == 1]
    varying = sorted((metric for metric in both if metric not in constant), key=Metric.rank)
    moved = sum(metric.disjoint() for metric in varying)
    runs = len(base_runs) + len(head_runs)
    luck = 2 / math.comb(runs, len(base_runs))
    lines = [
        f"""{moved} of {len(varying)} metrics have disjoint ranges: every head run read higher, or every
head run read lower, than every base run. The base and head columns are medians
over runs. A range goes from the lowest to the highest run, with its spread in
parentheses.
""",
        "| metric | base | head | head/base | base range | head range | ranges |",
        "|---|---|---|---|---|---|---|",
    ]
    for metric in varying:
        cells = (
            f"`{metric.name}`",
            f"{statistics.median(metric.base):.4g}",
            f"{statistics.median(metric.head):.4g}",
            f"{metric.ratio():.3f}",
            _span(metric.base, len(base_runs)),
            _span(metric.head, len(head_runs)),
            "disjoint" if metric.disjoint() else "overlap",
        )
        lines.append(f"| {' | '.join(cells)} |")
    lines.append("")
    for metric in metrics:
        if not metric.head:
            span = _span(metric.base, len(base_runs))
            lines.append(f"- Only base reports `{metric.name}`: {span}")
        elif not metric.base:
            span = _span(metric.head, len(head_runs))
            lines.append(f"- Only head reports `{metric.name}`: {span}")
    if constant:
        names = ", ".join(f"`{metric.name}`" for metric in constant)
        lines.append(f"- The same number in every run: {names}")
    lines.append(f"""
What this can and cannot show:

- It compares the two harnesses on one machine. Another machine can differ from
  this one by more than the two sides differ here.
- It has {len(base_runs)} base and {len(head_runs)} head runs. Even if the change did nothing, about
  {luck:.1%} of metrics would have disjoint ranges by chance: expect about {luck * len(varying):.1f} of
  these {len(varying)}. `crates/napkin-bench/tests/timed_loops.rs` lists the metrics that each
  timed loop feeds; doubt a metric that the change should not touch. Metrics
  that share a cause, such as a clock change, move by chance together.
- Overlapping ranges do not show that nothing changed, only that a change is
  smaller than the noise of these runs.""")
    return lines


def _report(comparison: Comparison, title: str, host: dict, runs: list[tuple[str, dict]]) -> str:
    """The Markdown report on `runs`, the side and the parsed JSON of each run that passed."""
    base_runs, head_runs = (
        [measured for side, measured in runs if side == name] for name in ("base", "head")
    )
    lines = [
        f"# {title}",
        "",
        f"- Base, `{comparison.ref}`: {comparison.base.version}",
        f"- Head: {comparison.head.version}".replace("\n", "\n  "),
        f"- One container on {host['cloud_provider']} in {host['region']}",
        f"- GPUs: {', '.join(host['gpu_uuids'])}",
        f"- Runs in order: {', '.join(side for side, _ in runs)}",
    ]
    if comparison.base.version == comparison.head.version:
        lines.append("- Both sides are the same commit, so every difference below is noise.")
    planned = len(comparison.order())
    if len(runs) < planned:
        lines.append(f"- INCOMPLETE: {len(runs)} of {planned} runs passed. Drift does not cancel.")
    if any(measured.get("mode") == "quick" for _, measured in runs):
        lines.append("- QUICK RUNS: small buffers and few rounds. Do not judge a change by them.")
    lines.append("")
    if base_runs and head_runs:
        lines += _tables(base_runs, head_runs)
    else:
        lines.append("There is nothing to compare: one side has no run that passed.")
    return "\n".join(lines) + "\n"


def _read_run(run: dict) -> tuple[dict | None, str]:
    """What the run measured and "", or None and why it cannot be compared."""
    if run["exit_code"] is None:
        return None, f"did not finish in {RUN_TIMEOUT // 60} minutes"
    if run["exit_code"] != 0:
        return None, f"exited {run['exit_code']}"
    try:
        measured = json.loads(run["stdout"])
    except json.JSONDecodeError as error:
        return None, f"printed invalid JSON: {error}"
    if not isinstance(measured, dict):
        return None, "printed no JSON object"
    return measured, ""


def _compare(gpu: str, quick: bool, comparison: Comparison) -> None:
    harnesses = {"base": comparison.base, "head": comparison.head}
    order = comparison.order()
    commands = [
        [
            f"{harnesses[side].app_dir}/target/release/napkin-bench",
            "--gpu-request",
            GPUS[gpu],
            *harnesses[side].arguments,
            *(["--quick"] if quick else []),
        ]
        for side in order
    ]
    kind = "quick" if quick else "full"
    minutes = RUN_TIMEOUT * len(order) // 60
    print(f"""--ab will do {len(order)} {kind} harness runs, one after another, in one container with
{GPUS[gpu]}: {", ".join(order)}. Modal stops it after {minutes} minutes at the latest.""")
    result = AB_FUNCS[gpu].remote(commands)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    task_id = result["host"]["task_id"]
    out_dir = ROOT / "target" / "evidence" / f"ab-{gpu}-{stamp}-{task_id}"
    out_dir.mkdir(parents=True)
    passed = []
    failures = []
    for number, (side, run) in enumerate(zip(order, result["runs"]), 1):
        (out_dir / f"{number:02}-{side}.json").write_text(run["stdout"])
        measured, problem = _read_run(run)
        if measured is None:
            (out_dir / f"{number:02}-{side}.stderr.txt").write_text(run["stderr"])
            failures.append(f"run {number} ({side}) {problem}")
        else:
            passed.append((side, measured))
    title = f"napkin-bench on {gpu}: head against {comparison.ref}"
    report = _report(comparison, title, result["host"], passed)
    (out_dir / "report.md").write_text(report)
    print(report)
    print(f"Wrote {out_dir}")
    if failures:
        raise RuntimeError(f"{'; '.join(failures)}; see {out_dir}")


@app.local_entrypoint()
def main(
    gpu: str = "h100",
    quick: bool = False,
    merge_shapes: bool = False,
    repeat: int = 0,
    ab: str | None = None,
    ab_rounds: int = AB_ROUNDS,
) -> None:
    if gpu not in FUNCS:
        raise ValueError(f"--gpu must be one of: {sorted(FUNCS)}")
    if ab is None and ab_rounds != AB_ROUNDS:
        raise ValueError("--ab-rounds needs --ab")
    if ab is not None and (repeat or merge_shapes):
        raise ValueError("--ab never writes a profile; drop --repeat and --merge-shapes")
    if quick and merge_shapes:
        raise ValueError("--merge-shapes cannot be used with --quick")
    if repeat < 0:
        raise ValueError("--repeat must be a nonnegative run count")
    if repeat and (quick or merge_shapes):
        raise ValueError("--repeat records full runs; drop --quick and --merge-shapes")
    if ab is not None:
        if COMPARISON is None or (COMPARISON.ref, COMPARISON.rounds) != (ab, ab_rounds):
            raise RuntimeError("the image was not built for this --ab; start it with `modal run`")
        _compare(gpu, quick, COMPARISON)
        return
    if HARNESS_PROBLEM and not quick:
        raise RuntimeError(f"a run that writes a profile needs a commit: {HARNESS_PROBLEM}")
    if HARNESS_PROBLEM:
        print(f"harness_commit will be {NOT_RECORDED!r}: {HARNESS_PROBLEM}", file=sys.stderr)
    if repeat:
        _write_repeats(gpu, repeat)
        return
    result = FUNCS[gpu].remote(quick, GPUS[gpu], HARNESS_COMMIT)
    if quick:
        print(result)
        return
    if merge_shapes:
        run_file = ROOT / "target" / "modal" / f"{gpu}.run.json"
        run_file.parent.mkdir(parents=True, exist_ok=True)
        run_file.write_text(result)
        subprocess.run(
            [
                "cargo",
                "run",
                "-q",
                "-p",
                "napkin",
                "--",
                "merge-shapes",
                "--from",
                str(run_file.relative_to(ROOT)),
                str((ROOT / "profiles" / f"{gpu}.measured.json").relative_to(ROOT)),
            ],
            cwd=ROOT,
            check=True,
        )
        return
    out = ROOT / "profiles" / f"{gpu}.measured.json"
    out.write_text(result)
    print(f"Wrote {out}")
