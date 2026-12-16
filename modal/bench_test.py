"""Tests for how bench.py names the harness commit and compares two harnesses.

Each test runs real git in a temporary repository that holds a copy of bench.py.
Modal is replaced by a stub, so nothing is uploaded and no GPU is requested.

Usage:
    uv run --only-dev --locked python modal/bench_test.py
"""

import contextlib
import copy
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import NamedTuple
from unittest import mock

BENCH = Path(__file__).resolve().parent / "bench.py"
H100 = BENCH.parent.parent / "profiles" / "h100.measured.json"

GIT_IDENTITY = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")


MAIN = "crates/napkin-bench/src/main.rs"


def stub_modal(local: bool) -> mock.MagicMock:
    modal = mock.MagicMock()
    modal.is_local.return_value = local
    modal.App.return_value.local_entrypoint.return_value = lambda body: body
    image = modal.Image.from_registry.return_value
    for step in ("apt_install", "run_commands", "add_local_file", "add_local_dir"):
        getattr(image, step).return_value = image
    return modal


class LauncherTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for path in (
            "rust-toolchain.toml",
            "Cargo.toml",
            "Cargo.lock",
            "crates/napkin-bench/src/cuda.rs",
            "README.md",
        ):
            self.write(path, "committed\n")
        self.write(MAIN, '"--quick" "--gpu-request" "--harness-commit" "--evidence"\n')
        self.write(".gitignore", "*.log\n__pycache__/\n")
        (self.root / "modal").mkdir()
        shutil.copy(BENCH, self.root / "modal" / "bench.py")
        self.git("init", "--quiet")
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", "fixture")
        self.commit = self.git("rev-parse", "HEAD").strip()

    def write(self, path: str, text: str) -> None:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def git(self, *args: str) -> str:
        """Run git on the temporary repository, even when a commit hook runs this file.

        Git gives its hooks GIT_DIR and GIT_INDEX_FILE. If they stayed set, the
        fixture's `git add` and `git commit` would change the real repository.
        """
        return subprocess.run(
            ["git", *GIT_IDENTITY, *args],
            cwd=self.root,
            env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def load(self, *argv: str, local: bool = True):
        spec = importlib.util.spec_from_file_location("bench", self.root / "modal" / "bench.py")
        bench = importlib.util.module_from_spec(spec)
        with (
            mock.patch.dict(sys.modules, {"modal": stub_modal(local)}),
            mock.patch.object(sys, "argv", ["modal", "run", "modal/bench.py", *argv]),
        ):
            spec.loader.exec_module(bench)
        bench.FUNCS = {"h100": mock.MagicMock()}
        bench.FUNCS["h100"].remote.return_value = "{}\n"
        bench.REPEAT_FUNCS = {"h100": mock.MagicMock()}
        return bench


class HarnessCommitTest(LauncherTest):
    def assert_only_quick_runs_start(self, reason: str) -> None:
        bench = self.load()
        for options in ({}, {"merge_shapes": True}, {"repeat": 3}):
            with self.assertRaisesRegex(RuntimeError, reason):
                bench.main(**options)
        bench.FUNCS["h100"].remote.assert_not_called()
        bench.REPEAT_FUNCS["h100"].starmap.assert_not_called()
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            bench.main(quick=True)
        bench.FUNCS["h100"].remote.assert_called_once_with(True, "H100!:2", "not recorded")
        self.assertRegex(stderr.getvalue(), reason)

    def assert_full_runs_record_the_commit(self) -> None:
        bench = self.load()
        with contextlib.redirect_stdout(io.StringIO()):
            (self.root / "profiles").mkdir(exist_ok=True)
            bench.main()
            bench.main(repeat=2)
        bench.FUNCS["h100"].remote.assert_called_once_with(False, "H100!:2", self.commit)
        bench.REPEAT_FUNCS["h100"].starmap.assert_called_once_with([("H100!:2", self.commit)] * 2)

    def test_clean_checkout_records_its_commit(self) -> None:
        self.assert_full_runs_record_the_commit()

    def test_files_outside_the_image_do_not_block(self) -> None:
        self.write("README.md", "edited\n")
        self.write("profiles/h100.measured.json", "{}\n")
        self.write("notes.txt", "untracked\n")
        self.assert_full_runs_record_the_commit()

    def test_edited_files_block(self) -> None:
        for path in ("Cargo.lock", "crates/napkin-bench/src/cuda.rs"):
            with self.subTest(path):
                self.write(path, "edited\n")
                self.assert_only_quick_runs_start(path)
                self.git("checkout", "--", path)

    def test_staged_and_deleted_files_block(self) -> None:
        self.write("Cargo.toml", "edited\n")
        self.git("add", "Cargo.toml")
        self.assert_only_quick_runs_start("Cargo.toml")
        self.git("reset", "--quiet", "--hard")
        (self.root / "crates/napkin-bench/src/cuda.rs").unlink()
        self.assert_only_quick_runs_start("cuda.rs")

    def test_untracked_and_ignored_files_block(self) -> None:
        for path in ("crates/napkin-bench/build.rs", "crates/napkin-bench/ignored.log"):
            with self.subTest(path):
                self.write(path, "new\n")
                self.assert_only_quick_runs_start(path)
                (self.root / path).unlink()

    def test_finder_files_neither_block_nor_reach_the_image(self) -> None:
        self.write("crates/.DS_Store", "finder\n")
        self.write("crates/napkin-bench/src/.DS_Store", "finder\n")
        self.assert_full_runs_record_the_commit()
        self.write(".gitignore", "*.log\n__pycache__/\n.DS_Store\n")
        self.assert_full_runs_record_the_commit()
        bench = self.load()
        add_local_dir = bench.modal.Image.from_registry.return_value.add_local_dir
        add_local_dir.assert_called_once_with(
            self.root / "crates", "/app/crates", copy=True, ignore=["**/.DS_Store"]
        )

    def test_untracked_files_block_when_git_is_configured_to_hide_them(self) -> None:
        self.git("config", "status.showUntrackedFiles", "no")
        self.write("crates/napkin-bench/build.rs", "new\n")
        self.assert_only_quick_runs_start("crates/napkin-bench/build.rs")

    def test_commit_hook_environment_does_not_redirect_git(self) -> None:
        decoy = self.root / "decoy" / ".git"
        self.git("init", "--quiet", str(decoy.parent))

        def decoy_files() -> dict[Path, bytes]:
            return {file: file.read_bytes() for file in decoy.rglob("*") if file.is_file()}

        before = decoy_files()
        hook = {"GIT_DIR": str(decoy), "GIT_INDEX_FILE": str(decoy / "index")}
        with mock.patch.dict(os.environ, hook):
            self.write("README.md", "edited\n")
            self.git("add", "README.md")
            self.git("commit", "--quiet", "--message", "from a hook")
            self.commit = self.git("rev-parse", "HEAD").strip()
            self.assert_full_runs_record_the_commit()
        self.assertEqual(decoy_files(), before)

    def test_edited_launcher_blocks(self) -> None:
        with (self.root / "modal" / "bench.py").open("a") as launcher:
            launcher.write("\n")
        self.assert_only_quick_runs_start("modal/bench.py")

    def test_checkout_without_git_history_blocks(self) -> None:
        shutil.rmtree(self.root / ".git")
        self.assert_only_quick_runs_start("not a git repository")

    def test_missing_git_blocks(self) -> None:
        with mock.patch.dict("os.environ", {"PATH": ""}):
            self.assert_only_quick_runs_start("git cannot name the harness commit")

    def test_containers_never_run_git(self) -> None:
        with mock.patch.object(subprocess, "run") as run:
            self.load("--ab", "HEAD", local=False)
        run.assert_not_called()

    def test_every_file_copied_into_the_image_is_checked(self) -> None:
        bench = self.load()
        image = bench.modal.Image.from_registry.return_value
        calls = image.add_local_file.call_args_list + image.add_local_dir.call_args_list
        copied = {str(Path(call.args[0]).relative_to(self.root)) for call in calls}
        self.assertEqual(copied | {"modal/bench.py"}, set(bench.HARNESS_PATHS))

    def test_normal_run_builds_one_harness_and_runs_it_once(self) -> None:
        bench = self.load("--gpu", "h100")
        image = bench.modal.Image.from_registry.return_value
        steps = [call.args[0] for call in image.run_commands.call_args_list]
        self.assertEqual(
            steps[1:],
            [
                "cd /app && /root/.cargo/bin/rustup toolchain install",
                "cd /app && /root/.cargo/bin/cargo build --release -p napkin-bench",
            ],
        )
        options = [call.kwargs for call in bench.app.function.call_args_list]
        self.assertEqual(len(options), 8)
        self.assertEqual({option["timeout"] for option in options}, {20 * 60})
        with mock.patch.object(subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, stdout="{}\n", stderr="")
            self.assertEqual(bench._run(True, "H100!:2", self.commit), "{}\n")
        self.assertEqual(
            run.call_args.args[0],
            [
                "/app/target/release/napkin-bench",
                "--gpu-request",
                "H100!:2",
                "--harness-commit",
                self.commit,
                "--quick",
            ],
        )


def h100_run(factor: float, **changes: float) -> dict:
    """The committed H100 profile with every rate and latency scaled by `factor`."""
    run = copy.deepcopy(json.loads(H100.read_text()))
    for name, value in run.items():
        if isinstance(value, float):
            run[name] = value * factor
    for dtype, value in run["compute_tflops"].items():
        run["compute_tflops"][dtype] = value * factor
    for shape in run["gemm_shapes"]["shapes"]:
        shape["tflops"] *= factor
    for name, value in changes.items():
        run[name] = value * factor
    return run


BASE_NOISE = (1.0, 1.01, 0.99, 1.005)
HEAD_NOISE = (1.003, 0.995, 1.008, 0.992)


def issue_32_runs() -> tuple[list[dict], list[dict]]:
    """Four runs per side: H2D latency goes from 8.9 to 6.0 us, the rest only varies by 1%."""
    return (
        [h100_run(factor, h2d_latency_us=8.9) for factor in BASE_NOISE],
        [h100_run(factor, h2d_latency_us=6.0) for factor in HEAD_NOISE],
    )


class RawRun(NamedTuple):
    """What the container returns for a run, when a test needs other values than the usual."""

    exit_code: int | None
    stdout: str
    stderr: str = ""


class ComparisonTest(LauncherTest):
    """The first commit is an old harness: no pinned Rust, no --harness-commit."""

    def setUp(self) -> None:
        super().setUp()
        self.git("rm", "--quiet", "rust-toolchain.toml")
        self.write(MAIN, '"--quick" "--gpu-request"\n')
        self.write("profiles/h100.json", "old profile\n")
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", "old harness")
        self.old = self.git("rev-parse", "HEAD").strip()
        self.git("revert", "--no-edit", "HEAD")
        self.write("profiles/h100.json", "profile\n")
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", "new harness")
        self.commit = self.git("rev-parse", "HEAD").strip()

    def compare(self, *argv: str, outputs: list | None = None, **options) -> tuple:
        """Run --ab with a container that answers from `outputs`, in the order of the runs."""
        bench = self.load(*argv)
        self.output = io.StringIO()

        def container(commands: list[list[str]]) -> dict:
            self.printed_before_gpu = self.output.getvalue()
            runs = outputs or [h100_run(1.0)] * len(commands)
            return {
                "host": {
                    "cloud_provider": "C",
                    "region": "R",
                    "task_id": "ta-1",
                    "gpu_uuids": ["GPU-1", "GPU-2"],
                },
                "runs": [
                    {"exit_code": 0, "stdout": json.dumps(run), "stderr": ""}
                    if isinstance(run, dict)
                    else {"exit_code": 1, "stdout": "", "stderr": run}
                    if isinstance(run, str)
                    else run._asdict()
                    for run in runs
                ],
            }

        bench.AB_FUNCS = {"h100": mock.MagicMock()}
        bench.AB_FUNCS["h100"].remote.side_effect = container
        with contextlib.redirect_stdout(self.output):
            bench.main(**options)
        (commands,) = bench.AB_FUNCS["h100"].remote.call_args.args
        (evidence,) = (self.root / "target" / "evidence").iterdir()
        return bench, commands, evidence

    def test_both_harnesses_run_in_an_order_that_cancels_drift(self) -> None:
        bench, commands, _ = self.compare("--ab", self.old, ab=self.old)
        sides = [command[0].split("/")[1] for command in commands]
        self.assertEqual(sides, ["base", "app", "app", "base"] * 2)
        positions = {
            side: sum(index for index, other in enumerate(sides) if other == side) for side in sides
        }
        self.assertEqual(positions["base"], positions["app"])
        self.assertIn("8 full harness runs", self.printed_before_gpu)
        self.assertIn("H100!:2", self.printed_before_gpu)
        bench.FUNCS["h100"].remote.assert_not_called()

    def test_rounds_set_the_run_count_and_the_timeout(self) -> None:
        bench, commands, _ = self.compare("--ab=HEAD", "--ab-rounds", "3", ab="HEAD", ab_rounds=3)
        self.assertEqual(len(commands), 12)
        timeouts = {
            call.kwargs["name"]: call.kwargs["timeout"]
            for call in bench.app.function.call_args_list
        }
        self.assertEqual(timeouts["ab_h100"], 12 * 20 * 60)
        self.assertEqual(timeouts["bench_h100"], 20 * 60)
        for rounds in ("0", "19"):
            with self.assertRaisesRegex(ValueError, "--ab-rounds must be"):
                self.load("--ab", "HEAD", "--ab-rounds", rounds)
        self.assertLessEqual(18 * 4 * 20 * 60, 24 * 60 * 60)

    def test_each_harness_gets_the_arguments_it_knows(self) -> None:
        for quick in (False, True):
            with self.subTest(quick=quick):
                _, commands, evidence = self.compare("--ab", self.old, ab=self.old, quick=quick)
                flags = ["--quick"] if quick else []
                self.assertEqual(
                    commands[0],
                    ["/base/target/release/napkin-bench", "--gpu-request", "H100!:2", *flags],
                )
                self.assertEqual(
                    commands[1],
                    [
                        "/app/target/release/napkin-bench",
                        "--gpu-request",
                        "H100!:2",
                        "--harness-commit",
                        self.commit,
                        "--evidence",
                        *flags,
                    ],
                )
                shutil.rmtree(evidence)

    def test_base_files_come_from_git_and_leave_the_checkout_alone(self) -> None:
        self.write("README.md", "staged\n")
        self.git("add", "README.md")
        self.write("crates/napkin-bench/src/cuda.rs", "being edited\n")
        before = self.git("status", "--porcelain"), self.git("diff", "--cached")
        bench = self.load("--ab", self.old)
        self.assertEqual((self.git("status", "--porcelain"), self.git("diff", "--cached")), before)
        tree = bench.COMPARISON.base.tree
        for path, text in (
            ("crates/napkin-bench/src/cuda.rs", "committed\n"),
            ("rust-toolchain.toml", "committed\n"),
            ("profiles/h100.json", "old profile\n"),
        ):
            self.assertEqual((tree / path).read_text(), text)
        image = bench.modal.Image.from_registry.return_value
        copied = {
            call.args[1]: call.args[0]
            for call in image.add_local_file.call_args_list + image.add_local_dir.call_args_list
        }
        self.assertEqual(copied["/app/crates"], self.root / "crates")
        self.assertEqual(copied["/base/crates"], tree / "crates")
        self.assertEqual(copied["/base/profiles"], tree / "profiles")
        self.assertNotIn("/app/profiles", copied)

    def test_dirty_head_runs_and_the_report_says_so(self) -> None:
        self.write("crates/napkin-bench/src/cuda.rs", "being edited\n")
        _, commands, evidence = self.compare("--ab", "HEAD", ab="HEAD")
        self.assertEqual(commands[0][-3:], ["--harness-commit", self.commit, "--evidence"])
        self.assertEqual(commands[1][-3:], ["--harness-commit", "not recorded", "--evidence"])
        report = (evidence / "report.md").read_text()
        self.assertRegex(report, f"Head: dirty, .* differ from commit {self.commit}")
        self.assertIn("crates/napkin-bench/src/cuda.rs", report)
        self.assertNotIn("same commit", report)

    def test_comparing_a_clean_head_with_itself_shows_the_noise_floor(self) -> None:
        _, _, evidence = self.compare("--ab", "HEAD", ab="HEAD")
        report = (evidence / "report.md").read_text()
        self.assertIn("Both sides are the same commit", report)
        self.assertNotIn("dirty", report)
        self.assertIn("0 of 0 metrics", report)

    def test_refs_without_a_harness_are_refused(self) -> None:
        for ref in ("no-such-branch", "", "--quick"):
            with self.subTest(ref), self.assertRaisesRegex(ValueError, "names no commit"):
                self.load(f"--ab={ref}")
        self.git("rm", "--quiet", "-r", "crates")
        self.git("commit", "--quiet", "--message", "no harness")
        self.git("checkout", "--quiet", self.commit)
        with self.assertRaisesRegex(ValueError, "has no crates/napkin-bench"):
            self.load("--ab", self.git("rev-parse", "HEAD@{1}").strip())

    def test_options_that_write_profiles_are_refused(self) -> None:
        bench = self.load("--ab", "HEAD")
        bench.AB_FUNCS = {"h100": mock.MagicMock()}
        for options, reason in (
            ({"ab": "HEAD", "repeat": 2}, "drop --repeat"),
            ({"ab": "HEAD", "merge_shapes": True}, "--merge-shapes"),
            ({"ab_rounds": 3}, "--ab-rounds needs --ab"),
        ):
            with self.subTest(options), self.assertRaisesRegex(ValueError, reason):
                bench.main(**options)
        with self.assertRaisesRegex(RuntimeError, "not built for this --ab"):
            bench.main(ab="main")
        for functions in (bench.FUNCS, bench.REPEAT_FUNCS, bench.AB_FUNCS):
            self.assertEqual(functions["h100"].mock_calls, [])

    def test_only_evidence_is_written(self) -> None:
        _, _, evidence = self.compare("--ab", self.old, ab=self.old)
        self.assertEqual(self.git("status", "--porcelain").split(), ["??", "target/"])
        names = sorted(file.name for file in evidence.iterdir())
        sides = ("base", "head", "head", "base") * 2
        runs = [f"{number:02}-{side}.json" for number, side in enumerate(sides, 1)]
        self.assertEqual(names, [*runs, "report.md"])
        self.assertIn((evidence / "report.md").read_text(), self.output.getvalue())

    def test_a_failed_run_is_reported_and_keeps_the_others(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"run 3 \(head\) exited 1"):
            self.compare(
                "--ab", "HEAD", ab="HEAD", outputs=[h100_run(1.0), h100_run(1.01), "check failed"]
            )
        (evidence,) = (self.root / "target" / "evidence").iterdir()
        self.assertEqual((evidence / "03-head.stderr.txt").read_text(), "check failed")
        self.assertIn("INCOMPLETE: 2 of 8", (evidence / "report.md").read_text())

    def test_the_container_stops_at_the_first_failure(self) -> None:
        bench = self.load("--ab", "HEAD")
        commands = [["true"], ["false"], ["true"]]
        with mock.patch.object(bench, "_host", return_value={}):
            result = bench._run_in_turn(commands)
        self.assertEqual([run["exit_code"] for run in result["runs"]], [0, 1])

    def test_a_hung_run_keeps_the_runs_before_it(self) -> None:
        bench = self.load("--ab", "HEAD")
        bench.RUN_TIMEOUT = 1
        hang = ["sh", "-c", "echo stuck >&2; exec sleep 60"]
        with mock.patch.object(bench, "_host", return_value={}):
            result = bench._run_in_turn([["echo", "{}"], hang, ["true"]])
        self.assertEqual(
            result["runs"],
            [
                {"exit_code": 0, "stdout": "{}\n", "stderr": ""},
                {"exit_code": None, "stdout": "", "stderr": "stuck\n"},
            ],
        )

    def test_output_that_is_not_text_keeps_the_runs_before_it(self) -> None:
        bench = self.load("--ab", "HEAD")
        with mock.patch.object(bench, "_host", return_value={}):
            result = bench._run_in_turn([["echo", "{}"], ["printf", "\\377"]])
        self.assertEqual([run["stdout"] for run in result["runs"]], ["{}\n", "\ufffd"])

    def test_runs_without_a_usable_output_do_not_stop_the_others_from_being_saved(self) -> None:
        good = h100_run(1.0)
        hung = RawRun(None, "", "stuck")
        outputs = [good, RawRun(0, "debug\n{}"), RawRun(0, "null"), good, hung]
        with self.assertRaises(RuntimeError) as failure:
            self.compare("--ab", "HEAD", ab="HEAD", outputs=outputs)
        for problem in (
            "run 2 (head) printed invalid JSON",
            "run 3 (head) printed no JSON object",
            "run 5 (base) did not finish in 20 minutes",
        ):
            self.assertIn(problem, str(failure.exception))
        (evidence,) = (self.root / "target" / "evidence").iterdir()
        self.assertEqual((evidence / "02-head.json").read_text(), "debug\n{}")
        self.assertEqual(json.loads((evidence / "04-base.json").read_text()), good)
        self.assertEqual((evidence / "05-base.stderr.txt").read_text(), "stuck")
        self.assertIn("INCOMPLETE: 2 of 8", (evidence / "report.md").read_text())

    def test_comparisons_that_end_together_do_not_share_a_directory(self) -> None:
        _, _, evidence = self.compare("--ab", "HEAD", ab="HEAD")
        self.assertTrue(evidence.name.endswith("Z-ta-1"), evidence.name)


class ReportTest(LauncherTest):
    def setUp(self) -> None:
        super().setUp()
        self.bench = self.load("--ab", "HEAD")

    def report(self, base: list[dict], head: list[dict]) -> str:
        runs = [("base", run) for run in base] + [("head", run) for run in head]
        host = {"cloud_provider": "C", "region": "R", "gpu_uuids": ["GPU-1", "GPU-2"]}
        return self.bench._report(self.bench.COMPARISON, "title", host, runs)

    def rows(self, report: str) -> dict[str, list[str]]:
        cells = [line.strip("| ").split(" | ") for line in report.splitlines() if "| `" in line]
        return {row[0].strip("`"): row[1:] for row in cells}

    def test_only_h2d_latency_moves_for_issue_32(self) -> None:
        report = self.report(*issue_32_runs())
        rows = self.rows(report)
        self.assertEqual(next(iter(rows)), "h2d_latency_us")
        self.assertEqual(
            [name for name in rows if rows[name][-1] == "disjoint"], ["h2d_latency_us"]
        )
        self.assertEqual(
            rows["h2d_latency_us"],
            [
                "8.922",
                "5.994",
                "0.672",
                "8.811 to 8.989 (2.0%)",
                "5.952 to 6.048 (1.6%)",
                "disjoint",
            ],
        )
        self.assertIn("compute_tflops.fp16", rows)
        self.assertIn("gemm_shapes.prefill.bf16", rows)
        self.assertRegex(report, "The same number in every run: .*`sm_count`")
        self.assertIn("2.9% of metrics", report)

    def test_disjoint_ranges_come_first_and_then_the_largest_change(self) -> None:
        base = [{"a": 10.0, "b": 10.0, "c": 10.0, "d": 1.0}, {"a": 11.0, "b": 11, "c": 11, "d": 9}]
        head = [{"a": 12.0, "b": 2.0, "c": 11.0, "d": 8.0}, {"a": 13.0, "b": 3, "c": 12, "d": 70}]
        rows = self.rows(self.report(base, head))
        self.assertEqual(list(rows), ["b", "a", "d", "c"])
        self.assertEqual([row[-1] for row in rows.values()], ["disjoint"] * 2 + ["overlap"] * 2)

    def test_metrics_on_one_side_are_listed(self) -> None:
        base = [{"launch_us": 1.0, "old_us": 5.0}, {"launch_us": 2.0, "old_us": 6.0}]
        head = [{"launch_us": 1.5, "sync_us": 7.0}, {"launch_us": 2.5, "sync_us": None}]
        report = self.report(base, head)
        self.assertIn("Only base reports `old_us`: 5 to 6", report)
        self.assertIn("Only head reports `sync_us`: 7 to 7 (0.0%), in 1 of 2 runs", report)
        self.assertEqual(list(self.rows(report)), ["launch_us"])

    def test_old_and_odd_outputs_are_compared(self) -> None:
        shape = {"name": "square", "dtype": "fp16", "tflops": 600.0, "m": 8192}
        base = [{"gemm_shapes": [shape], "pcie_gen": None, "x": 0.0}]
        head = [{"gemm_shapes": {"shapes": [shape | {"tflops": 660.0}]}, "x": 1.0}]
        rows = self.rows(self.report(base, head))
        self.assertEqual(rows["gemm_shapes.square.fp16"][2], "1.100")
        self.assertEqual(rows["x"][2], "nan")

    def test_quick_runs_are_marked(self) -> None:
        run = {"mode": "quick", "launch_us": 1.0}
        self.assertIn("QUICK RUNS", self.report([run], [run]))
        self.assertNotIn("QUICK RUNS", self.report(*issue_32_runs()))

    def test_one_side_without_a_run_is_no_comparison(self) -> None:
        self.assertIn("nothing to compare", self.report([{"launch_us": 1.0}], []))


if __name__ == "__main__":
    unittest.main()
