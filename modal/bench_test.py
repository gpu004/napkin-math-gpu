"""Tests for how bench.py names the harness commit.

Each test runs real git in a temporary repository that holds a copy of bench.py.
Modal is replaced by a stub, so nothing is uploaded and no GPU is requested.

Usage:
    uv run --only-dev --locked python modal/bench_test.py
"""

import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BENCH = Path(__file__).resolve().parent / "bench.py"

GIT_IDENTITY = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")


def stub_modal(local: bool) -> mock.MagicMock:
    modal = mock.MagicMock()
    modal.is_local.return_value = local
    modal.App.return_value.local_entrypoint.return_value = lambda body: body
    image = modal.Image.from_registry.return_value
    for step in ("apt_install", "run_commands", "add_local_file", "add_local_dir"):
        getattr(image, step).return_value = image
    return modal


class HarnessCommitTest(unittest.TestCase):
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
        self.write(".gitignore", "*.log\n")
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

    def load(self, local: bool = True):
        spec = importlib.util.spec_from_file_location("bench", self.root / "modal" / "bench.py")
        bench = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"modal": stub_modal(local)}):
            spec.loader.exec_module(bench)
        bench.FUNCS = {"h100": mock.MagicMock()}
        bench.FUNCS["h100"].remote.return_value = "{}\n"
        bench.REPEAT_FUNCS = {"h100": mock.MagicMock()}
        return bench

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
            self.load(local=False)
        run.assert_not_called()

    def test_every_file_copied_into_the_image_is_checked(self) -> None:
        bench = self.load()
        image = bench.modal.Image.from_registry.return_value
        calls = image.add_local_file.call_args_list + image.add_local_dir.call_args_list
        copied = {str(Path(call.args[0]).relative_to(self.root)) for call in calls}
        self.assertEqual(copied | {"modal/bench.py"}, set(bench.HARNESS_PATHS))


if __name__ == "__main__":
    unittest.main()
