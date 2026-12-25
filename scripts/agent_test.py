"""Tests for the tools agents use to share this repository.

Each git test runs real git against a temporary bare `origin`. GitHub is
replaced by canned answers, and the server by a stub ssh that runs bash here.

Usage:
    uv run --only-dev --locked python scripts/agent_test.py
"""

import contextlib
import fcntl
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent
import cims

IDENTITY = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}
README = """# Title
prose
<!-- napkin table -->
old
<!-- /napkin -->
"""


class SharedRepository(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.main = self.home / "repo"
        self.enterContext(mock.patch.object(agent, "environment", lambda: os.environ | IDENTITY))
        self.enterContext(mock.patch.object(agent, "open_pull_requests", list))
        self.main.mkdir()
        self.work_in(self.main)
        agent.git("init", "-q", "--bare", "-b", "main", str(self.home / "origin"))
        agent.git("clone", "-q", str(self.home / "origin"), ".")
        self.commit("README.md", README)
        agent.git("push", "-q", "origin", "HEAD:main", cwd=self.main)

    def work_in(self, tree: Path) -> None:
        self.enterContext(mock.patch.object(agent, "ROOT", tree))
        self.tree = tree

    def commit(self, name: str, text: str) -> None:
        (self.tree / name).write_text(text)
        agent.git("add", name, cwd=self.tree)
        agent.git("commit", "-q", "-m", "test(x): Change", cwd=self.tree)

    def call(self, command, *args) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            command(*args)
        return out.getvalue()

    def start(self, topic: str) -> Path:
        return Path(self.call(agent.start, topic, False).removeprefix("cd ").strip())


class StartTest(SharedRepository):
    def test_each_topic_gets_its_own_checkout_of_main(self) -> None:
        (self.main / "README.md").write_text("another agent's unsaved edit")
        tree = self.start("fit-kv-cache")
        self.assertEqual((tree / "README.md").read_text(), README)
        self.assertEqual(agent.git("branch", "--show-current", cwd=tree), "agents/fit-kv-cache")

    def test_a_topic_with_an_open_pull_request_is_refused(self) -> None:
        pull = {"number": 49, "title": "ci: Add CodSpeed CPU benchmarks", "headRefName": "x/y"}
        with (
            mock.patch.object(agent, "open_pull_requests", lambda: [pull]),
            self.assertRaisesRegex(agent.Refused, "#49"),
        ):
            agent.start("codspeed-setup", False)

    def test_a_topic_that_a_worktree_covers_is_refused(self) -> None:
        self.start("units-rounding")
        with self.assertRaisesRegex(agent.Refused, "agents/units-rounding"):
            agent.start("rounding-fix", False)

    def build_in_main(self) -> Path:
        built = self.main / "target/debug"
        built.mkdir(parents=True)
        (built / "dependency.rlib").write_text("compiled")
        (built / ".cargo-lock").touch()
        return built

    @unittest.skipUnless(sys.platform == "darwin", "needs a file system that clones files")
    def test_a_new_worktree_starts_with_the_compiled_dependencies(self) -> None:
        self.build_in_main()
        tree = self.start("fit-kv-cache")
        self.assertEqual((tree / "target/debug/dependency.rlib").read_text(), "compiled")

    def test_a_build_in_progress_is_not_copied(self) -> None:
        with (self.build_in_main() / ".cargo-lock").open() as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.assertFalse((self.start("fit-kv-cache") / "target").exists())


class SyncTest(SharedRepository):
    def diverge(self, mine: str, theirs: str) -> None:
        tree = self.start("table")
        self.commit("README.md", theirs)
        agent.git("push", "-q", "origin", "HEAD:main", cwd=self.main)
        self.work_in(tree)
        self.commit("README.md", mine)

    def test_a_conflict_inside_a_generated_block_is_regenerated(self) -> None:
        self.diverge(README.replace("old", "mine"), README.replace("old", "theirs"))
        for generated in ("PROBLEMS.md", "VALIDATION.md"):
            (self.tree / generated).write_text("generated")
        commands = []

        def napkin(*command, **options) -> str:
            commands.append(command)
            return ""

        real_run = agent.run
        with mock.patch.object(
            agent, "run", lambda *c, **o: (napkin if c[0] == "cargo" else real_run)(*c, **o)
        ):
            self.call(agent.sync)
        self.assertIn(("readme", "--write", "README.md", "PROBLEMS.md"), [c[-4:] for c in commands])
        self.assertNotIn("<<<<", (self.tree / "README.md").read_text())
        self.assertTrue(agent.is_ancestor(agent.MAIN, agent.git("rev-parse", "HEAD")))

    def test_a_conflict_in_prose_is_left_for_the_agent(self) -> None:
        self.diverge(README.replace("prose", "mine"), README.replace("prose", "theirs"))
        with self.assertRaisesRegex(agent.Refused, "README.md"):
            agent.sync()
        self.assertIn("<<<<", (self.tree / "README.md").read_text())

    def test_a_conflict_that_reaches_past_the_block_end_is_not_guessed(self) -> None:
        mine = "a\n<!-- /napkin -->\nmine\n"
        theirs = "b\n<!-- /napkin -->\ntheirs\n"
        text = f"<!-- napkin table -->\n<<<<<<< HEAD\n{mine}=======\n{theirs}>>>>>>> main\n"
        self.assertIsNone(agent.keep_ours_inside_generated_blocks(text))


class LandTest(SharedRepository):
    def setUp(self) -> None:
        super().setUp()
        self.work_in(self.start("change"))
        self.commit("new.txt", "new")
        self.head = agent.git("rev-parse", "HEAD", cwd=self.tree)

    def land(self, *polls: tuple[str | None, str | None, str | None, str | None]) -> str:
        """Each poll is what GitHub shows for `check`, `title`, `benchmarks` and CodSpeed."""
        answers = iter(polls)

        def check_runs(commit: str) -> list[dict]:
            shown = zip(agent.CHECKS_BEFORE_LANDING, next(answers), strict=True)
            return [
                {
                    "name": name,
                    "started_at": "1",
                    "conclusion": None if state == "running" else state,
                }
                for name, state in shown
                if state
            ]

        with (
            mock.patch.object(agent, "check_runs", check_runs),
            mock.patch.object(agent, "ensure_pull_request", lambda branch: "pull request"),
            mock.patch.object(agent.time, "sleep"),
        ):
            return self.call(agent.land)

    def main_on_github(self) -> str:
        return agent.git("ls-remote", "origin", "refs/heads/main", cwd=self.tree).split()[0]

    def test_waits_for_ci_and_codspeed_then_moves_main(self) -> None:
        ok = "success"
        self.land(
            (None, None, None, None),
            (ok, None, "running", None),
            (ok, ok, ok, None),
            (ok, ok, ok, ok),
        )
        self.assertEqual(self.main_on_github(), self.head)

    def test_landing_a_second_time_changes_nothing(self) -> None:
        self.land(("success", "success", "success", "success"))
        self.assertIn("already holds", self.land())

    def test_a_red_check_keeps_main_where_it_was(self) -> None:
        with self.assertRaisesRegex(agent.Refused, "failure"):
            self.land(("failure", "success", "running", None))
        self.assertNotEqual(self.main_on_github(), self.head)

    def test_a_rejected_title_keeps_main_where_it_was(self) -> None:
        with self.assertRaisesRegex(agent.Refused, "title: failure"):
            self.land(("success", "failure", "success", "success"))
        self.assertNotEqual(self.main_on_github(), self.head)

    def test_a_codspeed_regression_keeps_main_where_it_was(self) -> None:
        with self.assertRaisesRegex(agent.Refused, "CodSpeed Performance Analysis: failure"):
            self.land(("success", "success", "success", "failure"))
        self.assertNotEqual(self.main_on_github(), self.head)

    def test_a_newer_result_replaces_an_older_one(self) -> None:
        runs = [
            {"name": "check", "started_at": "2", "conclusion": "success"},
            {"name": "check", "started_at": "1", "conclusion": "failure"},
        ]
        with mock.patch.object(agent, "check_runs", lambda commit: runs):
            self.assertEqual(agent.check_states("x", ("check",)), {"check": "success"})

    def test_a_branch_behind_main_is_refused(self) -> None:
        self.work_in(self.main)
        self.commit("other.txt", "other")
        agent.git("push", "-q", "origin", "HEAD:main", cwd=self.main)
        self.work_in(self.main.with_name("repo.worktrees") / "change")
        with self.assertRaisesRegex(agent.Refused, "sync"):
            self.land()


class FinishTest(SharedRepository):
    def test_unlanded_commits_are_never_deleted(self) -> None:
        self.work_in(self.start("change"))
        self.commit("new.txt", "new")
        with self.assertRaisesRegex(agent.Refused, "not on main"):
            agent.finish("change")
        self.assertTrue(self.tree.exists())

    def test_unsaved_files_are_never_deleted(self) -> None:
        tree = self.start("change")
        (tree / "notes.txt").write_text("unsaved")
        with self.assertRaisesRegex(agent.Refused, "uncommitted"):
            agent.finish("change")

    def test_a_landed_worktree_is_removed_with_its_branch(self) -> None:
        tree = self.start("change")
        self.call(agent.finish, "change")
        self.assertFalse(tree.exists())
        self.assertEqual(agent.git("branch", "--list", "agents/*", cwd=self.main), "")


class ReadingTest(unittest.TestCase):
    def test_shared_files_name_every_owner(self) -> None:
        changes = {"agents/a": ["x", "y"], "agents/b": ["y"]}
        self.assertEqual(
            agent.files_in_more_than_one_place(changes), {"y": ["agents/a", "agents/b"]}
        )

    def test_hook_output_keeps_only_what_failed(self) -> None:
        output = "cargo fmt......Passed\ncheck yaml.....(no files to check)Skipped\nclippy.....Failed\nerror: x"
        self.assertEqual(agent.only_failures(output), "clippy.....Failed\nerror: x")

    def test_an_actions_log_ends_where_the_job_failed(self) -> None:
        stamp = "2026-12-25T16:19:14.2462635Z "
        log = f"{stamp}\x1b[31merror\x1b[0m: bad\n{stamp}##[error]exit 1\n{stamp}Post job cleanup."
        self.assertEqual(agent.failure_lines(log), "error: bad\n##[error]exit 1")


class CimsTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        ssh = self.home / "ssh"
        ssh.write_text(
            '#!/bin/sh\nshift\nif [ "$1" = bash ]; then exec bash -s; fi\nexec sh -c "$*"\n'
        )
        ssh.chmod(0o755)
        self.enterContext(mock.patch.object(cims, "SSH", (str(ssh),)))
        self.enterContext(mock.patch.object(cims, "BASE", f'base="{self.home}/scratch"'))
        self.evidence = self.home / "run-1"
        (self.evidence / "nested").mkdir(parents=True)
        (self.evidence / "nested" / "raw.json").write_text("{}")

    @unittest.skipUnless(sys.platform == "linux", "the server side needs GNU sha256sum")
    def test_a_stored_folder_comes_back_with_matching_checksums(self) -> None:
        self.assertEqual(cims.put(self.evidence), 0)
        with contextlib.redirect_stdout(io.StringIO()):
            cims.get("run-1", self.home / "back")
        self.assertEqual((self.home / "back/run-1/nested/raw.json").read_text(), "{}")

    @unittest.skipUnless(sys.platform == "linux", "the server side needs GNU sha256sum")
    def test_a_stored_name_is_never_overwritten(self) -> None:
        self.assertEqual(cims.put(self.evidence), 0)
        self.assertNotEqual(cims.put(self.evidence), 0)

    def test_names_that_would_leave_the_store_are_refused(self) -> None:
        for name in ("..", ".hidden", "a/b", "a b", "$(id)", ""):
            with self.subTest(name), self.assertRaises(SystemExit):
                cims.stored(name)

    def test_a_closed_connection_stops_before_any_login(self) -> None:
        closed = subprocess.CompletedProcess([], 255)
        with (
            mock.patch.object(cims.subprocess, "run", return_value=closed) as run,
            self.assertRaisesRegex(SystemExit, "connect.sh"),
        ):
            cims.require_connection()
        self.assertEqual(run.call_args.args[0][:3], ["ssh", "-O", "check"])


if __name__ == "__main__":
    unittest.main()
