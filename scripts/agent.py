#!/usr/bin/env -S uv run --no-config --no-project --python 3.13 --script
"""Lets several agents work on this repository at once without colliding.

Usage:
    scripts/agent.py status              who is changing what, and is main green
    scripts/agent.py start TOPIC         own worktree and agents/TOPIC branch from origin/main
    scripts/agent.py check [--cims]      the hooks on your changed files; --cims runs all of them there
    scripts/agent.py sync                merge origin/main and regenerate the generated blocks
    scripts/agent.py feedback [REF]      failed checks, CodSpeed and review comments for a commit
    scripts/agent.py land                pull request, wait for CI and CodSpeed, fast-forward main
    scripts/agent.py finish TOPIC        remove a landed worktree and its branches

`start` refuses a topic that an open pull request or worktree already covers:
two agents once built the same CodSpeed setup (#49 and #50) six minutes apart.
`land` does nothing when main already holds your commit. It opens a pull request
because CodSpeed compares a branch with main only there; a push straight to
main is measured after the slowdown has landed. Nobody has to review it, and
GitHub marks it merged when main reaches its commit.
"""

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
MAIN = "origin/main"
REQUIRED_CHECK = "check"
CHECKS_BEFORE_LANDING = (REQUIRED_CHECK, "title", "benchmarks", "CodSpeed Performance Analysis")
CI_POLL_S = 5
CI_TIMEOUT_S = 15 * 60
FAILURE_LOG_LINES = 60
PARTLY_GENERATED = ("README.md", "PROBLEMS.md")
FULLY_GENERATED = ("VALIDATION.md",)
NAPKIN = ("cargo", "run", "-q", "--locked", "-p", "napkin", "--")
COPY_ON_WRITE = ("cp", "-cRp") if sys.platform == "darwin" else ("cp", "-Rp", "--reflink=always")
WORDS_IN_EVERY_TOPIC = {"add", "fix", "the", "for", "and", "napkin", "agents", "update", "main"}


class Refused(Exception):
    """The command stopped before changing anything; the message says what to do."""


class Worktree(NamedTuple):
    path: Path
    branch: str


def environment() -> dict[str, str]:
    """This process's environment without the variables git sets for its hooks."""
    return {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}


def attempt(command: tuple[str, ...], cwd: Path | None) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, cwd=cwd or ROOT, env=environment(), capture_output=True, text=True
    )


def run(*command: str, cwd: Path | None = None) -> str:
    done = attempt(command, cwd)
    if done.returncode:
        raise Refused(f"`{' '.join(command)}` failed:\n{(done.stderr or done.stdout).strip()}")
    return done.stdout.strip()


def git(*args: str, cwd: Path | None = None) -> str:
    return run("git", *args, cwd=cwd)


def succeeds(*command: str) -> bool:
    return attempt(command, None).returncode == 0


def gh_json(*args: str) -> list | dict:
    return json.loads(run("gh", *args))


def repository() -> str:
    return run("gh", "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner")


def is_ancestor(commit: str, of: str) -> bool:
    return succeeds("git", "merge-base", "--is-ancestor", commit, of)


def worktrees() -> list[Worktree]:
    found = []
    for entry in git("worktree", "list", "--porcelain").split("\n\n"):
        fields = dict(line.partition(" ")[::2] for line in entry.splitlines())
        branch = fields.get("branch", "(detached)").removeprefix("refs/heads/")
        found.append(Worktree(Path(fields["worktree"]), branch))
    return found


def changed_files(tree: Path) -> list[str]:
    base = git("merge-base", MAIN, "HEAD", cwd=tree)
    tracked = git("diff", "--name-only", "--diff-filter=d", base, cwd=tree).splitlines()
    untracked = git("ls-files", "--others", "--exclude-standard", cwd=tree).splitlines()
    return sorted({*tracked, *untracked})


def open_pull_requests() -> list[dict]:
    return gh_json("pr", "list", "--json", "number,title,headRefName,files,mergeable")


def words(text: str) -> set[str]:
    found = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {word for word in found if len(word) > 2} - WORDS_IN_EVERY_TOPIC


def overlapping_work(topic: str, pulls: list[dict], trees: list[Worktree]) -> list[str]:
    wanted = words(topic)
    covered = [
        f"#{pull['number']} {pull['title']} ({pull['headRefName']})"
        for pull in pulls
        if wanted & words(f"{pull['title']} {pull['headRefName']}")
    ]
    return covered + [
        f"{tree.path} ({tree.branch})" for tree in trees if wanted & words(tree.branch)
    ]


def files_in_more_than_one_place(changes: dict[str, list[str]]) -> dict[str, list[str]]:
    owners = defaultdict(list)
    for owner, files in changes.items():
        for file in files:
            owners[file].append(owner)
    return {file: who for file, who in sorted(owners.items()) if len(who) > 1}


def reuse_newest_build(tree: Path, others: list[Worktree]) -> None:
    """Gives a new worktree the compiled dependencies of the last one that built.

    Cargo locks `.cargo-lock` while it writes a build directory, so a build in
    progress is left alone. It rebuilds this workspace's own crates, because
    their paths differ.
    """
    locks = [other.path / "target/debug/.cargo-lock" for other in others]
    built = [lock for lock in locks if lock.exists()]
    for lock in sorted(built, key=lambda lock: lock.parent.stat().st_mtime, reverse=True):
        with lock.open() as held:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            target = tree / "target"
            target.mkdir()
            copied = attempt((*COPY_ON_WRITE, str(lock.parent), str(target / "debug")), None)
            if copied.returncode:
                shutil.rmtree(target)
            return


def start(topic: str, despite_overlap: bool) -> None:
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", topic):
        raise Refused("name the topic in lowercase words joined by hyphens, e.g. fit-kv-cache")
    git("fetch", "-q", "--prune", "origin")
    overlap = overlapping_work(topic, open_pull_requests(), worktrees())
    if overlap and not despite_overlap:
        raise Refused(
            "this may already be in progress:\n  "
            + "\n  ".join(overlap)
            + "\nRead it first. To work on something different, add --despite-overlap."
        )
    existing = worktrees()
    main_checkout = existing[0].path
    path = main_checkout.with_name(f"{main_checkout.name}.worktrees") / topic
    git("worktree", "add", "-q", "--no-track", "-b", f"agents/{topic}", str(path), MAIN)
    reuse_newest_build(path, existing)
    print(f"cd {path}")


def status() -> None:
    git("fetch", "-q", "--prune", "origin")
    changes = {}
    for tree in worktrees():
        files = changed_files(tree.path)
        dirty = len(git("status", "--porcelain", cwd=tree.path).splitlines())
        behind = git("rev-list", "--count", f"HEAD..{MAIN}", cwd=tree.path)
        print(f"{tree.branch}  {tree.path}")
        print(
            f"  {len(files)} files differ from main, {dirty} uncommitted, {behind} commits behind"
        )
        changes[tree.branch] = files
    for pull in open_pull_requests():
        print(f"#{pull['number']} {pull['title']}  {pull['mergeable'].lower()}")
        changes.setdefault(pull["headRefName"], [file["path"] for file in pull["files"]])
    shared = files_in_more_than_one_place(changes)
    if shared:
        print("changed in more than one place:")
    for file, owners in shared.items():
        print(f"  {file}: {', '.join(owners)}")
    main_state = check_states(git("rev-parse", MAIN), (REQUIRED_CHECK,))[REQUIRED_CHECK]
    print(f"main {git('rev-parse', '--short', MAIN)}: {main_state}")


def only_failures(hook_output: str) -> str:
    return "\n".join(
        line
        for line in hook_output.splitlines()
        if not re.search(r"\.{3,}(\(.*\))?(Passed|Skipped)$", line)
    ).strip()


def check(on_cims: bool) -> None:
    if on_cims:
        hooks = "uv run --only-dev --locked prek run --all-files"
        command = [sys.executable, str(ROOT / "scripts/cims.py"), "run", "--", hooks]
        raise SystemExit(subprocess.run(command, cwd=ROOT, env=environment()).returncode)
    files = changed_files(ROOT)
    if not files:
        print("nothing differs from main")
        return
    hooks = ("uv", "run", "--only-dev", "--locked", "prek", "run", "--files", *files)
    done = attempt(hooks, None)
    if done.returncode:
        print(only_failures(done.stdout + done.stderr))
        raise SystemExit(done.returncode)
    print(f"every hook passes on {len(files)} files")


def keep_ours_inside_generated_blocks(text: str) -> str | None:
    """The merged text, or None when a conflict touches hand-written lines.

    The kept side does not matter: `napkin readme --write` rewrites every block.
    """
    merged = []
    in_block = False
    side = None
    for line in text.splitlines(keepends=True):
        if line.startswith("<<<<<<< "):
            if not in_block:
                return None
            side = "ours"
        elif side and line.startswith("======="):
            side = "theirs"
        elif side and line.startswith(">>>>>>> "):
            side = None
        elif side and "<!--" in line:
            return None
        elif side != "theirs":
            if line.strip().startswith("<!-- napkin "):
                in_block = True
            elif line.strip() == "<!-- /napkin -->":
                in_block = False
            merged.append(line)
    return "".join(merged)


def sync() -> None:
    if git("status", "--porcelain", "--untracked-files=no"):
        raise Refused("commit your changes first")
    git("fetch", "-q", "origin")
    if is_ancestor(MAIN, "HEAD"):
        print("already up to date with main")
        return
    if succeeds("git", "merge", "--no-edit", MAIN):
        print("merged main; run scripts/agent.py check")
        return
    by_hand = []
    for name in git("diff", "--name-only", "--diff-filter=U").splitlines():
        path = ROOT / name
        if name in FULLY_GENERATED:
            git("checkout", "--theirs", "--", name)
        elif name in PARTLY_GENERATED and (
            merged := keep_ours_inside_generated_blocks(path.read_text())
        ):
            path.write_text(merged)
        else:
            by_hand.append(name)
            continue
        git("add", name)
    if by_hand:
        raise Refused(
            "resolve these, `git add` them, then run `git commit --no-edit`:\n  "
            + "\n  ".join(by_hand)
        )
    run(*NAPKIN, "readme", "--write", *PARTLY_GENERATED)
    run(*NAPKIN, "validate", "--write", *FULLY_GENERATED)
    git("add", *PARTLY_GENERATED, *FULLY_GENERATED)
    git("commit", "--no-edit")
    print("merged main and regenerated the conflicting blocks; run scripts/agent.py check")


def check_runs(commit: str) -> list[dict]:
    pages = gh_json(
        "api", "--paginate", "--slurp", f"repos/{repository()}/commits/{commit}/check-runs"
    )
    return [item for page in pages for item in page["check_runs"]]


def check_states(commit: str, names: tuple[str, ...]) -> dict[str, str]:
    """The newest state of each named check, "missing" before it first appears."""
    states = dict.fromkeys(names, "missing")
    for item in sorted(check_runs(commit), key=lambda item: item["started_at"] or ""):
        if item["name"] in states:
            states[item["name"]] = item["conclusion"] or "pending"
    return states


def readable(markdown: str) -> str:
    without_tags = re.sub(r"<!--.*?-->|<[^>]+>|!?\[[^\]]*\]\([^)]*\)", "", markdown, flags=re.S)
    return "\n".join(line.rstrip() for line in without_tags.splitlines() if line.strip(" -"))


def failure_lines(log: str) -> str:
    """The end of a GitHub Actions log, up to where the job failed."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", log)
    lines = [re.sub(r"^\ufeff?\d{4}-\d\d-\d\dT\S+Z ?", "", line) for line in plain.splitlines()]
    ends = [index for index, line in enumerate(lines) if line.startswith("##[error]")]
    if ends:
        lines = lines[: ends[-1] + 1]
    return only_failures("\n".join(lines[-FAILURE_LOG_LINES:]))


def feedback(ref: str) -> None:
    git("fetch", "-q", "origin")
    commit = git("rev-parse", ref)
    repo = repository()
    for item in sorted(check_runs(commit), key=lambda item: item["name"]):
        verdict = item["conclusion"] or item["status"]
        print(f"{verdict:<10} {item['name']}")
        summary = readable(item["output"]["summary"] or "")
        if item["app"]["slug"] == "codspeed" and summary:
            print(f"{summary}\n{item['details_url']}")
        elif verdict == "failure" and item["app"]["slug"] == "github-actions":
            logs = f"repos/{repo}/actions/jobs/{item['id']}/logs"
            print(failure_lines(run("gh", "api", "--allow-escape-sequences", logs)))
        elif verdict == "failure":
            print(f"{summary}\n{item['details_url']}")
    for pull in gh_json("api", f"repos/{repo}/commits/{commit}/pulls"):
        number = pull["number"]
        for note in gh_json("api", f"repos/{repo}/pulls/{number}/comments"):
            line = note["line"] or note["original_line"]
            print(f"#{number} {note['user']['login']} on {note['path']}:{line}")
            print(readable(note["body"]))
        for review in gh_json("api", f"repos/{repo}/pulls/{number}/reviews"):
            if review["body"]:
                print(f"#{number} {review['user']['login']} {review['state'].lower()}")
                print(readable(review["body"]))


def ensure_pull_request(branch: str) -> str:
    found = gh_json("pr", "list", "--head", branch, "--base", "main", "--json", "url")
    if found:
        return found[0]["url"]
    title = git("log", "-1", "--format=%s")
    body = git("log", "--reverse", "--format=### %s%n%n%b", f"{MAIN}..HEAD")
    create = ("gh", "pr", "create", "--base", "main", "--head", branch)
    return run(*create, "--title", title, "--body", body).splitlines()[-1]


def wait_until_checks_pass(commit: str) -> None:
    deadline = time.monotonic() + CI_TIMEOUT_S
    while True:
        states = check_states(commit, CHECKS_BEFORE_LANDING)
        waiting = [name for name, state in states.items() if state in ("missing", "pending")]
        failed = [
            f"{name}: {state}"
            for name, state in states.items()
            if name not in waiting and state != "success"
        ]
        if failed:
            raise Refused(f"{', '.join(failed)}; run scripts/agent.py feedback")
        if not waiting:
            return
        if time.monotonic() > deadline:
            raise Refused(f"still waiting for {', '.join(waiting)}; run land again to keep waiting")
        time.sleep(CI_POLL_S)


def land() -> None:
    branch = git("branch", "--show-current")
    if not branch.startswith("agents/"):
        raise Refused(f"{branch or 'a detached HEAD'} is not an agents/ branch; CI would not run")
    if git("status", "--porcelain"):
        raise Refused("commit or remove these first:\n" + git("status", "--short"))
    git("fetch", "-q", "origin")
    commit = git("rev-parse", "HEAD")
    if is_ancestor(commit, MAIN):
        print(f"main already holds {commit[:7]}")
        return
    if not is_ancestor(MAIN, commit):
        raise Refused("main moved on; run scripts/agent.py sync, then check, then land")
    git("push", "-q", "--set-upstream", "origin", branch)
    print(ensure_pull_request(branch))
    wait_until_checks_pass(commit)
    git("push", "-q", "origin", f"{commit}:refs/heads/main")
    print(f"main is now {commit[:7]}")


def finish(topic: str) -> None:
    branch = f"agents/{topic}"
    git("fetch", "-q", "--prune", "origin")
    tree = next((tree for tree in worktrees() if tree.branch == branch), None)
    if tree is None:
        raise Refused(f"no worktree has {branch} checked out")
    if git("status", "--porcelain", cwd=tree.path):
        raise Refused(f"{tree.path} has uncommitted work")
    if not is_ancestor(branch, MAIN):
        raise Refused(f"{branch} has commits that are not on main")
    remote = f"origin/{branch}"
    on_github = succeeds("git", "rev-parse", "--verify", "-q", remote)
    if on_github and not is_ancestor(remote, MAIN):
        raise Refused(f"{remote} has commits that are not on main")
    main_checkout = worktrees()[0].path
    git("worktree", "remove", str(tree.path), cwd=main_checkout)
    git("branch", "-D", branch, cwd=main_checkout)
    if on_github:
        git("push", "-q", "origin", "--delete", branch, cwd=main_checkout)
    print(f"removed {tree.path} and {branch}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    starting = commands.add_parser("start")
    starting.add_argument("topic")
    starting.add_argument("--despite-overlap", action="store_true")
    checking = commands.add_parser("check")
    checking.add_argument("--cims", action="store_true")
    commands.add_parser("sync")
    commands.add_parser("feedback").add_argument("ref", nargs="?", default="HEAD")
    commands.add_parser("land")
    commands.add_parser("finish").add_argument("topic")
    args = parser.parse_args()
    try:
        match args.command:
            case "status":
                status()
            case "start":
                start(args.topic, args.despite_overlap)
            case "check":
                check(args.cims)
            case "sync":
                sync()
            case "feedback":
                feedback(args.ref)
            case "land":
                land()
            case "finish":
                finish(args.topic)
    except Refused as reason:
        sys.exit(f"agent: {reason}")


if __name__ == "__main__":
    main()
