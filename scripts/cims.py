#!/usr/bin/env -S uv run --no-config --no-project --python 3.13 --script
"""Runs heavy jobs on a shared Linux server, and stores large files there.

Usage:
    scripts/cims.py run -- cargo test --workspace --locked
    scripts/cims.py run --detach -- 'for i in $(seq 100); do cargo test -q || exit; done'
    scripts/cims.py wait | logs | stop
    scripts/cims.py put target/evidence/2026-12-25-h100     then: get NAME, ls
    scripts/cims.py clean                                   this branch's files there

The server is the ssh host `linserv`, or $NAPKIN_CIMS_HOST. This script never
logs in. Without an open connection it stops, because a login needs the owner
to approve a Duo push: the personal `cims` skill's connect.sh does that.

Each branch has one folder on the server, so a second run only rebuilds what
changed, and one job at a time. Files that .gitignore names are never uploaded.
The server scans every program before its first launch, so it suits long
computations better than launching many small programs.
Everything is under /scratch, which is not backed up: `put` is for a second
copy, never the only one. A stored name is never overwritten.
"""

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOST = os.environ.get("NAPKIN_CIMS_HOST", "linserv")
MAX_WORKERS = 32
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=no")
BASE = 'base="/scratch/$USER/napkin-math-gpu"'
LOG_LINES_ON_FAILURE = 80

TOOLCHAIN = f"""
export RUSTUP_HOME="$base/tools/rustup" CARGO_HOME="$base/tools/cargo"
export UV_CACHE_DIR="$base/tools/uv-cache" UV_PYTHON_INSTALL_DIR="$base/tools/python"
export PREK_HOME="$base/tools/prek"
export CARGO_BUILD_JOBS={MAX_WORKERS} RUST_TEST_THREADS={MAX_WORKERS}
export PATH="$CARGO_HOME/bin:$base/tools/bin:$PATH"
"""

INSTALL_TOOLS = """
mkdir -p "$base/tools"
exec 9>"$base/tools/lock"
flock 9
if ! [ -x "$CARGO_HOME/bin/rustup" ]; then
  curl -fsSL https://sh.rustup.rs | \\
    env RUSTUP_INIT_SKIP_PATH_CHECK=yes sh -s -- -y -q --no-modify-path --default-toolchain none
fi
if ! [ -x "$base/tools/bin/uv" ]; then
  curl -fsSL https://astral.sh/uv/install.sh | \\
    env UV_INSTALL_DIR="$base/tools/bin" UV_NO_MODIFY_PATH=1 sh
fi
rustup toolchain install
exec 9>&-
"""


def remote(script: str, **options) -> subprocess.CompletedProcess:
    body = f"set -euo pipefail\n{BASE}\n{script}"
    return subprocess.run([*SSH, HOST, "bash", "-s"], input=body, text=True, **options)


def require_connection() -> None:
    if subprocess.run(["ssh", "-O", "check", HOST], capture_output=True).returncode:
        sys.exit(
            f"cims: no open connection to {HOST}; load the `cims` skill and run its connect.sh"
        )


def branch_folder() -> str:
    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    if not branch:
        sys.exit("cims: check out a branch first; its name is the folder on the server")
    return re.sub(r"[^a-z0-9]+", "-", branch.lower()).strip("-")


def locations(folder: str) -> str:
    return f'work="$base/work/{folder}" job="$base/jobs/{folder}" session="napkin-{folder}"\n'


def job_script(folder: str, command: str) -> str:
    return "\n".join(
        (
            "#!/bin/bash",
            "set -euo pipefail",
            BASE,
            locations(folder),
            TOOLCHAIN,
            'cd "$work"',
            INSTALL_TOOLS,
            "[ -d .git ] || git init -q",
            "git add -A",
            command,
            "",
        )
    )


def upload(folder: str) -> None:
    address = remote(f'mkdir -p "$base/work/{folder}"; printf %s "$base"', capture_output=True)
    if address.returncode:
        sys.exit(f"cims: cannot create the folder on {HOST}: {address.stderr.strip()}")
    target = f"{HOST}:{address.stdout}/work/{folder}/"
    rules = ("--exclude=/.git", "--exclude=/.venv", "--exclude=.DS_Store", "--filter=:- .gitignore")
    subprocess.run(
        ["rsync", "-az", "--delete", "-e", shlex.join(SSH), *rules, f"{ROOT}/", target], check=True
    )


def run(command: str, detach: bool) -> int:
    folder = branch_folder()
    here = locations(folder)
    if not remote(here + 'tmux has-session -t "=$session"', capture_output=True).returncode:
        sys.exit("cims: this branch already has a job running; use wait, logs or stop")
    upload(folder)
    started = remote(
        f"""{here}
mkdir -p "$job"
rm -f "$job/exit_code"
printf %s {shlex.quote(job_script(folder, command))} > "$job/run.sh"
tmux new-session -d -s "$session" \\
  "bash '$job/run.sh' > '$job/log' 2>&1; echo \\$? > '$job/exit_code'"
"""
    )
    if started.returncode or detach:
        return started.returncode
    return wait(folder)


def wait(folder: str) -> int:
    done = remote(
        f"""{locations(folder)}
while tmux has-session -t "=$session" 2>/dev/null; do sleep 2; done
cat "$job/exit_code" 2>/dev/null || echo killed
""",
        capture_output=True,
    )
    code = done.stdout.strip()
    if not code:
        sys.exit(f"cims: lost the connection; the job goes on. {done.stderr.strip()}")
    if code == "0":
        logs(folder, 5)
        return 0
    logs(folder, LOG_LINES_ON_FAILURE)
    print(f"cims: the job ended with {code}", file=sys.stderr)
    return int(code) if code.isdigit() else 1


def logs(folder: str, lines: int) -> int:
    return remote(f'{locations(folder)}tail -n {lines} "$job/log"').returncode


def stored(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        sys.exit(f"cims: {name!r} cannot be a stored name; use letters, digits, '.', '_' and '-'")
    return f'item="$base/store/{name}"\n'


def put(path: Path) -> int:
    if not path.exists():
        sys.exit(f"cims: {path} does not exist")
    here = stored(path.resolve().name)
    whole_folder = path.is_dir()
    inside, member = (path, ".") if whole_folder else (path.resolve().parent, path.resolve().name)
    pack = subprocess.Popen(
        ["tar", "--no-xattrs", "-C", str(inside), "-cf", "-", member],
        stdout=subprocess.PIPE,
        env=os.environ | {"COPYFILE_DISABLE": "1"},
    )
    receive = f"""set -euo pipefail
{BASE}
{here}
if [ -e "$item" ]; then echo "cims: that name is already stored; rename yours" >&2; exit 1; fi
mkdir -p "$base/store" "$base/incoming"
partial=$(mktemp -d "$base/incoming/XXXXXX")
trap 'rm -rf "$partial"' EXIT
mkdir "$partial/item"
cd "$partial/item"
tar -xf -
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$partial/sums"
mv "$partial/sums" SHA256SUMS
mv -T "$partial/item" "$item"
du -sh "$item"
"""
    sent = subprocess.run([*SSH, HOST, f"bash -c {shlex.quote(receive)}"], stdin=pack.stdout)
    return pack.wait() or sent.returncode


def get(name: str, destination: Path) -> int:
    here = stored(name)
    target = destination / name
    if target.exists():
        sys.exit(f"cims: {target} already exists")
    target.mkdir(parents=True)
    send = subprocess.Popen(
        [*SSH, HOST, f"bash -c {shlex.quote(f'{BASE}; {here} tar -C "$item" -cf - .')}"],
        stdout=subprocess.PIPE,
    )
    unpacked = subprocess.run(["tar", "-xf", "-", "-C", str(target)], stdin=send.stdout).returncode
    if send.wait() or unpacked:
        sys.exit(f"cims: could not fetch {name}; {target} is incomplete")
    checked = subprocess.run(
        ["shasum", "-a", "256", "-c", "--quiet", "SHA256SUMS"], cwd=target
    ).returncode
    if checked:
        sys.exit(f"cims: {target} does not match its checksums")
    print(target)
    return 0


def ls() -> int:
    return remote(
        'mkdir -p "$base/store"; cd "$base/store"; du -sh -- * 2>/dev/null || true'
    ).returncode


def stop(folder: str) -> int:
    return remote(f'{locations(folder)}tmux kill-session -t "=$session"').returncode


def clean(folder: str) -> int:
    return remote(
        f"""{locations(folder)}
if tmux has-session -t "=$session" 2>/dev/null; then echo "cims: stop the job first" >&2; exit 1; fi
rm -rf "$work" "$job"
"""
    ).returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run")
    running.add_argument("--detach", action="store_true")
    running.add_argument("job", nargs="+")
    commands.add_parser("wait")
    commands.add_parser("logs").add_argument("--lines", type=int, default=LOG_LINES_ON_FAILURE)
    commands.add_parser("stop")
    commands.add_parser("clean")
    commands.add_parser("put").add_argument("path", type=Path)
    getting = commands.add_parser("get")
    getting.add_argument("name")
    getting.add_argument("--into", type=Path, default=ROOT / "target/cims")
    commands.add_parser("ls")
    args = parser.parse_args()
    require_connection()
    match args.command:
        case "run":
            one_shell_line = len(args.job) == 1
            return run(args.job[0] if one_shell_line else shlex.join(args.job), args.detach)
        case "wait":
            return wait(branch_folder())
        case "logs":
            return logs(branch_folder(), args.lines)
        case "stop":
            return stop(branch_folder())
        case "clean":
            return clean(branch_folder())
        case "put":
            return put(args.path)
        case "get":
            return get(args.name, args.into)
        case _:
            return ls()


if __name__ == "__main__":
    sys.exit(main())
