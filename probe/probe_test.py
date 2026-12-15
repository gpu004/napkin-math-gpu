import asyncio, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path
import pytest
from modal._serialization import deserialize_data_format, serialize_data_format
from modal_proto import api_pb2
import test.conftest as cf

cf.VALID_GPU_TYPES += ["H100!", "B200", "B300"]
SRC = os.environ["GITHUB_WORKSPACE"]
W = Path("/tmp/w")
HEAD = "2c49902f752238407843294748b24c56e08bae6c"
MAIN = "2898427250dafd951d5119c670ef9421e8b29c03"
CT_PY = str(W / "ct-venv/bin/python")
CT = W / "ct"
PROFILE = None


def sh(*a, cwd=None, env=None, check=True):
    return subprocess.run(a, cwd=cwd, env=env, check=check, capture_output=True, text=True).stdout


def repo(name, bench_from=HEAD):
    r = W / name
    if r.exists():
        shutil.rmtree(r)
    sh("git", "clone", "-q", SRC, str(r))
    sh("git", "config", "user.email", "a@b", cwd=r); sh("git", "config", "user.name", "a", cwd=r)
    sh("git", "checkout", "-q", "-B", "main", MAIN, cwd=r)
    sh("git", "checkout", "-q", "-B", "work", HEAD, cwd=r)
    if bench_from != HEAD:
        (r / "modal/bench.py").write_text(sh("git", "show", f"{bench_from}:modal/bench.py", cwd=r))
        sh("git", "commit", "-qam", "swap launcher", cwd=r)
    return r


class Srv:
    def __init__(self, servicer, credentials):
        self.s, self.cred = servicer, credentials
        self.calls, self.containers = [], []
        self.reply = self.canned
        servicer.function_body(self.body)
        self.tmp = W / "tmpdir"
        shutil.rmtree(self.tmp, ignore_errors=True); self.tmp.mkdir()

    def canned(self, name, args):
        if name.startswith("ab_"):
            run = json.loads((Path(SRC) / "profiles/h100.measured.json").read_text())
            return {"host": {"cloud_provider": "C", "region": "R", "task_id": "ta-1", "gpu_uuids": ["GPU-1", "GPU-2"]},
                    "runs": [{"exit_code": 0, "stdout": json.dumps(run), "stderr": ""} for _ in args[0]]}
        if name.startswith("repeat_"):
            return {"host": {"task_id": f"ta-{len(self.calls)}"}, "measured": {"captured_at": "2026-12-15T00:00:00Z"}}
        return '{"x": 1}\n'

    async def body(self, *args, **kw):
        fid = list(self.s.function_id_for_function_call.values())[-1]
        fdef = self.s.app_functions[fid]
        self.calls.append((fdef.function_name, args, kw))
        res = self.reply(fdef.function_name, args) if not self.reply == "container" else self.container(fid, fdef, args)
        if asyncio.iscoroutine(res):
            res = await res
        return res

    async def container(self, fid, fdef, args):
        app_id = self.s.function_id_to_app_id[fid]
        ca = api_pb2.ContainerArguments(task_id="ta-123", function_id=fid, app_id=app_id, function_def=fdef,
                                        app_layout=self.s.app_get_layout(app_id))
        p = W / "ca.bin"; p.write_bytes(ca.SerializeToString())
        inp = api_pb2.FunctionInput(args=serialize_data_format((args, {}), api_pb2.DATA_FORMAT_PICKLE), data_format=api_pb2.DATA_FORMAT_PICKLE)
        self.s.container_inputs = [
            api_pb2.FunctionGetInputsResponse(inputs=[api_pb2.FunctionGetInputsItem(input_id="in-xyz0", function_call_id="fc-123", input=inp)]),
            api_pb2.FunctionGetInputsResponse(inputs=[api_pb2.FunctionGetInputsItem(kill_switch=True)])]
        self.s.container_outputs = []
        env = {"PATH": f"{W}/fake:/usr/bin:/bin", "HOME": "/tmp", "PYTHONPATH": str(CT / "root"), "MODAL_SERVER_URL": self.s.container_addr,
               "MODAL_TASK_ID": "ta-123", "MODAL_IS_REMOTE": "1", "MODAL_CONTAINER_ARGUMENTS_PATH": str(p),
               "MODAL_CLOUD_PROVIDER": "CLOUD_X", "MODAL_REGION": "reg-1"}
        proc = await asyncio.create_subprocess_exec(CT_PY, "-m", "modal._container_entrypoint", cwd=CT / "root", env=env,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try: out, err = await asyncio.wait_for(proc.communicate(), 12)
        except asyncio.TimeoutError:
            proc.kill(); self.containers.append(dict(rc="timeout", status="-", exc="", out="")); from modal.exception import FunctionTimeoutError; raise FunctionTimeoutError("Task's current input hit its timeout")
        items = [i for r in self.s.container_outputs for i in r.outputs]
        self.containers.append(dict(fn=fdef.function_name, impl=fdef.implementation_name, module=fdef.module_name, rc=proc.returncode,
                                    out=out.decode(errors="replace"), err=err.decode(errors="replace"), n=len(items)))
        r = items[0].result
        self.containers[-1]["status"] = r.status; self.containers[-1]["exc"] = r.exception[:300]
        if r.status != api_pb2.GenericResult.GENERIC_STATUS_SUCCESS:
            raise RuntimeError("container: " + r.exception)
        assert r.WhichOneof("data_oneof") == "data", r.WhichOneof("data_oneof")
        self.containers[-1]["bytes"] = len(r.data)
        return deserialize_data_format(r.data, items[0].data_format, None)

    def env(self, extra={}):
        return {"PATH": f"{W}/fake:" + os.environ["PATH"], "HOME": "/tmp/w", "MODAL_SERVER_URL": self.s.client_addr, "MODAL_TOKEN_ID": self.cred[0],
                "MODAL_TOKEN_SECRET": self.cred[1], "MODAL_ENVIRONMENT": "main", "TMPDIR": str(self.tmp), "COLUMNS": "400", **extra}

    def reset(self):
        self.s.images.clear(); self.s.app_functions.__init__(); self.calls.clear(); self.containers.clear()
        self.s.function_id_for_function_call.clear()

    def popen(self, argv, cwd, extra={}):
        return subprocess.Popen([sys.executable, "-m", "modal.cli.entry_point", "run", *argv], cwd=cwd, env=self.env(extra),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def run(self, argv, cwd, extra={}):
        self.reset()
        p = self.popen(argv, cwd, extra)
        out, _ = p.communicate(timeout=200)
        return p.returncode, out

    def left(self):
        return [p.name for p in self.tmp.glob("napkin-ab-*")]

    def chain(self, image_id):
        im = self.s.images[image_id]; res = []
        for b in im.base_images:
            res += self.chain(b.image_id)
        mount = dict(sorted(self.s.mount_contents.get(im.context_mount_id, {}).items()))
        return [*res, (list(im.dockerfile_commands), mount)]

    def functions(self):
        out = {}
        for f in self.s.app_functions.values():
            t = re.sub(r"\b(mo|im|fu|ap|sc|st)-\d+", r"\1-N", str(f))
            out[f.function_name] = (t, f.timeout_secs, f.startup_timeout_secs, f.image_id)
        return out


@pytest.fixture
def srv(servicer, credentials):
    f = W / "fake"; f.mkdir(exist_ok=True)
    write_exec(f / "nvidia-smi", "#!/bin/sh\necho GPU-b; echo GPU-a\n")
    write_exec(f / "cargo", f'#!/bin/sh\necho "$PWD :: $@" >> {W}/cargo.log\n')
    shutil.rmtree(CT, ignore_errors=True); (CT / "root").mkdir(parents=True)
    return Srv(servicer, credentials)


def write_exec(p, t):
    p.write_text(t); p.chmod(0o755)


def fake_bench(script_by_count=""):
    """Both binaries log argv, then print the profile unless the case overrides."""
    (W / "bench.log").unlink(missing_ok=True)
    for side in ("app", "base"):
        write_exec(Path(f"/{side}/target/release/napkin-bench"),
                   f'#!/bin/bash\necho "$0 $@" >> {W}/bench.log\nn=$(wc -l < {W}/bench.log)\necho "progress μs run $n" >&2\n{script_by_count}\ncat {SRC}/profiles/h100.measured.json\n')


def tail(out, n=6):
    return " | ".join(re.sub(r"\s+", " ", l).strip(" │") for l in out.strip().splitlines()[-n:] if l.strip(" │╭╰─╯"))[:700]


def xtest_1_container(srv):
    r = repo("r1"); shutil.copy(r / "modal/bench.py", CT / "root/bench.py")
    srv.reply = "container"
    for argv in (["--ab", "main"], ["--ab", "main", "--quick", "--gpu", "a100", "--ab-rounds", "1"], ["--quick"], ["--repeat", "1"]):
        fake_bench()
        rc, out = srv.run(["modal/bench.py", *argv], r)
        print("\nPROBE1", argv, "rc", rc, "calls", [(c[0]) for c in srv.calls], "timeouts", {k: v[1:3] for k, v in srv.functions().items() if k[:3] in ("ab_", "ben")})
        for c in srv.containers:
            print("PROBE1   container", c)
        print("PROBE1   bench.log", (W / "bench.log").read_text() if (W / "bench.log").exists() else None)
        ev = sorted((r / "target/evidence").rglob("*")) if (r / "target/evidence").exists() else []
        print("PROBE1   evidence", [str(p.relative_to(r)) for p in ev], "left", srv.left())
        if "--ab" in argv and rc == 0: print((ev and [p for p in ev if p.name == "report.md"][-1].read_text()))
        if rc: print(out[-3000:])
        print("PROBE1   status", sh("git", "status", "--porcelain", cwd=r).split("\n"))
        sh("git", "checkout", "-q", ".", cwd=r); shutil.rmtree(r / "target", ignore_errors=True); sh("git", "clean", "-qfd", cwd=r)


def xtest_2_same_as_main(srv):
    new, old = repo("rn"), repo("ro", MAIN)
    cases = [[], ["--quick"], ["--repeat", "2"], ["--merge-shapes"], ["--quick", "--merge-shapes"], ["--repeat", "-1"], ["--gpu", "x"],
             ["--repeat", "2", "--quick"], ["--repeat", "2", "--merge-shapes"], ["--gpu", "a100"], ["--gpu", "b300", "--quick"]]
    for dirty in (False, True):
        for argv in cases:
            got = []
            for r in (new, old):
                commit = sh("git", "rev-parse", "HEAD", cwd=r).strip()
                if dirty: (r / "crates/napkin-bench/src/stats.rs").open("a").write("// x\n")
                (W / "cargo.log").unlink(missing_ok=True)
                rc, out = srv.run(["modal/bench.py", *argv], r)
                fns = srv.functions()
                chains = {k: srv.chain(v[3]) for k, v in fns.items() if v[3] in srv.s.images}
                norm = lambda x: str(x).replace(commit, "COMMIT").replace(str(r), "ROOT")
                st = sh("git", "status", "--porcelain", "--untracked-files=all", cwd=r)
                files = {l[3:]: hashlib.sha1((r / l[3:]).read_bytes()).hexdigest() for l in st.splitlines() if (r / l[3:]).is_file()}
                cl = (W / "cargo.log").read_text() if (W / "cargo.log").exists() else ""
                tgt = sorted(str(p.relative_to(r)) for p in (r / "target").rglob("*")) if (r / "target").exists() else []
                errs = re.findall(r"(?:ValueError|RuntimeError): .*|harness_commit will be.*|Wrote .*", out)
                got.append(dict(rc=rc, calls=norm(srv.calls), chain=norm([chains[k] for k in sorted(chains)][:1]), nimg=len(srv.s.images), samechain=len({str(c) for c in chains.values()}),
                                fns=norm({k: re.sub(r"implementation.*", "", v[0]) for k, v in fns.items()}), files=files, cargo=norm(cl), tgt=tgt, errs=norm(errs)))
                sh("git", "checkout", "-q", ".", cwd=r); sh("git", "clean", "-qfdx", cwd=r)
            diff = [k for k in got[0] if got[0][k] != got[1][k]]
            print("\nPROBE2 dirty", dirty, argv, "rc", got[0]["rc"], "DIFF", diff, "calls", got[0]["calls"][:200], "files", list(got[0]["files"]), got[0]["tgt"], got[0]["cargo"][:200], got[0]["errs"][:200])
            for k in diff: print("   NEW", k, got[0][k][:1200] if isinstance(got[0][k], str) else got[0][k]); print("   OLD", k, got[1][k][:1200] if isinstance(got[1][k], str) else got[1][k])
            if not argv and not dirty:
                srv.run(["modal/bench.py"], new)
                for cmds, m in srv.chain(next(iter(srv.functions().values()))[3]): print("   LAYER", cmds, len(m), sorted(m)[:3])
                print("   FNPROTO", srv.functions()["bench_h100"][0][:1800])
                sh("git", "checkout", "-q", ".", cwd=new); sh("git", "clean", "-qfdx", cwd=new)


def xtest_3_args(srv):
    r = repo("r3")
    sh("git", "tag", "-a", "-m", "t", "annot", "main~1", cwd=r); sh("git", "branch", "-D", "extra", cwd=r, check=False)
    B = "modal/bench.py"
    cases = [[B, "--ab", "origin/agents/probe-4v-ab"], [B, "--ab", "agents/probe-4v-ab"], [B, "--ab", "main", "--ab-rounds", "18"],




             ]
    for argv in cases:
        rc, out = srv.run(argv, r)
        calls = [(c[0], (len(c[1][0]), [" ".join(x) for x in c[1][0]][:2]) if c[0].startswith("ab_") else c[1]) for c in srv.calls]
        base = [l for l in out.splitlines() if l.startswith("- Base") or l.startswith("- Head")]
        print("\nPROBE3", argv, "rc", rc, "GPU-CALLS", calls, base, "left", srv.left(), "" if rc == 0 else "ERR " + tail(out))
        sh("git", "checkout", "-q", ".", cwd=r); sh("git", "clean", "-qfdx", cwd=r)


def snap(r, env=None):
    gd = Path(sh("git", "rev-parse", "--absolute-git-dir", cwd=r).strip())
    return hashlib.sha1((gd / "index").read_bytes()).hexdigest(), sh("git", "ls-files", "-s", cwd=r), sh("git", "status", "--porcelain", cwd=r), sh("git", "diff", cwd=r), sh("git", "stash", "list", cwd=r), sh("git", "worktree", "list", cwd=r)


def xtest_4_trees(srv):
    def check(label, r, ref, argv=None, cwd=None, extra={}):
        before = snap(r)
        rc, out = srv.run(argv or ["modal/bench.py", "--ab", ref, "--ab-rounds", "1"], cwd or r, extra)
        after = snap(r)
        ch = srv.chain(srv.functions()["ab_h100"][3]) if "ab_h100" in srv.functions() else []
        mounts = {}
        for cmds, m in ch:
            m = {k: v for k, v in m.items()}
            dest = next(iter(m)).split("/")[1] + ":" + next(iter(m)).split("/")[2] if m else ""
            mounts[dest] = m
        commit = sh("git", "rev-parse", ref + "^{commit}", cwd=r).strip()
        def sha(b): return hashlib.sha256(b).hexdigest()
        problems = []
        for dest, m in mounts.items():
            if not dest: continue
            side = dest.split(":")[0]
            for name, h in m.items():
                rel = name.split("/", 2)[2]
                want = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=r, capture_output=True).stdout if side == "base" else ((r / rel).read_bytes() if (r / rel).is_file() else b"?")
                if sha(want) != h: problems.append((side, rel, name, dest))
        n = {d: len(m) for d, m in mounts.items() if d}
        ntree = {d: len(sh("git", "ls-tree", "-r", "--name-only", commit, d, cwd=r).split()) for d in ("crates", "profiles")}
        cmds = [" ".join(x[-4:]) for c in srv.calls for x in (c[1][0] if c[0].startswith("ab_") else [])][:2]
        rep = re.findall(r"^- (?:Base|Head|Both).*", out, re.M)
        print("\nPROBE4", label, "rc", rc, "unchanged", before == after, [i for i in range(len(before)) if before[i] != after[i]], "left", srv.left(), "problems", problems[:5], "n", n, "tree", ntree, cmds, rep, "" if rc == 0 else tail(out))
        return out
    r = repo("r4")
    cu = r / "crates/napkin-bench/src/cuda.rs"
    check("clean", r, "main")
    cu.write_text(cu.read_text() + "// dirty\n"); check("dirty", r, "main")
    sh("git", "add", "-A", cwd=r); check("staged-only", r, "main")
    cu.write_text(sh("git", "show", "HEAD:crates/napkin-bench/src/cuda.rs", cwd=r)); check("staged, worktree reverted", r, "HEAD")
    sh("git", "reset", "-q", "--hard", cwd=r)
    (r / "crates/napkin-bench/src/new.rs").write_text("x"); (r / "crates/__pycache__").mkdir(); (r / "crates/__pycache__/a.pyc").write_text("y"); check("untracked+ignored", r, "HEAD")
    sh("git", "clean", "-qfdx", cwd=r)
    check("subdir", r, "main", ["../modal/bench.py", "--ab", "main", "--ab-rounds", "1"], r / "crates")
    check("other cwd", r, "main", [str(r / "modal/bench.py"), "--ab", "main", "--ab-rounds", "1"], "/")
    sh("git", "worktree", "add", "-q", str(W / "wt"), "main~1", cwd=r)
    sh("git", "checkout", "-q", HEAD, "--", "modal", cwd=W / "wt")
    check("linked worktree at main~1", W / "wt", "main")
    decoy = repo("decoy"); sh("git", "checkout", "-q", "main~3", cwd=decoy)
    db = snap(decoy)
    check("GIT env", r, "main", extra={"GIT_DIR": str(decoy / ".git"), "GIT_INDEX_FILE": str(decoy / ".git/index"), "GIT_WORK_TREE": str(decoy)})
    print("PROBE4 decoy unchanged", snap(decoy) == db)
    # errors
    for label, reply in (("remote raises", "raise"),):
        def boom(name, args): raise RuntimeError("remote died")
        srv.reply = boom
        rc, out = srv.run(["modal/bench.py", "--ab", "main"], r)
        print("\nPROBE4", label, rc, tail(out), "left", srv.left(), "evidence", (r / "target").exists())
    async def slow(): await asyncio.sleep(100)
    for sig in (signal.SIGINT, signal.SIGTERM):
        srv.reply = lambda n, a: slow()
        srv.reset(); p = srv.popen(["modal/bench.py", "--ab", "main"], r)
        t = time.time()
        while not srv.calls and time.time() - t < 60: time.sleep(0.2)
        during = srv.left(); p.send_signal(sig)
        out, _ = p.communicate(timeout=100)
        print("\nPROBE4", sig, "rc", p.returncode, "during", during, "left", srv.left(), tail(out, 3))
        shutil.rmtree(srv.tmp); srv.tmp.mkdir()


def xtest_6_failures(srv):
    r = repo("r6"); shutil.copy(r / "modal/bench.py", CT / "root/bench.py")
    srv.reply = "container"
    cases = {"run 3 exits 1 with JSON": 'if [ $n = 3 ]; then cat %s/profiles/h100.measured.json; echo FAILED CHECKS >&2; exit 1; fi' % SRC,
             "run 3 killed": 'if [ $n = 3 ]; then kill -9 $$; fi',
             "run 2 exit 0 with a debug line": 'if [ $n = 2 ]; then echo "debug: hi"; fi',
             "run 2 exit 0 prints nothing": 'if [ $n = 2 ]; then exit 0; fi',
             "run 2 exit 0 prints null": 'if [ $n = 2 ]; then echo null; exit 0; fi',
             "run 2 not utf-8": "if [ $n = 2 ]; then printf '\\xff\\xfe'; fi",
             "run 1 fails": 'if [ $n = 1 ]; then echo boom >&2; exit 2; fi',
             "run 8 hangs until the function timeout": 'if [ $n = 8 ]; then exec sleep 60; fi', "nvidia-smi fails": ""}
    for label, s in cases.items():
        fake_bench(s); shutil.rmtree(r / "target", ignore_errors=True)
        if label.startswith("nvidia"): write_exec(W / "fake/nvidia-smi", "#!/bin/sh\nexit 9\n")
        rc, out = srv.run(["modal/bench.py", "--ab", "main"], r)
        runs = len((W / "bench.log").read_text().splitlines()) if (W / "bench.log").exists() else 0
        ev = {p.name: p.stat().st_size for p in sorted((r / "target").rglob("*")) if p.is_file()} if (r / "target").exists() else None
        print("\nPROBE6", label, "rc", rc, "harness runs paid for", runs, "files on disk", ev, "left", srv.left(), "::", tail(out), "CT", [(c["rc"], c["status"], c["exc"][:200], len(c["out"])) for c in srv.containers])


def xtest_7_ds_store(srv):
    r = repo("r7")
    def w(p, t="x"):
        p = r / p; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(t)
    names = ["crates/.DS_Store", "crates/napkin/.DS_Store", "crates/napkin/d/.DS_Store/inner.rs", "crates/napkin/my.DS_Store", "crates/napkin/.DS_Store2", "crates/napkin/.ds_store", "crates/napkin/.DS_Store.rs", "crates/napkin/__pycache__/m.pyc", "crates/napkin/__pycache__/.DS_Store", "crates/napkin/only/.DS_Store"]
    for group in ([names[0], names[1], names[9]], *[[n] for n in names[2:]], names):
        for n in group: w(n)
        rc, out = srv.run(["modal/bench.py", "--quick"], r)
        got = sorted(k for cmds, m in srv.chain(srv.functions()["bench_h100"][3]) for k in m if "DS_S" in k or "ds_s" in k or "pyc" in k)
        print("\nPROBE7", group, "IMAGE", got, "CHECK", [l for l in out.splitlines() if re.match(r"^(\?\?|!!| M|A )", l)] or ("clean" if "harness_commit will be" not in out else "?"), srv.calls[0][1][2] if srv.calls else None)
        sh("git", "clean", "-qfdx", cwd=r)
    w("crates/napkin/.DS_Store", "v1"); sh("git", "add", "-f", "crates", cwd=r); sh("git", "commit", "-qm", "track", cwd=r); w("crates/napkin/.DS_Store", "v2")
    rc, out = srv.run(["modal/bench.py", "--quick"], r)
    print("\nPROBE7 tracked+modified", [k for cmds, m in srv.chain(srv.functions()["bench_h100"][3]) for k in m if "DS_S" in k], srv.calls[0][1][2])
    rc, out = srv.run(["modal/bench.py", "--ab", "HEAD"], r)
    print("PROBE7 ab tracked", rc, [k for cmds, m in srv.chain(srv.functions()["ab_h100"][3]) for k in m if "DS_S" in k])


def xc(out):
    return [l.strip(" │")[:300] for l in out.splitlines() if re.search(r"(Error|Exception)\b.*:", l) and "DeprecationError" not in l]


def test_8_followup(srv):
    r = repo("r8")
    for i in range(2):
        time.sleep(2)
        rc, out = srv.run([str(r / "modal/bench.py"), "--ab", "main", "--ab-rounds", "1"], "/")
        print("\nPROBE8 cwd=/", rc, xc(out))
    # two --ab runs whose results arrive in the same second
    (W / "stamp.py").write_text("")
    async def at_boundary(args):
        now = time.time(); await asyncio.sleep(max(0, srv.t0 - now)); return srv.canned("ab_h100", args)
    srv.reply = lambda n, a: at_boundary(a)
    srv.reset(); srv.t0 = int(time.time()) + 12.1
    ps = [srv.popen(["modal/bench.py", "--ab", "main"], r), srv.popen(["modal/bench.py", "--ab", "HEAD"], r)]
    for p in ps:
        out, _ = p.communicate(timeout=100); print("\nPROBE8 same second rc", p.returncode, xc(out), re.findall("Wrote.*", out))
    shutil.copy(r / "modal/bench.py", CT / "root/bench.py"); srv.reply = "container"
    for label, s in {"debug line": 'if [ $n = 2 ]; then echo "debug: hi"; fi', "hang": 'if [ $n = 8 ]; then exec sleep 60; fi'}.items():
        fake_bench(s); shutil.rmtree(r / "target", ignore_errors=True)
        rc, out = srv.run(["modal/bench.py", "--ab", "main"], r)
        print("\nPROBE8", label, rc, xc(out), sorted(p.name for p in (r / "target").rglob("*")) if (r / "target").exists() else None)
