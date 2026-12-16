"""Run every napkin command on both binaries and compare stdout, stderr and exit code."""
import collections, itertools, shlex, subprocess, sys
old, new, cwd = sys.argv[1:4]
G = ["a100", "h100", "b200", "b300"]
D = ["fp4", "fp8", "fp16", "bf16", "tf32", "fp32"]
c = ["", "--help", "--version", "gpus", "unit-costs", "variation", "compare", "compare --exact", "prices", "validate",
     "validate --check VALIDATION.md", "validate --check README.md", "validate --check /nonexistent",
     "readme --check", "readme --check README.md PROBLEMS.md", "readme --check /nonexistent", "nonsense", "estimate", "table --gpu t4",
     "summary --gpu t4", "breakeven --vs t4", "fit --gpu t4 --params 1B", "estimate --gpu t4 --flops 1 --bytes 1", "collective --gpu t4 --count 2 --topology nvlink --op all-reduce --bytes 1MB"]
subs = "gpus table summary unit-costs variation compare estimate collective fit cost prices breakeven llm readme validate merge-shapes".split()
c += [f"{s} --help" for s in subs]
for g in G:
    c += [f"table --gpu {g}", f"table --gpu {g} --exact", f"summary --gpu {g}"]
    for h, d in itertools.product(G, ["bf16", "fp16", "fp32", "fp4", "fp8"]):
        if h != g: c.append(f"breakeven --gpu {g} --vs {h} --dtype {d}")
    for d in D:
        for x in ["", " --ceiling", " --overlap"]: c.append(f"estimate --gpu {g} --dtype {d} --flops 200T --bytes 1TB --launches 20{x}")
    for x in ["", " --ceiling"]:
        c += [f"estimate --gpu {g} --dtype bf16 --flops 0 --bytes 0 {f}{x}" for f in
              ["--h2d 1GB", "--h2d 1GB --h2d-copies 100000", "--h2d 1GB --h2d-copies 1000 --copy-mode async", "--d2h 3GB", "--g2g 900GB", "--g2g 4B --g2g-copies 1", "--host 10GB", "--launches 10000"]]
    c += [f"estimate --gpu {g} --dtype {d} --gemm {s}" for d in ["bf16", "fp16"] for s in ["8x8192x8192", "64x8192x8192", "8192x8192x8192", "4096x4096x4096", "1x2", "0x1x1"]]
    c += [f"estimate --gpu {g} --dtype bf16 --tflops 300 --flops 1e12 --bytes 1e9", f"estimate --gpu {g} --flops x --bytes 1", f"estimate --gpu {g} --dtype bf16 --gemm 8x8x8 --ceiling"]
    c += [f"fit --gpu {g} --params 70B {x}" for x in ["", "--bits 4", "--extra 20GB --per-gpu 2GB", "--headroom 1.5"]]
    c += [f"collective --gpu {g} --count {n} --topology {t} --op {o} --bytes {b}" for n, t in [(2, "nvlink"), (8, "nvlink"), (16, "rdma"), (2, "pcie")] for o in ["all-reduce", "all-gather", "reduce-scatter"] for b in (["1KB", "16KiB", "48KiB", "1GB", "8GiB"] if g == "h100" else ["1MiB"])]
    c += [f"llm --gpu {g} --dtype {d} --layers 80 --hidden 8192 --heads 64 --kv-heads 8 --head-dim 128 --params 70B --batch {b} --prompt 2048 --generated 512" for d in ["bf16", "fp8"] for b in [1, 8, 64]]
offers = [l.split()[0] for l in subprocess.run([old, "prices"], capture_output=True, text=True).stdout.split("stale\n", 1)[1].splitlines()]
assert len(offers) > 15, offers
for o in offers + ["nope"]:
    c += [f"cost --gpus 3 --offer {o} --time 10s --startup 44s --granularity 60s", f"cost --gpus 8 --offer {o} --time 1h --throughput 180 --unit tokens"]
c += ["cost --gpus 2 --price 3 --time 10s", "cost --gpus 2 --price 3 --time 10s --currency eur", "cost --gpus 2 --price 3 --currency EUR --time 1h --work 5M", "cost --gpus 0 --price 3 --time 1s", "cost --gpus 1 --time 1s"]
def run(b, a):
    r = subprocess.run([b, *shlex.split(a)], capture_output=True, cwd=cwd); return r.stdout, r.stderr, r.returncode
c = list(dict.fromkeys(c)); bad = 0; codes = collections.Counter(); used = collections.Counter()
for a in c:
    x, y = run(old, a), run(new, a); codes[y[2]] += 1; used[(a.split() or ["(none)"])[0]] += 1
    if x != y: bad += 1; print("DIFF", a, x, y)
print(f"{len(c)} commands, {bad} differ; exit codes {dict(codes)}; by subcommand {dict(used)}"); sys.exit(bad > 0)
