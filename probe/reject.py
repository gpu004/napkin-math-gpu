"""Break the data one way at a time in both trees and compare how each build fails."""
import os, re, shutil, subprocess, sys
trees = sys.argv[1:3]
H, M, R = "profiles/h100.json", "profiles/h100.measured.json", "profiles/repeats/h100/2026-11-05T234253Z-ta-01M6Q1B2Y0GY2FVHVPVA88H6JR.json"
NV, NC, P, V = "profiles/nvbandwidth/h100x2", "profiles/nccl-tests/h100x2", "prices/modal.json", "validation/h100-tiny-kernels"
s = lambda p, a, b: ("sub", p, a, b)
cases = {
 "datasheet missing (b300, no evidence left)": [("rm", "profiles/b300.json"), ("rm", "profiles/b300.measured.json"), ("rm", "profiles/nvbandwidth/b300x2")],
 "measured without datasheet": [("rm", "profiles/b300.json")],
 "unexpected datasheet": [("cp", H, "profiles/t4.json")],
 "datasheet id mismatch": [s(H, '"h100"', '"a100"')],
 "datasheet syntax": [s(H, "{", "{{")],
 "datasheet unknown key": [s(H, '"memory_gb"', '"price": 1, "memory_gb"')],
 "datasheet sets measured": [s(H, '"memory_gb"', '"measured": null, "memory_gb"')],
 "datasheet sets repeats": [s(H, '"memory_gb"', '"repeats": [], "memory_gb"')],
 "datasheet missing field": [s(H, '"memory_gb": 80,', "")],
 "ceiling unknown key": [s(H, '"hbm_gbps"', '"usd": 1, "hbm_gbps"')],
 "ceiling unknown dtype": [s(H, '"fp8"', '"int8"')],
 "hbm nonpositive": [s(H, "3350", "-1")],
 "nvlink zero": [s(H, '_gbps": 900', '_gbps": 0')],
 "nvlink negative": [s(H, '_gbps": 900', '_gbps": -900')],
 "nvlink unknown key": [s(H, '_gbps": 900', '_gbps": 900, "one_way_gbps": 450')],
 "nvlink empty object": [s(H, '"both_directions_gbps": 900', "")],
 "nvlink bare number": [s(H, '"nvlink": {', '"nvlink": 900, "x": {')],
 "nvlink string value": [s(H, '_gbps": 900', '_gbps": "900"')],
 "nvlink null": [s(H, '"nvlink": {', '"nvlink": null, "x": {')],
 "nvlink duplicate key": [s(H, '_gbps": 900', '_gbps": 900, "both_directions_gbps": 900')],
 "compute map empty": [("re", H, r'"compute_tflops": \{[^}]*\}', '"compute_tflops": {}')],
 "ceiling source empty": [("re", H, r'"source": "https://www[^\n]*",\n', '"source": "",\n')],
 "network rate zero": [s(H, '"nic_gbit_per_gpu": 400', '"nic_gbit_per_gpu": 0')],
 "network latency negative": [s(H, '"latency_us": 5', '"latency_us": -5')],
 "network zero gpus": [s(H, '"gpus_per_node": 8', '"gpus_per_node": 0')],
 "network system empty": [s(H, '"DGX H100, ConnectX-7 InfiniBand"', '""')],
 "network unknown key": [s(H, '"gpus_per_node"', '"x": 1, "gpus_per_node"')],
 "measured syntax": [s(M, "{", "{,")],
 "measured missing mode": [s(M, '"mode": "full",', "")],
 "measured missing harness_commit": [s(M, '"harness_commit": "not recorded",', "")],
 "measured bad harness_commit": [s(M, '"harness_commit": "not recorded"', '"harness_commit": "35b4181"')],
 "measured quick": [s(M, '"mode": "full"', '"mode": "quick"')],
 "measured unpinned request": [s(M, '"H100!:2"', '"H100:2"')],
 "measured new run without commit": [s(M, "2026-10-12T22:23:05Z", "2026-12-12T22:23:05Z")],
 "measured failing check": [s(M, '"elementwise_add": true', '"elementwise_add": false')],
 "suite failing check": [s(M, '"gemm_shape_decode-m64_bf16_check": true', '"gemm_shape_decode-m64_bf16_check": false')],
 "suite device differs": [("last", M, '"NVIDIA H100 80GB HBM3"', '"NVIDIA H200"')],
 "cross-check differs": [s(M, '"g2g_forward_gbps": 395', '"g2g_forward_gbps": 295')],
 "bandwidth uncovered (no measured)": [("rm", "profiles/b300.measured.json")],
 "bandwidth directory name": [("mv", NV, "profiles/nvbandwidth/h100")],
 "bandwidth unknown gpu": [("mv", NV, "profiles/nvbandwidth/t4x2")],
 "bandwidth leading zero count": [("mv", NV, "profiles/nvbandwidth/h100x02")],
 "bandwidth count differs": [("mv", NV, "profiles/nvbandwidth/h100x4")],
 "bandwidth two directories": [("cp", NV, "profiles/nvbandwidth/h100x4")],
 "bandwidth missing topo": [("rm", NV + "/topo.txt")],
 "bandwidth missing run": [("rm", NV + "/run.json")],
 "bandwidth syntax": [("write", NV + "/nvbandwidth.json", "{")],
 "bandwidth failed run": [s(NV + "/run.json", '"exit_code": 0', '"exit_code": 1')],
 "bandwidth request differs": [s(NV + "/run.json", '"gpu_request": "H100!:2"', '"gpu_request": "H100:2"')],
 "bandwidth unverified": [s(NV + "/run.json", '"--disableAffinity"', '"--skipVerification"')],
 "repeat directory unknown": [("mv", "profiles/repeats/h100", "profiles/repeats/t4")],
 "repeat stray file": [("write", "profiles/repeats/h100/notes.txt", "x")],
 "repeat syntax": [("write", R, "{")],
 "repeat failing check": [s(R, '"elementwise_add": true', '"elementwise_add": false')],
 "repeat quick": [s(R, '"mode": "full"', '"mode": "quick"')],
 "repeat other device": [("all", R, "NVIDIA H100 80GB HBM3", "NVIDIA H200")],
 "repeat uuid count": [("re", R, r'"GPU-77ac2056[^"]*",', "")],
 "nccl missing file": [("rm", NC + "/nccl_topology.txt")],
 "nccl unknown gpu": [("mv", NC, "profiles/nccl-tests/t4x2")],
 "nccl directory without x": [("mv", NC, "profiles/nccl-tests/h100")],
 "nccl directory count": [("mv", NC, "profiles/nccl-tests/h100x4")],
 "nccl checks off": [s(NC + "/all_reduce_perf.json", '"validation":1', '"validation":0')],
 "nccl wrong results": [s(NC + "/all_reduce_perf.json", '"nwrong":0.000000', '"nwrong":1.000000')],
 "nccl syntax": [("write", NC + "/all_gather_perf.json", "{")],
 "nccl directory missing": [("rm", "profiles/nccl-tests")],
 "price syntax": [("write", P, "[{")],
 "price unknown key": [s(P, '"sku"', '"x": 1, "sku"')],
 "price missing date": [s(P, '"date": "2026-11-05",', "")],
 "price date is a number": [s(P, '"date": "2026-11-05"', '"date": 20261105')],
 "price impossible date": [s(P, "2026-11-05", "2026-02-30")],
 "price malformed date": [s(P, "2026-11-05", "5 Nov 2026")],
 "price empty date": [s(P, "2026-11-05", "")],
 "price unknown per": [s(P, '"second"', '"day"')],
 "price unknown terms": [s("prices/aws.json", '"1-year"', '"2-year"')],
 "price bad id": [s(P, '"modal-a100"', '"Modal A100"')],
 "price empty provider": [s(P, '"Modal"', '" "')],
 "price empty note": [("re", P, r'"note": "[^"]*"', '"note": ""')],
 "price unknown gpu": [s(P, '"gpu": "a100"', '"gpu": "t4"')],
 "price zero gpus": [s(P, '"gpus": 1', '"gpus": 0')],
 "price currency": [s(P, '"USD"', '"usd"')],
 "price nonpositive": [s(P, "0.000694", "0")],
 "price http source": [s(P, '"source": "https://', '"source": "http://')],
 "price duplicate id": [s(P, '"modal-h100"', '"modal-a100"')],
 "price duplicate offer": [s("prices/aws.json", '"1-year"', '"on-demand"')],
 "prices directory missing": [("rm", "prices")],
 "validation missing case.json": [("rm", V + "/case.json")],
 "validation missing run.json": [("rm", V + "/run.json")],
 "validation missing finding": [("rm", V + "/finding.md")],
 "validation missing observation": [("rm", V + "/timer.json")],
 "validation syntax": [("write", V + "/case.json", "{")],
 "validation no observation.file": [s(V + "/case.json", '"file": "timer.json"', '"fil": "timer.json"')],
 "validation observation path": [s(V + "/case.json", '"file": "timer.json"', '"file": "../timer.json"')],
 "validation directory missing": [("rm", "validation")],
}
changed = {
 "nvlink bare array (item 6)": [("re", H, r'"nvlink": \{[^}]*\}', '"nvlink": [900]')],
 "two faults in one price file: empty provider, then bad date": [s(P, '"Modal"', '""'), s(P, "2026-11-05", "2026-02-30")],
}
def apply(t, op):
    k, p = op[0], os.path.join(t, op[1])
    if k == "rm": shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    elif k == "cp": (shutil.copytree if os.path.isdir(p) else shutil.copy)(p, os.path.join(t, op[2]))
    elif k == "mv": os.rename(p, os.path.join(t, op[2]))
    elif k == "write": open(p, "w").write(op[2])
    else:
        x = open(p).read(); a, b = op[2], op[3]
        y = re.sub(a, lambda _: b, x, count=1) if k == "re" else b.join(x.rsplit(a, 1)) if k == "last" else x.replace(a, b) if k == "all" else x.replace(a, b, 1)
        assert x != y, op; open(p, "w").write(y)
def build(t):
    r = subprocess.run(["cargo", "build", "-q", "--offline", "-p", "napkin"], cwd=t, capture_output=True, text=True)
    m = re.search(r"napkin build\.rs: (.*?)\n*\Z", r.stderr, re.S)
    return r.returncode, (m.group(1) if m else r.stderr[-600:]).replace(os.path.realpath(t), "<root>").strip()
def attempt(t, ops):
    try:
        for op in ops: apply(t, op)
        return build(t)
    finally:
        d = ["profiles", "prices", "validation"]
        subprocess.run(["git", "checkout", "-q", "--", *d], cwd=t, check=True); subprocess.run(["git", "clean", "-fdq", *d], cwd=t, check=True)
for t in trees: assert build(t)[0] == 0
bad = 0
for name, ops in cases.items():
    (ca, a), (cb, b) = (attempt(t, ops) for t in trees); ok = a == b and ca != 0 and cb != 0; bad += not ok
    print("same" if ok else "DIFFERENT", "|", name, "|", b[:230].replace("\n", " "), "" if ok else f"\n   MAIN [{ca}]: {a}\n   BRANCH [{cb}]: {b}")
print(f"{len(cases)} broken inputs, {len(cases)-bad} rejected by both builds with the same message, {bad} not")
print("== intended differences")
for name, ops in changed.items():
    (ca, a), (cb, b) = (attempt(t, ops) for t in trees); print(f"{name}\n   MAIN [{ca}]: {a}\n   BRANCH [{cb}]: {b}")
for t in trees: assert build(t)[0] == 0
sys.exit(bad > 0)
