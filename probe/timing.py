"""Interleaved process start-up times, old against new."""
import statistics as st, subprocess, sys, time
old, new = sys.argv[1:3]
def once(b, a):
    t = time.perf_counter_ns(); subprocess.run([b, *a.split()], stdout=subprocess.DEVNULL, check=True); return (time.perf_counter_ns() - t) / 1e6
for a in ["--version", "cost --gpus 2 --price 3 --time 10s", "prices", "gpus", "estimate --gpu h100 --flops 200T --bytes 1TB", "collective --count 8 --topology nvlink --op all-reduce --bytes 1MB", "variation", "validate"]:
    x, y = [], []
    for i in range(310):
        for b, l in ((old, x), (new, y)) if i % 2 else ((new, y), (old, x)): l.append(once(b, a))
    x, y = x[10:], y[10:]
    print(f"{a:75} main median {st.median(x):.2f} ms  branch median {st.median(y):.2f} ms  (+{st.median(y)-st.median(x):.2f} ms; p10 {sorted(x)[30]:.2f} / {sorted(y)[30]:.2f}; n=300)")
