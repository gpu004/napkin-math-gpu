"""Compare two Debug dumps: text must match, floats are compared as 64-bit patterns."""
import json, re, struct, sys, glob, os
a, b = (open(p).read() for p in sys.argv[1:3]); root = sys.argv[3] if len(sys.argv) > 3 else None
a = a.replace("Commitment { years: 1 }", "OneYear").replace("Commitment { years: 3 }", "ThreeYear")
num = re.compile(r"-?(?:\d+\.\d+|\d+)(?:e-?\d+)?")
bits = lambda t: struct.unpack("<q", struct.pack("<d", float(t)))[0]
ta, tb = num.split(a), num.split(b); na, nb = num.findall(a), num.findall(b)
print(f"text outside numbers identical: {ta == tb}; numbers {len(na)} vs {len(nb)}; floats {sum('.' in t for t in na)}")
assert ta == tb and len(na) == len(nb)
diff = [(x, y) for x, y in zip(na, nb) if bits(x) != bits(y)]
print(f"numbers with different bits: {len(diff)}; largest distance {max([abs(bits(x)-bits(y)) for x, y in diff], default=0)} ulp; examples {diff[:3]}")
if root:
    files = [p for d in ("profiles", "prices", "validation") for p in glob.glob(f"{root}/{d}/**/*.json", recursive=True)]
    exact = {bits(t) for p in files for t in num.findall(open(p).read())}
    print(f"of those, branch value is the f64 nearest to a number in the data files: {sum(bits(y) in exact for _, y in diff)}; main value is: {sum(bits(x) in exact for x, _ in diff)}")
else: sys.exit(bool(diff))
