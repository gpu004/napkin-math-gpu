import importlib.util, itertools, json, math, random, statistics, sys
from pathlib import Path
from unittest import mock
sys.argv = ["modal", "run", "modal/bench.py"]
m = mock.MagicMock(); m.is_local.return_value = True
sys.modules["modal"] = m
spec = importlib.util.spec_from_file_location("bench", Path("modal/bench.py").resolve()); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
random.seed(4)
def rows(base, head):
    out = b._tables(base, head); d = {}
    for l in out:
        if l.startswith("| `"):
            c = l.strip("| ").split(" | "); d[c[0].strip("`")] = c[1:]
    return out, d
def med(v):
    v = sorted(v); n = len(v); return v[n//2] if n % 2 else (v[n//2-1]+v[n//2])/2
bad = 0; order_bad = 0; N = 0
for _ in range(3000):
    nb, nh = random.choice([(4,4),(2,2),(3,2),(1,1),(6,6)])
    mk = lambda: {k: random.choice([random.gauss(100,1), random.gauss(103,1), None if random.random()<.1 else 100.5]) if k!="s" else random.choice([-1.,0.,1.,2.]) for k in ("a","b","c","s","i")}
    B, H = [mk() for _ in range(nb)], [mk() for _ in range(nh)]
    out, d = rows(B, H)
    keys = []
    for k, c in d.items():
        x = [r[k] for r in B if r[k] is not None]; y = [r[k] for r in H if r[k] is not None]
        N += 1
        dis = max(x) < min(y) or min(x) > max(y)
        ratio = med(y)/med(x) if med(x) else math.nan
        exp = [f"{med(x):.4g}", f"{med(y):.4g}", f"{ratio:.3f}"]
        sp = f" ({(max(x)-min(x))/min(x)*100:.1f}%)" if min(x) > 0 else ""
        sp2 = f"{min(x):.4g} to {max(x):.4g}{sp}" + (f", in {len(x)} of {nb} runs" if len(x) < nb else "")
        if c[:3] != exp or c[3] != sp2 or (c[5] == "disjoint") != dis: bad += 1; print("MISMATCH", k, x, y, c, exp, sp2) if bad < 8 else None
        keys.append((not dis, -abs(math.log(ratio)) if ratio > 0 else -math.inf))
    if keys != sorted(keys): order_bad += 1
print("PROBE5 rows", N, "mismatch", bad, "order wrong", order_bad)
for B, H in ([[{"z":0.,"n":-2.,"q":float("nan"),"inf":float("inf"),"big":1e308}]*1+[{"z":0.,"n":-1.,"q":1.,"inf":1.,"big":1e308}], [{"z":1.,"n":-4.,"q":2.,"inf":3.,"big":1e-308},{"z":0.,"n":-3.,"q":3.,"inf":float("-inf"),"big":1e-300}]],
             [[{"o":None,"p":0.}]*2, [{"o":1.,"p":0.}]*2]):
    try: print("PROBE5 odd:"); print("\n".join(b._tables(B, H)))
    except Exception as e: print("PROBE5 odd RAISED", type(e).__name__, e)
for n in (1,2,3,4):
    k = 2*n; tot = dis = 0
    for pos in itertools.combinations(range(2*k), k):
        tot += 1; o = [i for i in range(2*k) if i not in pos]; dis += max(pos) < min(o) or max(o) < min(pos)
    print("PROBE5 rounds", n, "exact", dis, "/", tot, f"{dis/tot:.4%}", "claimed", f"{2/math.comb(2*k,k):.4%}")
pat = "BHHB"
def sim(gen, rounds, T=40000):
    p = pat*rounds; c = 0
    for _ in range(T):
        v = gen(len(p)); x = [a for a, s in zip(v, p) if s=="B"]; y = [a for a, s in zip(v, p) if s=="H"]
        c += max(x) < min(y) or max(y) < min(x)
    return c/T
def iid(n): return [random.gauss(0,1) for _ in range(n)]
def walk(n):
    s=0; o=[]
    for _ in range(n): s+=random.gauss(0,1); o.append(s)
    return o
def lin(sl): return lambda n: [i*sl+random.gauss(0,1) for i in range(n)]
def warm(a): return lambda n: [a*math.exp(-i)+random.gauss(0,1) for i in range(n)]
def ar(r):
    def g(n):
        s=random.gauss(0,1); o=[s]
        for _ in range(n-1): s=r*s+math.sqrt(1-r*r)*random.gauss(0,1); o.append(s)
        return o
    return g
for rd in (1,2,3):
    print("PROBE5 null disjoint rate, rounds", rd, {k: round(sim(g, rd),4) for k, g in dict(iid=iid, walk=walk, lin1=lin(1), warm5=warm(5), ar5=ar(.5), ar9=ar(.9)).items()})
# distribution with correlated metrics
M=30; T=20000
def counts(rho):
    c=[]
    for _ in range(T):
        sh=iid(8); k=0
        for _ in range(M):
            v=[math.sqrt(rho)*a+math.sqrt(1-rho)*random.gauss(0,1) for a in sh]; x=[v[i] for i in (0,3,4,7)]; y=[v[i] for i in (1,2,5,6)]
            k+= max(x)<min(y) or max(y)<min(x)
        c.append(k)
    return round(statistics.mean(c),2), {t: round(sum(i>=t for i in c)/T,3) for t in (1,3,5,10)}
T=4000
for rho in (0,.5,.9): print("PROBE5 correlated rho", rho, "mean count, P(>=k)", counts(rho))
real = json.loads(Path("profiles/h100.measured.json").read_text())
nums = b._numbers(real); print("PROBE5 metric names", len(nums), list(nums))
reps = [json.loads(p.read_text())["measured"] for p in sorted(Path("profiles/repeats/h100").glob("*.json"))]
print("PROBE5 real repeats", len(reps)); 
if len(reps) >= 4: print("\n".join(b._tables(reps[:2], reps[2:4])))
