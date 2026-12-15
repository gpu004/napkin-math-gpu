set -u
H=2c49902f752238407843294748b24c56e08bae6c; M=2898427250dafd951d5119c670ef9421e8b29c03
git checkout -q $H
rustup toolchain install >/dev/null 2>&1
t() { echo "PROBE9 == $1"; cargo test -q -p napkin-bench --test timed_loops 2>&1 | grep -E "test result|left|right|FAILED|panicked|error" | cut -c1-700 | head -12; git checkout -q .; }
t baseline
F=crates/napkin-bench/src/cuda.rs; P=crates/napkin-profile/src/lib.rs
sed -i 's|let sync_us = record("sync_us", &sync_samples) \* 1e3;|let sync_us = record("sync_us", \&sync_samples) * 1e3; record("new_loop", \&sync_samples);|' $F; git diff --stat; t "loop added"
sed -i 's|record("sync_us", &sync_samples)|crate::stats::median(\&mut sync_samples.clone())|' $F; git diff --stat; t "loop removed"
sed -i 's|record("sync_us", &sync_samples)|record(\n "sync_us", \&sync_samples)|' $F; git diff --stat; t "call split over lines (rustfmt style)"
sed -i 's|let sync_us = record("sync_us", &sync_samples) \* 1e3;|let sync_us = record("sync_us", \&sync_samples) * 1e3; let k = "dyn".to_owned(); record(\&k, \&sync_samples);|' $F; git diff --stat; t "loop added with a computed name"
grep -n "pub struct Measured" -A8 $P; grep -n "skip_serializing_if" $P | head -40
python3 - <<'PY'
import re
p="crates/napkin-profile/src/lib.rs"; s=open(p).read()
s=s.replace("pub struct Measured {","pub struct Measured {\n    #[serde(default)]\n    pub zzz: Option<f64>,",1); open(p,"w").write(s)
PY
t2() { echo "PROBE9 == $1"; sed -i 's/^    Ok(Measured {/    Ok(Measured { zzz: None,/' $F; cargo test -q -p napkin-bench --test timed_loops 2>&1 | grep -E "test result|left|right|FAILED|panicked|error" | cut -c1-700 | head -12; git checkout -q .; }
t2 "field added (serde default)"
python3 - <<'PY'
p="crates/napkin-profile/src/lib.rs"; s=open(p).read()
s=s.replace("pub struct Measured {",'pub struct Measured {\n    #[serde(default, skip_serializing_if = "Option::is_none")]\n    pub zzz: Option<f64>,',1); open(p,"w").write(s)
PY
t2 "field added (skipped when None)"
echo "PROBE8 cli tests"; cargo test -p napkin-bench 2>&1 | grep -E "^test |test result" | head -60
echo "PROBE8 profile tests of unrecorded"; cargo test -p napkin-profile 2>&1 | grep -E "record|commit|result" | head
# an --evidence run from a dirty tree placed as a profile / a repeat
python3 - <<'PY'
import json
p="profiles/h100.measured.json"; d=json.load(open(p)); d["harness_commit"]="not recorded"; d["captured_at"]="2026-12-15T00:00:00Z"
d["gemm_shapes"]["harness_commit"]="not recorded"; json.dump(d,open(p,"w"),indent=2)
PY
cargo build -p napkin 2>&1 | grep -E "harness_commit|error|Finished" | head -5; git checkout -q .
python3 - <<'PY'
import json,glob
p=sorted(glob.glob("profiles/repeats/h100/*.json"))[-1]; d=json.load(open(p)); m=d["measured"]; m["harness_commit"]="not recorded"; m["captured_at"]="2026-12-15T00:00:00Z"
if m.get("gemm_shapes"): m["gemm_shapes"]["harness_commit"]="not recorded"
json.dump(d,open(p,"w"),indent=2)
PY
cargo build -p napkin 2>&1 | grep -E "harness_commit|error|Finished" | head -5; git checkout -q .
# real image layout
sudo mkdir -p /app /base; sudo chown $USER /app /base
build() { # side tree
  (cd /$1 && rustup toolchain install >/dev/null 2>&1 && cargo build --release -p napkin-bench 2>&1 | tail -4); ls -la /$1/target/release/napkin-bench; }
cp rust-toolchain.toml Cargo.toml Cargo.lock /app/; cp -r crates /app/; echo "PROBE BUILD app"; build app
for ref in $M e15abed 2b67919^1 HEAD~40; do
  rm -rf /base/*; python3 - "$ref" <<'PY'
import importlib.util,sys,shutil
from pathlib import Path
from unittest import mock
ref=sys.argv[1]; m=mock.MagicMock(); m.is_local.return_value=True; sys.modules["modal"]=m
sys.argv=["modal","run","modal/bench.py","--ab",ref]
sp=importlib.util.spec_from_file_location("bench","modal/bench.py"); b=importlib.util.module_from_spec(sp)
try: sp.loader.exec_module(b)
except ValueError as e: print("REFUSED",e); open("/tmp/args","w").write("SKIP"); sys.exit()
c=b.COMPARISON; im=m.Image.from_registry.return_value
for x in c.base.tree.iterdir():
    (shutil.copytree if x.is_dir() else shutil.copy)(x, Path("/base")/x.name)
open("/tmp/args","w").write("\n".join(c.base.arguments)); print("PROBE BUILD base",ref,c.base.version,c.base.arguments,[p.name for p in c.base.tree.iterdir()])
PY
  [ "$(cat /tmp/args)" = SKIP ] && continue
  build base; mapfile -t A < /tmp/args
  MODAL_TASK_ID=ta-1 timeout 60 /base/target/release/napkin-bench --gpu-request 'H100!:2' ${A[@]+"${A[@]}"} --quick 2>&1 | head -5 | cut -c1-300; echo "exit ${PIPESTATUS[0]}"
done
MODAL_TASK_ID=ta-1 timeout 60 /app/target/release/napkin-bench --gpu-request 'H100!:2' --harness-commit "not recorded" --evidence 2>&1 | head -5 | cut -c1-300
df -h / | tail -1
