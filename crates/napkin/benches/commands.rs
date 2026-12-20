//! Benchmarks that CodSpeed runs on every pull request and every push to
//! `main` (.github/workflows/codspeed.yml).
//!
//! Each one times the work behind one `napkin` command, named in its doc
//! comment, so a slowdown in the CLI shows up as the benchmark that moved.
//! They read only the built-in profiles and evidence, so they need no GPU.
//!
//! A process parses the embedded profiles once, on first use, and then keeps
//! them. CodSpeed's simulation runs a benchmark only a few times, so a
//! benchmark that looked its profile up inside the timed closure would be
//! mostly that one parse. Each one therefore looks the profile up before
//! `bencher.bench`, and `parse_embedded_profiles` times the parse on its own.
//!
//! A benchmark returns its result rather than unwrapping it: divan keeps a
//! returned value from being optimized away, and `cargo test` covers whether
//! these commands succeed.

use divan::{Bencher, black_box};
use napkin::collective::{self, Query};
use napkin::estimate::{self, CopyMode, Estimate, GemmDims, Mode, Throughput, Transfer, Workload};
use napkin::profile::collective::{Collective, Topology};
use napkin::profile::embedded::EmbeddedProfiles;
use napkin::profile::{self, Dtype};
use napkin::table;

const NO_COPIES: Transfer = Transfer {
    bytes: 0.0,
    copies: 0,
};

fn main() {
    divan::main();
}

/// Every `napkin` process parses the profiles that `build.rs` embedded as
/// JSON once, before it can answer anything, so this is a start-up cost of
/// every command.
#[divan::bench]
fn parse_embedded_profiles() -> serde_json::Result<EmbeddedProfiles> {
    serde_json::from_str(black_box(include_str!(concat!(
        env!("OUT_DIR"),
        "/profiles.json"
    ))))
}

/// `napkin estimate --gpu h100 --dtype bf16 --gemm 8x8192x8192`: one decode
/// step's GEMM, matched against the measured shape suite.
#[divan::bench]
fn estimate_decode_gemm(bencher: Bencher) {
    let dims = GemmDims {
        m: 8,
        n: 8192,
        k: 8192,
    };
    let (m, n, k) = (f64::from(dims.m), f64::from(dims.n), f64::from(dims.k));
    let workload = Workload {
        dtype: Dtype::Bf16,
        throughput: Throughput::Shape(dims),
        flops: 2.0 * m * n * k,
        hbm_bytes: (m * k + k * n + m * n) * 2.0,
        host_bytes: 0.0,
        h2d: NO_COPIES,
        d2h: NO_COPIES,
        g2g: NO_COPIES,
        copy_mode: CopyMode::Sync,
        launches: 0,
    };
    let h100 = profile::find("h100");
    bencher.bench(|| -> Result<Estimate, String> {
        estimate::estimate(h100.clone()?, black_box(&workload), Mode::Serial, false)
            .map_err(|error| error.to_string())
    });
}

/// `napkin collective --gpu h100 --count 8 --topology nvlink --op all-reduce
/// --bytes 128KiB`: a tensor-parallel all-reduce read off the NCCL Tests curve.
#[divan::bench]
fn collective_all_reduce(bencher: Bencher) {
    let query = Query {
        gpu: "h100",
        gpu_count: 8,
        topology: Topology::Nvlink,
        collective: Collective::AllReduce,
        dtype: Dtype::Bf16,
        bytes: 128.0 * 1024.0,
    };
    let evidence = profile::collectives();
    bencher.bench(|| -> Result<f64, String> {
        collective::estimate_with(evidence.clone()?, black_box(&query))
            .map(|estimate| estimate.time_s)
    });
}

/// `napkin table --gpu h100`: the README's detailed H100 tables.
#[divan::bench]
fn h100_numbers_table(bencher: Bencher) {
    let h100 = profile::find("h100");
    bencher.bench(|| -> Result<Option<String>, String> {
        Ok(table::numbers(black_box(h100.clone()?), false))
    });
}

/// `napkin compare`: every GPU side by side, the largest generated README
/// block.
#[divan::bench]
fn compare_table(bencher: Bencher) {
    let profiles = profile::builtin();
    bencher.bench(|| -> Result<String, String> {
        Ok(table::compare(black_box(profiles.clone()?), false))
    });
}
