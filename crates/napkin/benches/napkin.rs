//! CPU benchmarks for the `napkin` library: the estimators behind each CLI
//! command, the markdown tables that `napkin readme` writes into README.md,
//! and the parse of the embedded profiles that every `napkin` run pays once.
//!
//! The inputs are the README's own `<!-- napkin ... -->` examples, so the
//! numbers follow what users run. Run with
//! `cargo codspeed build -p napkin && cargo codspeed run -p napkin`.

use std::fmt::Display;
use std::num::NonZeroU64;
use std::process;

use divan::black_box;
use napkin::collective::{self, Query};
use napkin::estimate::{self, CopyMode, GemmDims, Mode, Throughput, Transfer, Workload};
use napkin::llm::{self, Model, Workload as LlmWorkload};
use napkin::price::{self, PriceRecord};
use napkin::profile::collective::{Collective, CollectiveEvidence, Topology};
use napkin::profile::embedded::EmbeddedProfiles;
use napkin::profile::{self, Dtype, Profile};
use napkin::{fit, table, units, validation};

const PROFILES_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/profiles.json"));
const COLLECTIVES_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/collectives.json"));
const PRICES_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/prices.json"));

fn main() {
    // The built-in profiles and prices are parsed once per process, on first
    // use. Parsing them here keeps that one-off cost out of the first sample
    // of whichever benchmark happens to run first.
    or_exit(profile::builtin());
    or_exit(profile::collectives());
    or_exit(price::builtin());
    divan::main();
}

/// Returns the value, or prints the error and ends the run with a failure.
///
/// A benchmark that returned its error instead would still be timed. If
/// `napkin estimate` started to reject the README's 8192x8192x8192 GEMM, the
/// early return would be reported as a speedup.
fn or_exit<T, E: Display>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => {
            eprintln!("benchmark failed: {error}");
            process::exit(1);
        }
    }
}

fn h100() -> &'static Profile {
    or_exit(profile::find("h100"))
}

fn count(value: u64) -> NonZeroU64 {
    or_exit(NonZeroU64::new(value).ok_or("a model or workload count is zero"))
}

fn no_transfer() -> Transfer {
    Transfer::default()
}

mod embedded {
    use super::{
        COLLECTIVES_JSON, CollectiveEvidence, EmbeddedProfiles, PRICES_JSON, PROFILES_JSON,
        PriceRecord, black_box, or_exit,
    };

    #[divan::bench]
    fn parse_profiles() -> EmbeddedProfiles {
        or_exit(serde_json::from_str(black_box(PROFILES_JSON)))
    }

    #[divan::bench]
    fn parse_collectives() -> Vec<CollectiveEvidence> {
        or_exit(serde_json::from_str(black_box(COLLECTIVES_JSON)))
    }

    #[divan::bench]
    fn parse_prices() -> Vec<PriceRecord> {
        or_exit(serde_json::from_str(black_box(PRICES_JSON)))
    }
}

mod estimate_workload {
    use super::{
        CopyMode, Dtype, GemmDims, Mode, Throughput, Transfer, Workload, black_box, estimate, h100,
        no_transfer, or_exit, units,
    };

    /// `napkin estimate --gpu h100 --dtype bf16 --flops 200T --bytes 1TB --h2d 2GB --launches 20`
    #[divan::bench]
    fn roofline_with_copies() -> estimate::Estimate {
        let workload = Workload {
            dtype: Dtype::Bf16,
            throughput: Throughput::Peak,
            flops: 200e12,
            hbm_bytes: 1e12,
            host_bytes: 0.0,
            h2d: Transfer {
                bytes: 2e9,
                copies: 1,
            },
            d2h: no_transfer(),
            g2g: no_transfer(),
            copy_mode: CopyMode::Sync,
            launches: 20,
        };
        or_exit(estimate::estimate(
            h100(),
            black_box(&workload),
            Mode::Serial,
            false,
        ))
    }

    /// `napkin estimate --gpu h100 --gemm 8192x8192x8192 --dtype fp16`, which
    /// looks up the measured GEMM shape suite.
    #[divan::bench]
    fn gemm_shape() -> estimate::Estimate {
        let dims: GemmDims = or_exit(black_box("8192x8192x8192").parse());
        let (m, n, k) = (f64::from(dims.m), f64::from(dims.n), f64::from(dims.k));
        let workload = Workload {
            dtype: Dtype::Fp16,
            throughput: Throughput::Shape(dims),
            flops: 2.0 * m * n * k,
            hbm_bytes: (m * k + k * n + m * n) * 2.0,
            host_bytes: 0.0,
            h2d: no_transfer(),
            d2h: no_transfer(),
            g2g: no_transfer(),
            copy_mode: CopyMode::Sync,
            launches: 0,
        };
        or_exit(estimate::estimate(h100(), &workload, Mode::Serial, false))
    }

    /// `napkin estimate --gpu h100 --dtype bf16 --flops 0 --bytes 0 --h2d 1GB --h2d-copies 100000 --copy-mode async`,
    /// with the quantities parsed from their command-line text.
    #[divan::bench]
    fn parsed_async_copies() -> estimate::Estimate {
        let workload = Workload {
            dtype: Dtype::Bf16,
            throughput: Throughput::Peak,
            flops: or_exit(units::parse_number(black_box("0"))),
            hbm_bytes: or_exit(units::parse_bytes(black_box("0"))),
            host_bytes: 0.0,
            h2d: Transfer {
                bytes: or_exit(units::parse_bytes(black_box("1GB"))),
                copies: 100_000,
            },
            d2h: no_transfer(),
            g2g: no_transfer(),
            copy_mode: CopyMode::Async,
            launches: 0,
        };
        or_exit(estimate::estimate(h100(), &workload, Mode::Serial, false))
    }
}

/// `napkin collective --gpu h100 --count 8 --topology nvlink --op all-reduce --bytes 128KiB`
#[divan::bench]
fn collective_all_reduce() -> f64 {
    let query = Query {
        gpu: "h100",
        gpu_count: 8,
        topology: Topology::Nvlink,
        collective: Collective::AllReduce,
        dtype: Dtype::Bf16,
        bytes: black_box(128.0 * 1024.0),
    };
    or_exit(collective::estimate(&query)).time_s
}

/// `napkin llm --gpu h100 --layers 80 --hidden 8192 --heads 64 --kv-heads 8 --head-dim 128 --params 70B --batch 8 --prompt 2048 --generated 512`,
/// without the text rendering: the serving recipe and the capacity fit.
#[divan::bench]
fn llm_recipe_and_fit() -> fit::Fit {
    let model = Model {
        layers: count(80),
        hidden: count(8192),
        heads: count(64),
        kv_heads: count(8),
        head_dim: count(128),
        params: or_exit(units::parse_count(black_box("70B"))),
        weight_bits: 16.0,
        kv_bits: 16.0,
    };
    let workload = LlmWorkload {
        batch: count(8),
        prompt_tokens: count(2048),
        generated_tokens: count(512),
        activation: Dtype::Bf16,
    };
    let recipe = or_exit(llm::recipe(&model, &workload));
    or_exit(fit::fit(
        h100(),
        model.params,
        model.weight_bits,
        recipe.kv_cache_bytes,
        0.0,
        0.1,
    ))
}

/// The generated README.md tables, one per `<!-- napkin ... -->` marker kind.
mod readme_tables {
    use super::{Dtype, black_box, h100, or_exit, price, profile, table};

    #[divan::bench]
    fn numbers_h100() -> String {
        or_exit(table::numbers(h100(), black_box(false)).ok_or("no numbers table for h100"))
    }

    #[divan::bench]
    fn summary_h100() -> String {
        or_exit(
            table::summary(h100(), or_exit(profile::collectives()))
                .ok_or("no summary table for h100"),
        )
    }

    #[divan::bench]
    fn compare() -> String {
        table::compare(or_exit(profile::builtin()), black_box(false))
    }

    #[divan::bench]
    fn unit_costs() -> String {
        table::unit_costs(or_exit(profile::builtin()), or_exit(price::builtin()))
    }

    #[divan::bench]
    fn variation() -> String {
        table::variation(or_exit(profile::builtin()))
    }

    #[divan::bench]
    fn prices() -> String {
        table::prices(or_exit(price::builtin()))
    }

    #[divan::bench]
    fn breakeven_h100_b200() -> String {
        or_exit(
            table::breakeven(
                or_exit(price::builtin()),
                h100(),
                or_exit(profile::find("b200")),
                black_box(Dtype::Bf16),
            )
            .ok_or("no break-even table for h100 and b200"),
        )
    }
}

/// Parses and estimates every committed case under `validation/`, the work
/// behind `napkin validate`.
#[divan::bench]
fn validation_cases() -> usize {
    or_exit(validation::cases()).len()
}
