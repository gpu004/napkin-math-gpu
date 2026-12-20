//! CPU benchmarks for the `napkin` library: the estimators behind each CLI
//! command, the markdown tables that `napkin readme` writes into README.md,
//! and the parse of the embedded profiles that every `napkin` run pays once.
//!
//! The inputs are the README's own `<!-- napkin ... -->` examples, so the
//! numbers follow what users run. Run with
//! `cargo codspeed build -p napkin && cargo codspeed run -p napkin`.

use std::num::NonZeroU64;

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
    if let Err(error) = profile::builtin()
        .and(profile::collectives())
        .and(price::builtin())
    {
        eprintln!("{error}");
        return;
    }
    divan::main();
}

fn h100() -> Option<&'static Profile> {
    profile::find("h100").ok()
}

fn no_transfer() -> Transfer {
    Transfer::default()
}

mod embedded {
    use super::{
        COLLECTIVES_JSON, CollectiveEvidence, EmbeddedProfiles, PRICES_JSON, PROFILES_JSON,
        PriceRecord, black_box,
    };

    #[divan::bench]
    fn parse_profiles() -> Option<EmbeddedProfiles> {
        serde_json::from_str(black_box(PROFILES_JSON)).ok()
    }

    #[divan::bench]
    fn parse_collectives() -> Option<Vec<CollectiveEvidence>> {
        serde_json::from_str(black_box(COLLECTIVES_JSON)).ok()
    }

    #[divan::bench]
    fn parse_prices() -> Option<Vec<PriceRecord>> {
        serde_json::from_str(black_box(PRICES_JSON)).ok()
    }
}

mod estimate_workload {
    use super::{
        CopyMode, Dtype, GemmDims, Mode, Throughput, Transfer, Workload, black_box, estimate, h100,
        no_transfer, units,
    };

    /// `napkin estimate --gpu h100 --dtype bf16 --flops 200T --bytes 1TB --h2d 2GB --launches 20`
    #[divan::bench]
    fn roofline_with_copies() -> Option<estimate::Estimate> {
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
        estimate::estimate(h100()?, black_box(&workload), Mode::Serial, false).ok()
    }

    /// `napkin estimate --gpu h100 --gemm 8192x8192x8192 --dtype fp16`, which
    /// looks up the measured GEMM shape suite.
    #[divan::bench]
    fn gemm_shape() -> Option<estimate::Estimate> {
        let dims: GemmDims = black_box("8192x8192x8192").parse().ok()?;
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
        estimate::estimate(h100()?, &workload, Mode::Serial, false).ok()
    }

    /// `napkin estimate --gpu h100 --dtype bf16 --flops 0 --bytes 0 --h2d 1GB --h2d-copies 100000 --copy-mode async`,
    /// with the quantities parsed from their command-line text.
    #[divan::bench]
    fn parsed_async_copies() -> Option<estimate::Estimate> {
        let workload = Workload {
            dtype: Dtype::Bf16,
            throughput: Throughput::Peak,
            flops: units::parse_number(black_box("0")).ok()?,
            hbm_bytes: units::parse_bytes(black_box("0")).ok()?,
            host_bytes: 0.0,
            h2d: Transfer {
                bytes: units::parse_bytes(black_box("1GB")).ok()?,
                copies: 100_000,
            },
            d2h: no_transfer(),
            g2g: no_transfer(),
            copy_mode: CopyMode::Async,
            launches: 0,
        };
        estimate::estimate(h100()?, &workload, Mode::Serial, false).ok()
    }
}

/// `napkin collective --gpu h100 --count 8 --topology nvlink --op all-reduce --bytes 128KiB`
#[divan::bench]
fn collective_all_reduce() -> Option<f64> {
    let query = Query {
        gpu: "h100",
        gpu_count: 8,
        topology: Topology::Nvlink,
        collective: Collective::AllReduce,
        dtype: Dtype::Bf16,
        bytes: black_box(128.0 * 1024.0),
    };
    collective::estimate(&query)
        .ok()
        .map(|result| result.time_s)
}

/// `napkin llm --gpu h100 --layers 80 --hidden 8192 --heads 64 --kv-heads 8 --head-dim 128 --params 70B --batch 8 --prompt 2048 --generated 512`,
/// without the text rendering: the serving recipe and the capacity fit.
#[divan::bench]
fn llm_recipe_and_fit() -> Option<fit::Fit> {
    let model = Model {
        layers: NonZeroU64::new(80)?,
        hidden: NonZeroU64::new(8192)?,
        heads: NonZeroU64::new(64)?,
        kv_heads: NonZeroU64::new(8)?,
        head_dim: NonZeroU64::new(128)?,
        params: units::parse_count(black_box("70B")).ok()?,
        weight_bits: 16.0,
        kv_bits: 16.0,
    };
    let workload = LlmWorkload {
        batch: NonZeroU64::new(8)?,
        prompt_tokens: NonZeroU64::new(2048)?,
        generated_tokens: NonZeroU64::new(512)?,
        activation: Dtype::Bf16,
    };
    let recipe = llm::recipe(&model, &workload).ok()?;
    fit::fit(
        h100()?,
        model.params,
        model.weight_bits,
        recipe.kv_cache_bytes,
        0.0,
        0.1,
    )
    .ok()
}

/// The generated README.md tables, one per `<!-- napkin ... -->` marker kind.
mod readme_tables {
    use super::{Dtype, black_box, h100, price, profile, table};

    #[divan::bench]
    fn numbers_h100() -> Option<String> {
        table::numbers(h100()?, black_box(false))
    }

    #[divan::bench]
    fn summary_h100() -> Option<String> {
        table::summary(h100()?, profile::collectives().ok()?)
    }

    #[divan::bench]
    fn compare() -> Option<String> {
        Some(table::compare(profile::builtin().ok()?, black_box(false)))
    }

    #[divan::bench]
    fn unit_costs() -> Option<String> {
        Some(table::unit_costs(
            profile::builtin().ok()?,
            price::builtin().ok()?,
        ))
    }

    #[divan::bench]
    fn variation() -> Option<String> {
        Some(table::variation(profile::builtin().ok()?))
    }

    #[divan::bench]
    fn prices() -> Option<String> {
        Some(table::prices(price::builtin().ok()?))
    }

    #[divan::bench]
    fn breakeven_h100_b200() -> Option<String> {
        table::breakeven(
            price::builtin().ok()?,
            h100()?,
            profile::find("b200").ok()?,
            black_box(Dtype::Bf16),
        )
    }
}

/// Parses and estimates every committed case under `validation/`, the work
/// behind `napkin validate`.
#[divan::bench]
fn validation_cases() -> Option<usize> {
    validation::cases().ok().map(|cases| cases.len())
}
