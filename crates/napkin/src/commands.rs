//! One module per subcommand. Each owns its flags and its output, so a change
//! to one command stays in one file.

mod collective;
mod cost;
mod estimate;
mod fit;
mod gpus;
mod llm;
mod merge_shapes;
mod prices;
mod readme;
mod tables;
mod validate;

use clap::{Parser, Subcommand};
use napkin::units;

/// GPU napkin math: estimate workload performance from first principles.
#[derive(Parser, Debug)]
#[command(name = "napkin", version, about)]
pub(super) struct Cli {
    #[command(subcommand)]
    pub(super) command: Command,
}

#[derive(Subcommand, Debug)]
pub(super) enum Command {
    /// List the built-in GPU profiles.
    Gpus,
    /// Print the markdown "Numbers" tables for one GPU.
    Table(tables::TableArgs),
    /// Print the markdown memorization table: one latency and one throughput per row.
    Summary(tables::SummaryArgs),
    /// Print the markdown cost of moving 1 TB or doing 1 EFLOP on each priced GPU.
    UnitCosts,
    /// Print the markdown spread of each napkin-bench number across repeated runs.
    Variation,
    /// Print the markdown cross-GPU comparison table.
    Compare(tables::CompareArgs),
    /// Estimate a workload against a GPU profile.
    Estimate(estimate::Args),
    /// Estimate one NCCL collective from measured NCCL Tests curves.
    Collective(collective::Args),
    /// Capacity: does the model fit, and on how many GPUs.
    Fit(fit::Args),
    /// Estimate billed GPU cost from busy time and dated or supplied pricing.
    Cost(cost::Args),
    /// List dated GPU price records and their age.
    Prices,
    /// Compare two GPUs' work per dollar at each provider's paired prices.
    Breakeven(prices::BreakevenArgs),
    /// Derive memory, prefill and decode inputs for a transformer from explicit architecture and workload flags.
    Llm(llm::Args),
    /// Rewrite the `<!-- napkin ... -->` marker blocks in Markdown files (README.md by default).
    Readme(readme::Args),
    /// Render the prediction-versus-observation validation report.
    Validate(validate::Args),
    /// Merge a successful benchmark's GEMM shape suite into a measured profile.
    MergeShapes(merge_shapes::Args),
}

impl Command {
    pub(super) fn run(&self) -> Result<String, String> {
        match self {
            Self::Gpus => gpus::run(),
            Self::Table(args) => args.run(),
            Self::Summary(args) => args.run(),
            Self::UnitCosts => tables::unit_costs(),
            Self::Variation => tables::variation(),
            Self::Compare(args) => args.run(),
            Self::Estimate(args) => args.run(),
            Self::Collective(args) => args.run(),
            Self::Fit(args) => args.run(),
            Self::Cost(args) => args.run(),
            Self::Prices => prices::prices(),
            Self::Breakeven(args) => args.run(),
            Self::Llm(args) => args.run(),
            Self::Readme(args) => args.run(),
            Self::Validate(args) => args.run(),
            Self::MergeShapes(args) => args.run(),
        }
    }
}

fn opt_bytes(value: Option<&str>) -> Result<f64, String> {
    value.map_or(Ok(0.0), |s| {
        units::parse_bytes(s).map_err(|e| e.to_string())
    })
}
