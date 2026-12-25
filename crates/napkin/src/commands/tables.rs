//! The commands that print one generated markdown table.

use napkin::{price, profile, table};

#[derive(clap::Args, Debug)]
pub(crate) struct TableArgs {
    #[arg(long, default_value = "h100")]
    gpu: String,
    /// Print unrounded values.
    #[arg(long)]
    exact: bool,
}

impl TableArgs {
    pub(super) fn run(&self) -> Result<String, String> {
        let Self { gpu, exact } = self;
        let p = profile::find(gpu)?;
        table::numbers(p, *exact)
            .ok_or_else(|| format!("{gpu} has no measured profile; run napkin-bench on it"))
    }
}

#[derive(clap::Args, Debug)]
pub(crate) struct SummaryArgs {
    #[arg(long, default_value = "h100")]
    gpu: String,
}

impl SummaryArgs {
    pub(super) fn run(&self) -> Result<String, String> {
        let gpu = &self.gpu;
        let p = profile::find(gpu)?;
        table::summary(p, profile::collectives()?)
            .ok_or_else(|| format!("{gpu} has no measured profile; run napkin-bench on it"))
    }
}

#[derive(clap::Args, Debug)]
pub(crate) struct CompareArgs {
    /// Print unrounded values.
    #[arg(long)]
    exact: bool,
}

impl CompareArgs {
    pub(super) fn run(&self) -> Result<String, String> {
        Ok(table::compare(profile::builtin()?, self.exact))
    }
}

pub(super) fn unit_costs() -> Result<String, String> {
    Ok(table::unit_costs(profile::builtin()?, price::builtin()?))
}

pub(super) fn variation() -> Result<String, String> {
    Ok(table::variation(profile::builtin()?))
}
