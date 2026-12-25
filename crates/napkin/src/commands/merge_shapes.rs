//! `napkin merge-shapes`: adds a GEMM shape suite to a measured profile.

use std::path::PathBuf;

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Run JSON produced by napkin-bench.
    #[arg(long, value_name = "RUN")]
    from: PathBuf,
    /// Measured profile JSON to update.
    #[arg(value_name = "PROFILE")]
    profile: PathBuf,
}

impl Args {
    pub(super) fn run(&self) -> Result<String, String> {
        napkin::merge_shapes(&self.from, &self.profile)
            .map(|()| format!("Merged GEMM shape suite into {}.\n", self.profile.display()))
    }
}
