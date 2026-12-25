//! `napkin prices` and `napkin breakeven`: dated price records.

use std::fmt::Write as _;

use napkin::price::{self, Date, STALE_AFTER_DAYS};
use napkin::profile::{self, Dtype};
use napkin::table;

pub(super) fn prices() -> Result<String, String> {
    let today = Date::today().ok_or_else(|| "system clock is before the Unix epoch".to_owned())?;
    let mut out = table::prices(price::builtin()?);
    out.push('\n');
    let _ = writeln!(
        out,
        "today {today}; records older than {STALE_AFTER_DAYS} days are stale"
    );
    for record in price::builtin()? {
        let age = record.age_days(today);
        if record.is_stale(today) {
            let _ = writeln!(out, "{}  STALE, {age} days old", record.id);
        } else {
            let _ = writeln!(out, "{}  {age} days old", record.id);
        }
    }
    Ok(out)
}

#[derive(clap::Args, Debug)]
pub(crate) struct BreakevenArgs {
    #[arg(long, default_value = "h100")]
    gpu: String,
    /// GPU to compare against --gpu.
    #[arg(long, default_value = "b200")]
    vs: String,
    #[arg(long, value_enum, default_value_t = Dtype::Bf16)]
    dtype: Dtype,
}

impl BreakevenArgs {
    pub(super) fn run(&self) -> Result<String, String> {
        let Self { gpu, vs, dtype } = self;
        let a = profile::find(gpu)?;
        let b = profile::find(vs)?;
        table::breakeven(price::builtin()?, a, b, *dtype)
            .ok_or_else(|| format!("{gpu} or {vs} has no {dtype} rate"))
    }
}
