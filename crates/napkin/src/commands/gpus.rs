//! `napkin gpus`: the built-in profiles.

use std::fmt::Write as _;

use napkin::profile::{self, Basis};

pub(super) fn run() -> Result<String, String> {
    let mut out = String::new();
    for p in profile::builtin()? {
        let basis = match (p.rates(false).basis, &p.measured) {
            (Basis::NapkinBench, Some(m)) => format!(
                "napkin-bench {}",
                &m.captured_at[..10.min(m.captured_at.len())]
            ),
            _ => "datasheet".to_owned(),
        };
        let _ = writeln!(
            out,
            "{:<6} {:<20} {:<6} GB   {:<8} {}",
            p.id, p.name, p.memory_gb, p.modal_gpu, basis
        );
    }
    Ok(out)
}
