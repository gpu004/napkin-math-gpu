//! `napkin fit`: does the model fit, and on how many GPUs.

use std::fmt::Write as _;

use napkin::{fit, profile, units};

use super::opt_bytes;

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[arg(long, default_value = "h100")]
    gpu: String,
    /// Parameter count, e.g. "70B".
    #[arg(long)]
    params: String,
    /// Bits per parameter.
    #[arg(long, default_value_t = 16.0)]
    bits: f64,
    /// Non-weight bytes that shard with the weights across GPUs, e.g. KV cache.
    #[arg(long)]
    extra: Option<String>,
    /// Bytes every GPU holds regardless of GPU count, e.g. CUDA context and activation workspace.
    #[arg(long)]
    per_gpu: Option<String>,
    /// Per-GPU memory fraction held in reserve.
    #[arg(long, default_value_t = 0.1)]
    headroom: f64,
}

impl Args {
    pub(super) fn run(&self) -> Result<String, String> {
        let Self {
            gpu,
            params,
            bits,
            extra,
            per_gpu,
            headroom,
        } = self;
        let (bits, headroom) = (*bits, *headroom);
        let p = profile::find(gpu)?;
        let f = fit::fit(
            p,
            units::parse_count(params).map_err(|e| e.to_string())?,
            bits,
            opt_bytes(extra.as_deref())?,
            opt_bytes(per_gpu.as_deref())?,
            headroom,
        )
        .map_err(|e| e.to_string())?;

        let gb = |b: f64| format!("{} GB", units::fmt_sig(b / 1e9, 3));
        let mut out = format!("{} · {params} params · {bits}-bit\n", p.name);
        let _ = writeln!(out, "weights     {}", gb(f.weight_bytes));
        if f.extra_bytes > 0.0 {
            let _ = writeln!(out, "extra       {}", gb(f.extra_bytes));
        }
        if f.per_gpu_bytes > 0.0 {
            let _ = writeln!(
                out,
                "per GPU     {} (replicated on every GPU)",
                gb(f.per_gpu_bytes)
            );
        }
        let _ = writeln!(out, "working set {}", gb(f.working_bytes));
        let _ = writeln!(
            out,
            "usable      {} per GPU ({:.0}% headroom)",
            gb(f.usable_bytes_per_gpu),
            headroom * 100.0
        );
        if f.fits_one {
            out.push_str("fits        yes, on one GPU\n");
        } else {
            let _ = writeln!(
                out,
                "fits        no — needs at least {} GPUs (weights + extra sharded, per-GPU replicated)",
                f.min_gpus
            );
        }
        Ok(out)
    }
}
