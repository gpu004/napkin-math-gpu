//! `napkin estimate`: the roofline estimate of one workload.

use std::fmt::Write as _;

use clap::ArgGroup;
use napkin::estimate::{
    self, ComputeSource, CopyMode, GemmDims, Mode, Throughput, Transfer, TransferTime, Workload,
};
use napkin::llm::element_bytes;
use napkin::profile::{self, Basis, Dtype, Profile};
use napkin::units::{self, fmt_bytes, fmt_duration, fmt_gbps, fmt_intensity, fmt_si, fmt_sig};

use super::opt_bytes;

#[derive(clap::Args, Debug)]
#[command(group(ArgGroup::new("compute_source").args(["gemm", "tflops"]).multiple(false)))]
pub(crate) struct Args {
    #[arg(long, default_value = "h100")]
    gpu: String,
    #[arg(long, value_enum, default_value_t = Dtype::Fp16)]
    dtype: Dtype,
    /// Total FLOPs, e.g. "200T", "2e14".
    #[arg(long, required_unless_present = "gemm")]
    flops: Option<String>,
    /// HBM bytes touched, e.g. "1TB".
    #[arg(long, required_unless_present = "gemm")]
    bytes: Option<String>,
    /// Dense GEMM dimensions `MxNxK` (or M×N×K).
    #[arg(long, conflicts_with = "ceiling")]
    gemm: Option<String>,
    /// Override compute throughput in decimal TFLOP/s.
    #[arg(long)]
    tflops: Option<f64>,
    /// Host-to-device bytes, e.g. "2GB".
    #[arg(long)]
    h2d: Option<String>,
    /// Number of copies the --h2d bytes are split into [default: 1 with --h2d].
    #[arg(long)]
    h2d_copies: Option<u64>,
    /// Device-to-host bytes.
    #[arg(long)]
    d2h: Option<String>,
    /// Number of copies the --d2h bytes are split into [default: 1 with --d2h].
    #[arg(long)]
    d2h_copies: Option<u64>,
    /// Bytes copied within host memory.
    #[arg(long)]
    host: Option<String>,
    /// GPU-to-GPU bytes.
    #[arg(long)]
    g2g: Option<String>,
    /// Number of copies the --g2g bytes are split into [default: 1 with --g2g].
    #[arg(long)]
    g2g_copies: Option<u64>,
    /// sync: the host waits for every copy; async: copies of one kind are
    /// queued and waited for once.
    #[arg(long, value_enum, default_value_t = CopyMode::Sync)]
    copy_mode: CopyMode,
    /// Back-to-back kernel launches; copies are counted separately.
    #[arg(long, default_value_t = 0)]
    launches: u64,
    /// Model stages as overlapped (max) instead of serial (sum).
    #[arg(long)]
    overlap: bool,
    /// Force datasheet ceilings even when a measurement exists.
    #[arg(long)]
    ceiling: bool,
}

impl Args {
    pub(super) fn run(&self) -> Result<String, String> {
        let dtype = self.dtype;
        let p = profile::find(&self.gpu)?;
        let dimensions = self
            .gemm
            .as_deref()
            .map(str::parse::<GemmDims>)
            .transpose()
            .map_err(|error| error.to_string())?;
        let throughput = if let Some(dimensions) = dimensions {
            Throughput::Shape(dimensions)
        } else if let Some(tflops) = self.tflops {
            Throughput::Override(tflops)
        } else {
            Throughput::Peak
        };
        let flops = match (self.flops.as_deref(), dimensions) {
            (Some(flops), _) => units::parse_number(flops).map_err(|error| error.to_string())?,
            (None, Some(dims)) => 2.0 * f64::from(dims.m) * f64::from(dims.n) * f64::from(dims.k),
            (None, None) => {
                return Err("estimate requires --flops unless --gemm is supplied".to_owned());
            }
        };
        let minimum_hbm_bytes = dimensions.map(|dims| {
            (f64::from(dims.m) * f64::from(dims.k)
                + f64::from(dims.k) * f64::from(dims.n)
                + f64::from(dims.m) * f64::from(dims.n))
                * element_bytes(dtype)
        });
        let hbm_bytes = match (self.bytes.as_deref(), minimum_hbm_bytes) {
            (Some(bytes), _) => units::parse_bytes(bytes).map_err(|error| error.to_string())?,
            (None, Some(bytes)) => bytes,
            (None, None) => {
                return Err("estimate requires --bytes unless --gemm is supplied".to_owned());
            }
        };
        let workload = Workload {
            dtype,
            throughput,
            flops,
            hbm_bytes,
            host_bytes: opt_bytes(self.host.as_deref())?,
            h2d: transfer(self.h2d.as_deref(), self.h2d_copies)?,
            d2h: transfer(self.d2h.as_deref(), self.d2h_copies)?,
            g2g: transfer(self.g2g.as_deref(), self.g2g_copies)?,
            copy_mode: self.copy_mode,
            launches: self.launches,
        };
        let mode = if self.overlap {
            Mode::Overlapped
        } else {
            Mode::Serial
        };
        let e = estimate::estimate(p, &workload, mode, self.ceiling).map_err(|e| e.to_string())?;

        Ok(format_estimate(
            p,
            dtype,
            flops,
            dimensions,
            minimum_hbm_bytes,
            self.ceiling,
            &e,
        ))
    }
}

/// Without an explicit count, bytes on the command line are one copy; an
/// explicit count is passed through so `estimate` can reject a mismatch.
fn transfer(bytes: Option<&str>, copies: Option<u64>) -> Result<Transfer, String> {
    let bytes = opt_bytes(bytes)?;
    Ok(Transfer {
        bytes,
        copies: copies.unwrap_or(u64::from(bytes > 0.0)),
    })
}

fn bound(lower_bound: bool) -> &'static str {
    if lower_bound { "≥ " } else { "" }
}

fn transfer_line(out: &mut String, name: &str, t: &TransferTime, basis: Option<String>) {
    let noun = if t.copies == 1 { "copy" } else { "copies" };
    let latency = t.latency_us.map_or_else(String::new, |us| {
        format!("{} × {} + ", t.waits, fmt_duration(us / 1e6, 2))
    });
    let _ = write!(
        out,
        "{name:<12}{}{}   {} {} {noun}: {latency}{} / {}",
        bound(t.lower_bound.is_some()),
        fmt_duration(t.seconds, 2),
        t.copies,
        t.mode,
        fmt_bytes(t.bytes, 2),
        fmt_gbps(t.gbps, 2),
    );
    if let Some(reason) = t.lower_bound {
        let _ = write!(out, "; lower bound: {reason}");
    }
    if let Some(basis) = basis {
        let _ = write!(out, "   {basis}");
    }
    out.push('\n');
}

fn format_estimate(
    profile: &Profile,
    dtype: Dtype,
    flops: f64,
    dimensions: Option<GemmDims>,
    minimum_hbm_bytes: Option<f64>,
    ceiling: bool,
    estimate: &estimate::Estimate,
) -> String {
    let rates = profile.rates(ceiling);
    let basis = match (rates.basis, &profile.measured) {
        (Basis::NapkinBench, Some(m)) => format!(
            "napkin-bench {}",
            &m.captured_at[..10.min(m.captured_at.len())]
        ),
        _ => "datasheet".to_owned(),
    };
    let mut out = format!("{} · {dtype} · {basis}\n", profile.name);
    if let (Some(dims), Some(minimum_bytes)) = (dimensions, minimum_hbm_bytes) {
        let _ = writeln!(
            out,
            "GEMM FLOPs  2 × {} × {} × {} = {} FLOP",
            dims.m,
            dims.n,
            dims.k,
            fmt_si(flops, 3)
        );
        let _ = writeln!(
            out,
            "minimum HBM (A+B+C)  ({}×{} + {}×{} + {}×{}) × {} B = {}",
            dims.m,
            dims.k,
            dims.k,
            dims.n,
            dims.m,
            dims.n,
            fmt_sig(element_bytes(dtype), 2),
            fmt_bytes(minimum_bytes, 3)
        );
    }
    let _ = writeln!(
        out,
        "{:<12}{}   ridge {}   {}",
        "intensity",
        fmt_intensity(estimate.intensity, 2),
        fmt_intensity(estimate.ridge, 2),
        estimate.bottleneck
    );
    let mut line = |name: &str, seconds: f64, show: bool| {
        if show {
            let _ = writeln!(out, "{name:<12}{}", fmt_duration(seconds, 2));
        }
    };
    line("compute", estimate.compute_s, true);
    line("memory", estimate.memory_s, true);
    line("device", estimate.device_s, true);
    line("host", estimate.host_s, estimate.host_s > 0.0);
    for (name, stage, basis) in [
        ("h2d", estimate.h2d, estimate.h2d_basis),
        ("d2h", estimate.d2h, estimate.d2h_basis),
        ("g2g", estimate.g2g, Some(estimate.g2g_basis)),
    ] {
        if let Some(t) = stage {
            transfer_line(&mut out, name, &t, basis.map(transfer_basis_label));
        }
    }
    if estimate.launch_s > 0.0 {
        let _ = writeln!(
            out,
            "{:<12}{}",
            "launch",
            fmt_duration(estimate.launch_s, 2)
        );
    }
    let _ = writeln!(
        out,
        "{:<12}{}{}   {}",
        "total",
        bound(estimate.is_lower_bound()),
        fmt_duration(estimate.total_s, 2),
        estimate.bottleneck
    );
    append_compute_source_note(&mut out, profile, dtype, ceiling, estimate);
    out
}

fn append_compute_source_note(
    out: &mut String,
    profile: &Profile,
    dtype: Dtype,
    ceiling: bool,
    estimate: &estimate::Estimate,
) {
    if matches!(&estimate.compute_source, ComputeSource::Profile(_))
        && estimate.compute_basis == Basis::Datasheet
        && profile.measured.is_some()
        && !ceiling
    {
        let _ = writeln!(out, "(compute: no measured {dtype}; datasheet used)");
    }
    match &estimate.compute_source {
        ComputeSource::Profile(_) => {}
        ComputeSource::Shape { name, captured_at } => {
            let _ = writeln!(
                out,
                "(compute: matched measured GEMM shape {name} from suite captured {captured_at}; achieved rate already includes shape-specific memory traffic)"
            );
        }
        ComputeSource::Unmatched { dims, basis } => {
            let ceiling_source = unmatched_compute_source(*basis);
            let measured_shapes = profile
                .measured
                .as_ref()
                .map(|measured| {
                    measured
                        .gemm_shapes
                        .as_ref()
                        .map_or_else(String::new, |suite| {
                            suite
                                .shapes
                                .iter()
                                .map(|shape| {
                                    format!("{} {}x{}x{}", shape.name, shape.m, shape.n, shape.k)
                                })
                                .collect::<Vec<_>>()
                                .join(", ")
                        })
                })
                .filter(|shapes| !shapes.is_empty())
                .unwrap_or_else(|| "none".to_owned());
            let _ = writeln!(
                out,
                "(compute: no measured {dtype} GEMM shape {dims}; {ceiling_source}; measured shapes: {measured_shapes}; no interpolation)"
            );
        }
        ComputeSource::Override => {
            let _ = writeln!(
                out,
                "(compute: --tflops override at {} TFLOP/s)",
                fmt_sig(estimate.compute_tflops, 4)
            );
        }
    }
}

fn unmatched_compute_source(basis: Basis) -> &'static str {
    match basis {
        Basis::NapkinBench => "used the measured 8192³ GemmEx peak, a large-GEMM ceiling",
        Basis::Datasheet => "used the datasheet dense ceiling",
        Basis::Nvbandwidth => "used the NVBandwidth estimate",
    }
}

fn transfer_basis_label(basis: Basis) -> String {
    match basis {
        Basis::Nvbandwidth => "NVBandwidth CE".to_owned(),
        Basis::NapkinBench => "napkin-bench".to_owned(),
        Basis::Datasheet => "datasheet".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmatched_compute_source_names_its_peak_basis() {
        assert_eq!(
            unmatched_compute_source(Basis::NapkinBench),
            "used the measured 8192³ GemmEx peak, a large-GEMM ceiling"
        );
        assert_eq!(
            unmatched_compute_source(Basis::Datasheet),
            "used the datasheet dense ceiling"
        );
    }
}
