//! `napkin collective`: one NCCL collective from measured NCCL Tests curves.

use std::fmt::Write as _;

use napkin::collective::{self, Query, Regime};
use napkin::profile::collective::{Collective, Topology};
use napkin::profile::{self, Dtype, Profile};
use napkin::units::{self, fmt_binary_bytes, fmt_duration, fmt_gbps, fmt_sig};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[arg(long, default_value = "h100")]
    gpu: String,
    /// GPUs taking part.
    #[arg(long)]
    count: u32,
    #[arg(long, value_enum)]
    topology: Topology,
    #[arg(long, value_enum)]
    op: Collective,
    #[arg(long, value_enum, default_value_t = Dtype::Bf16)]
    dtype: Dtype,
    /// NCCL Tests size: per-rank buffer for `AllReduce`, total gathered
    /// output for `AllGather`, or total per-rank input for `ReduceScatter`.
    #[arg(long)]
    bytes: String,
}

impl Args {
    pub(super) fn run(&self) -> Result<String, String> {
        let Self {
            gpu,
            count,
            topology,
            op,
            dtype,
            bytes,
        } = self;
        let (gpu_count, topology, op, dtype) = (*count, *topology, *op, *dtype);
        let gpu_profile = profile::find(gpu)?;
        let query = Query {
            gpu,
            gpu_count,
            topology,
            collective: op,
            dtype,
            bytes: units::parse_bytes(bytes).map_err(|error| error.to_string())?,
        };
        let estimate = collective::estimate(&query)
            .map_err(|error| with_network_hint(error, gpu_profile, &query))?;
        let evidence = estimate.evidence;
        let redop = if op == Collective::AllGather {
            String::new()
        } else {
            format!(" {}", evidence.redop)
        };
        let mut out = format!(
            "{} × {} · {} · {} · {}{} · {} ({})\n",
            gpu_profile.name,
            gpu_count,
            topology,
            op,
            dtype,
            redop,
            fmt_binary_bytes(query.bytes, 3),
            op.size_convention()
        );
        let regime_detail = match estimate.regime {
            Regime::Latency => "fixed per-call cost is at least half the time",
            Regime::Bandwidth => "time grows with size",
        };
        let _ = writeln!(out, "regime      {} ({regime_detail})", estimate.regime);
        let _ = writeln!(out, "time        {}", fmt_duration(estimate.time_s, 3));
        let bus_factor = match op {
            Collective::AllReduce => "2(n-1)/n",
            Collective::AllGather | Collective::ReduceScatter => "(n-1)/n",
        };
        let _ = writeln!(
            out,
            "collective  algbw {} · busbw {} (busbw = algbw × {bus_factor})",
            fmt_gbps(estimate.algbw_gbps, 3),
            fmt_gbps(estimate.busbw_gbps, 3)
        );
        if estimate.lower == estimate.upper {
            let _ = write!(
                out,
                "curve       {} {}",
                fmt_curve_bytes(estimate.lower.bytes),
                fmt_duration(estimate.lower.time_us / 1e6, 3)
            );
        } else {
            let _ = write!(
                out,
                "curve       {} {} .. {} {}",
                fmt_curve_bytes(estimate.lower.bytes),
                fmt_duration(estimate.lower.time_us / 1e6, 3),
                fmt_curve_bytes(estimate.upper.bytes),
                fmt_duration(estimate.upper.time_us / 1e6, 3)
            );
        }
        let _ = writeln!(
            out,
            " · floor {} · peak busbw {} at {}",
            fmt_duration(estimate.floor_us / 1e6, 3),
            fmt_gbps(estimate.peak.busbw_gbps, 3),
            fmt_curve_bytes(estimate.peak.bytes)
        );
        append_unused_links(&mut out, gpu_profile);
        let captured_date = evidence
            .captured_at
            .get(..10)
            .map_or(evidence.captured_at.as_str(), |captured| captured);
        let _ = writeln!(
            out,
            "evidence    NCCL {} · nccl-tests {} · {} · {} · {}",
            evidence.nccl_version,
            evidence.nccl_tests,
            evidence.modal_request,
            captured_date,
            evidence.raw_dir
        );
        Ok(out)
    }
}

/// Lists the other link rates the profile knows, so a reader can see they
/// were deliberately left out of the curve-based answer.
fn append_unused_links(out: &mut String, gpu_profile: &Profile) {
    let peer_copy = gpu_profile
        .measured
        .as_ref()
        .and_then(|measured| measured.g2g_gbps)
        .map_or_else(
            || "not measured".to_owned(),
            |rate| {
                format!(
                    "{} measured (napkin-bench cuMemcpyPeer, one GPU pair; not used here)",
                    fmt_gbps(rate, 3)
                )
            },
        );
    let _ = writeln!(out, "peer copy   {peer_copy}");
    let _ = writeln!(
        out,
        "nvlink      {} per-GPU datasheet aggregate, both directions (not used here)",
        fmt_gbps(gpu_profile.ceiling.nvlink.both_directions_gbps(), 3)
    );
    if let Some(network) = &gpu_profile.ceiling.network {
        let _ = writeln!(
            out,
            "network     {} per-GPU RDMA datasheet line rate, one direction, across machines (not used here)",
            fmt_gbps(network.gbps(), 3)
        );
    }
}

/// When no curve matches, for example `--count 16` on two 8-GPU machines,
/// points at the datasheet link instead of leaving the user with a bare refusal.
fn with_network_hint(error: String, gpu_profile: &Profile, query: &Query<'_>) -> String {
    match &gpu_profile.ceiling.network {
        Some(network)
            if profile::collectives()
                .is_ok_and(|evidence| collective::find_evidence(evidence, query).is_none()) =>
        {
            format!(
                "{error}\nevery NCCL Tests curve is one machine; across machines {} has only a datasheet RDMA link: {} Gbit/s = {} per GPU each way, {} one-way, {} GPUs per machine. Combine it with the one-machine curves by hand (README.md, \"Across machines\")",
                gpu_profile.name,
                fmt_sig(network.nic_gbit_per_gpu, 3),
                fmt_gbps(network.gbps(), 3),
                fmt_duration(network.latency_us / 1e6, 3),
                network.gpus_per_node,
            )
        }
        _ => error,
    }
}

fn fmt_curve_bytes(bytes: u64) -> String {
    #[expect(
        clippy::cast_precision_loss,
        reason = "NCCL curve sizes are exactly representable through 2^53 bytes"
    )]
    let bytes = bytes as f64;
    fmt_binary_bytes(bytes, 3)
}
