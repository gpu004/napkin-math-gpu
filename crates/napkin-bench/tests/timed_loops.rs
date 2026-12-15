//! Which metrics each timed loop in `src/cuda.rs` feeds. After editing a loop,
//! compare this list with the report of `modal run modal/bench.py --gpu h100
//! --ab main`: a metric of another loop that moved is either noise or a side
//! effect of the edit.

use std::collections::BTreeSet;

use napkin_profile::Measured;

/// The name a loop's samples are recorded under, and the metrics computed from
/// them, as fields of `Measured`. The two entries with braces are loops that
/// run once per dtype, or once per matrix shape and dtype.
const TIMED_LOOPS: &[(&str, &[&str])] = &[
    ("launch_us", &["launch_us"]),
    ("sync_us", &["sync_us"]),
    ("host_copy_gbps", &["host_copy_gbps"]),
    ("h2d_gbps", &["h2d_gbps"]),
    ("d2h_gbps", &["d2h_gbps"]),
    ("h2d_latency_us", &["h2d_latency_us"]),
    ("d2h_latency_us", &["d2h_latency_us"]),
    ("hbm_gbps", &["hbm_gbps"]),
    ("elementwise_gbps", &["elementwise_gbps"]),
    ("hbm_latency_ns", &["hbm_latency_ns"]),
    ("g2g_forward_gbps", &["g2g_forward_gbps", "g2g_gbps"]),
    ("g2g_reverse_gbps", &["g2g_reverse_gbps", "g2g_gbps"]),
    ("g2g_latency_us", &["g2g_latency_us"]),
    ("gemm_{dtype}", &["compute_tflops", "gpu_state"]),
    ("gemm_shape_{shape}_{dtype}", &["gemm_shapes"]),
];

/// Fields of `Measured` that describe the run, the machine, or the setup, or
/// that collect something from every loop.
const NOT_FROM_ONE_LOOP: &[&str] = &[
    "captured_at",
    "gpu_request",
    "mode",
    "harness_commit",
    "device_name",
    "device_count",
    "compute_capability",
    "sm_count",
    "memory_bytes",
    "driver_version",
    "cuda_version",
    "rounds",
    "pcie_gen",
    "pcie_gen_max",
    "pcie_gen_host_max",
    "pcie_width",
    "pcie_width_max",
    "gemm_shape",
    "checks",
    "samples_ms",
];

#[test]
fn every_measured_field_is_listed() {
    let run: Measured =
        serde_json::from_str(include_str!("../../../profiles/h100.measured.json")).unwrap();
    let json = serde_json::to_value(&run).unwrap();
    let fields: BTreeSet<&str> = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let listed: BTreeSet<&str> = TIMED_LOOPS
        .iter()
        .flat_map(|(_, metrics)| *metrics)
        .chain(NOT_FROM_ONE_LOOP)
        .copied()
        .collect();
    assert_eq!(listed, fields);
}

#[test]
fn every_recorded_loop_is_listed() {
    let recorded: BTreeSet<&str> = include_str!("../src/cuda.rs")
        .split("record(\"")
        .skip(1)
        .filter_map(|call| call.split('"').next())
        .collect();
    let listed: BTreeSet<&str> = TIMED_LOOPS
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| !name.contains('{'))
        .collect();
    assert_eq!(listed, recorded);
}
