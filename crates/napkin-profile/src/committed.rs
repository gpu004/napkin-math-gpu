//! Loads the files committed under `profiles/`, `prices/` and `validation/`,
//! and rejects any that must not be there. The `napkin` build reads every
//! file through this module, so one that fails here cannot be built into the
//! estimator.

use std::collections::BTreeSet;

use crate::{GemmShapeSuite, Measured, Repeat, tflops};

mod prices;
mod profiles;
mod validation_cases;

pub use prices::load_prices;
pub use profiles::load_profiles;
pub use validation_cases::{ValidationCase, load_validation_cases};

/// The GPUs that `profiles/` must describe, in the order `napkin gpus` lists
/// them. Prices and evidence directories may name no other GPU.
pub const DATASHEET_IDS: [&str; 4] = ["a100", "h100", "b200", "b300"];

/// Parses `profiles/<id>.measured.json` for the datasheet profile `id`, whose
/// Modal request is `modal_gpu`.
///
/// # Errors
/// Returns an error if the JSON does not match [`Measured`] or the run may not
/// be committed, e.g. a `--quick` run or one with a failing check.
pub fn parse_measured(id: &str, modal_gpu: &str, json: &str) -> Result<Measured, String> {
    let measured: Measured = serde_json::from_str(json)
        .map_err(|error| format!("invalid measured profile JSON: {error}"))?;
    validate_measured(id, modal_gpu, &measured)?;
    Ok(measured)
}

/// Parses one `profiles/repeats/<id>/*.json` file and checks it against the
/// canonical run it will be compared with. A repeat must pass every check a
/// canonical run passes, and match its Modal request and device, with one GPU
/// UUID per device.
///
/// # Errors
/// Returns an error if the JSON does not match [`Repeat`] or the run breaks
/// one of those rules.
pub fn parse_repeat(
    id: &str,
    modal_gpu: &str,
    canonical: &Measured,
    json: &str,
) -> Result<Repeat, String> {
    let repeat: Repeat =
        serde_json::from_str(json).map_err(|error| format!("invalid repeat JSON: {error}"))?;
    validate_measured(id, modal_gpu, &repeat.measured)?;
    require_same(
        "gpu_request",
        &repeat.measured.gpu_request,
        &canonical.gpu_request,
    )?;
    require_same(
        "device_name",
        &repeat.measured.device_name,
        &canonical.device_name,
    )?;
    if usize::try_from(repeat.measured.device_count).ok() != Some(repeat.host.gpu_uuids.len()) {
        return Err(format!(
            "{} GPU UUIDs for {} devices",
            repeat.host.gpu_uuids.len(),
            repeat.measured.device_count
        ));
    }
    Ok(repeat)
}

fn require_same(field: &str, repeat: &str, canonical: &str) -> Result<(), String> {
    if repeat == canonical {
        return Ok(());
    }
    Err(format!(
        "{field} {repeat:?} differs from the canonical profile's {canonical:?}"
    ))
}

fn validate_measured(id: &str, modal_gpu: &str, measured: &Measured) -> Result<(), String> {
    if let Some((name, _)) = measured.checks.iter().find(|(_, passed)| !**passed) {
        return Err(format!(
            "measured profile {id:?} has failing check {name:?}"
        ));
    }
    measured.check_canonical(modal_gpu).map_err(|error| {
        format!(
            "measured profile {id:?} cannot be committed: {error}; commit only full runs of `modal run modal/bench.py --gpu {id}`"
        )
    })?;
    if let Some(suite) = &measured.gemm_shapes {
        validate_gemm_shape_suite(id, measured, suite)?;
    }
    Ok(())
}

fn validate_gemm_shape_suite(
    id: &str,
    measured: &Measured,
    suite: &GemmShapeSuite,
) -> Result<(), String> {
    for (name, value) in [
        ("captured_at", suite.captured_at.as_str()),
        ("gpu_request", suite.gpu_request.as_str()),
        ("device_name", suite.device_name.as_str()),
        ("driver_version", suite.driver_version.as_str()),
        ("cuda_version", suite.cuda_version.as_str()),
        ("library", suite.library.as_str()),
    ] {
        if value.is_empty() {
            return Err(format!(
                "measured profile {id:?} GEMM shape suite has an empty {name}"
            ));
        }
    }
    if suite.device_name != measured.device_name {
        return Err(format!(
            "measured profile {id:?} GEMM shape suite names {:?}, profile names {:?}",
            suite.device_name, measured.device_name
        ));
    }
    if let Some((name, _)) = suite.checks.iter().find(|(_, passed)| !**passed) {
        return Err(format!(
            "measured profile {id:?} GEMM shape suite has failing check {name:?}"
        ));
    }
    let mut shape_ids = BTreeSet::new();
    for shape in &suite.shapes {
        if !shape_ids.insert((shape.name.as_str(), shape.dtype)) {
            return Err(format!(
                "measured profile {id:?} has duplicate GEMM shape ({:?}, {})",
                shape.name, shape.dtype
            ));
        }
        if shape.m == 0 || shape.n == 0 || shape.k == 0 {
            return Err(format!(
                "measured profile {id:?} GEMM shape {:?} has a zero dimension",
                shape.name
            ));
        }
        if !shape.check.passed {
            return Err(format!(
                "measured profile {id:?} GEMM shape {:?} {} has a failing correctness check",
                shape.name, shape.dtype
            ));
        }
        let key = shape.samples_key();
        let check_key = format!("{key}_check");
        if suite.checks.get(&check_key) != Some(&shape.check.passed) {
            return Err(format!(
                "measured profile {id:?} GEMM shape {:?} {} has a missing or inconsistent suite check {check_key:?}",
                shape.name, shape.dtype
            ));
        }
        let samples = suite.samples_ms.get(&key).ok_or_else(|| {
            format!(
                "measured profile {id:?} GEMM shape {:?} {} is missing suite.samples_ms[{key:?}]",
                shape.name, shape.dtype
            )
        })?;
        if samples.is_empty()
            || samples
                .iter()
                .any(|sample| !sample.is_finite() || *sample <= 0.0)
        {
            return Err(format!(
                "measured profile {id:?} GEMM shape {:?} {} has invalid round samples",
                shape.name, shape.dtype
            ));
        }
        let mut sorted = samples.clone();
        sorted.sort_by(f64::total_cmp);
        let median_ms = if sorted.len() % 2 == 0 {
            let middle = sorted.len() / 2;
            f64::midpoint(sorted[middle - 1], sorted[middle])
        } else {
            sorted[sorted.len() / 2]
        };
        let expected = tflops(shape.flops(), median_ms);
        if !shape.tflops.is_finite()
            || shape.tflops <= 0.0
            || (shape.tflops - expected).abs() > expected.abs() * 1e-9
        {
            return Err(format!(
                "measured profile {id:?} GEMM shape {:?} {} stores {} TFLOP/s, expected {expected} from median {median_ms} ms",
                shape.name, shape.dtype, shape.tflops
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    const H100: &str = include_str!("../../../profiles/h100.measured.json");

    fn h100() -> Value {
        serde_json::from_str(H100).unwrap()
    }

    fn repeat(measured: &Value) -> String {
        json!({
            "host": {
                "cloud_provider": "CLOUD_PROVIDER_OCI",
                "region": "us-central",
                "task_id": "ta-test",
                "gpu_uuids": ["GPU-a", "GPU-b"],
            },
            "measured": measured,
        })
        .to_string()
    }

    /// The errors for an edited H100 run committed as the canonical profile
    /// and as a repeat, which must both be rejected.
    fn rejections(edit: impl Fn(&mut Value)) -> [String; 2] {
        let mut run = h100();
        edit(&mut run);
        let canonical = parse_measured("h100", "H100!", H100).unwrap();
        [
            parse_measured("h100", "H100!", &run.to_string()).unwrap_err(),
            parse_repeat("h100", "H100!", &canonical, &repeat(&run)).unwrap_err(),
        ]
    }

    #[test]
    fn accepts_the_committed_h100_run_as_profile_and_repeat() {
        let canonical = parse_measured("h100", "H100!", H100).unwrap();
        assert!(parse_repeat("h100", "H100!", &canonical, &repeat(&h100())).is_ok());
    }

    #[test]
    fn rejects_quick_and_unpinned_runs_as_profile_and_repeat() {
        for error in rejections(|run| run["mode"] = json!("quick")) {
            assert!(error.contains("--quick"), "{error}");
        }
        for error in rejections(|run| run["gpu_request"] = json!("H100:2")) {
            assert!(error.contains("pins \"H100!:2\""), "{error}");
        }
    }

    #[test]
    fn rejects_runs_with_a_failing_check_as_profile_and_repeat() {
        for error in rejections(|run| run["checks"]["injected"] = json!(false)) {
            assert!(error.contains("\"injected\""), "{error}");
        }
    }

    #[test]
    fn new_runs_and_new_shape_suites_must_record_their_harness_commit() {
        fn capture(run: &mut Value, harness_commit: &str) {
            run["captured_at"] = json!("2026-12-16T00:00:00Z");
            run["harness_commit"] = json!(harness_commit);
        }
        let commit = "35b4181706c87ba488aab6c9fbf65d6a748c3696";
        let mut recorded = h100();
        capture(&mut recorded, commit);
        capture(&mut recorded["gemm_shapes"], commit);
        assert!(parse_measured("h100", "H100!", &recorded.to_string()).is_ok());

        for harness_commit in ["not recorded", "35b4181"] {
            for error in rejections(|run| capture(run, harness_commit)) {
                assert!(error.contains(&format!("{harness_commit:?}")), "{error}");
            }
            for error in rejections(|run| capture(&mut run["gemm_shapes"], harness_commit)) {
                assert!(error.contains(&format!("{harness_commit:?}")), "{error}");
            }
        }
    }
}
