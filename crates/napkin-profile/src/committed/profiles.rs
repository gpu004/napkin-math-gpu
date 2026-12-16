//! Loads everything under `profiles/`: datasheets, the runs attached to them,
//! and NCCL Tests evidence.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::{DATASHEET_IDS, parse_measured, parse_repeat};
use crate::collective::{self, CollectiveEvidence};
use crate::{Ceiling, Measured, Network, Nvbandwidth, Profile, Repeat};

#[derive(Debug)]
struct ProfilePaths {
    datasheets: BTreeMap<String, PathBuf>,
    measured: BTreeMap<String, PathBuf>,
    nvbandwidth: BTreeMap<String, NvbandwidthPaths>,
}

#[derive(Debug)]
struct NvbandwidthPaths {
    directory_name: String,
    gpu_count: u32,
    raw: PathBuf,
    run: PathBuf,
    topo: PathBuf,
}

/// Loads `profiles/`: every datasheet with its measured run, `NVBandwidth`
/// evidence and repeats attached, in [`DATASHEET_IDS`] order, and the NCCL
/// Tests evidence.
///
/// # Errors
/// Returns an error naming the first file or directory that is missing, does
/// not parse, matches no profile, or holds a run that may not be committed.
pub fn load_profiles(
    profiles_dir: &Path,
) -> Result<(Vec<Profile>, Vec<CollectiveEvidence>), String> {
    let paths = profile_paths(profiles_dir, &profiles_dir.join("nvbandwidth"))?;
    for (id, path) in &paths.measured {
        if !paths.datasheets.contains_key(id) {
            return Err(format!(
                "measured profile {} has no matching datasheet file",
                path.display()
            ));
        }
    }
    for (id, evidence) in &paths.nvbandwidth {
        if !paths.measured.contains_key(id) {
            return Err(format!(
                "NVBandwidth evidence in {} has no measured profile",
                evidence.directory_name
            ));
        }
    }
    let profiles = read_profiles(&paths.datasheets, &paths.measured)?;
    let collectives = load_collectives(&profiles_dir.join("nccl-tests"), &profiles)?;
    let profiles = attach_nvbandwidth(profiles, &paths.nvbandwidth)?;
    let profiles = attach_repeats(profiles, &profiles_dir.join("repeats"))?;
    validate_transfer_cross_checks(&profiles)?;
    Ok((profiles, collectives))
}

fn profile_paths(profiles_dir: &Path, nvbandwidth_dir: &Path) -> Result<ProfilePaths, String> {
    let mut datasheets = BTreeMap::new();
    let mut measured = BTreeMap::new();
    let entries = fs::read_dir(profiles_dir)
        .map_err(|error| format!("cannot read {}: {error}", profiles_dir.display()))?;
    for entry in entries {
        let path = entry
            .map_err(|error| format!("cannot read entry in {}: {error}", profiles_dir.display()))?
            .path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if let Some(id) = name.strip_suffix(".measured.json") {
            measured.insert(id.to_owned(), path);
        } else if let Some(id) = name.strip_suffix(".json") {
            if !DATASHEET_IDS.contains(&id) {
                return Err(format!(
                    "unexpected datasheet profile {} (id {id:?} is not in DATASHEET_IDS)",
                    path.display()
                ));
            }
            datasheets.insert(id.to_owned(), path);
        }
    }
    let mut nvbandwidth = BTreeMap::new();
    if nvbandwidth_dir.exists() {
        let entries = fs::read_dir(nvbandwidth_dir)
            .map_err(|error| format!("cannot read {}: {error}", nvbandwidth_dir.display()))?;
        for entry in entries {
            let path = entry
                .map_err(|error| {
                    format!(
                        "cannot read entry in {}: {error}",
                        nvbandwidth_dir.display()
                    )
                })?
                .path();
            if !path.is_dir() {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| format!("invalid NVBandwidth directory name: {}", path.display()))?;
            let (id, gpu_count) = parse_nvbandwidth_dir_name(name)?;
            if nvbandwidth.contains_key(&id) {
                return Err(format!(
                    "multiple NVBandwidth directories found for profile {id:?}"
                ));
            }
            let raw = path.join("nvbandwidth.json");
            let run = path.join("run.json");
            let topo = path.join("topo.txt");
            for required in [&raw, &run, &topo] {
                if !required.is_file() {
                    return Err(format!(
                        "NVBandwidth directory {} is missing required file {}",
                        path.display(),
                        required.display()
                    ));
                }
            }
            nvbandwidth.insert(
                id,
                NvbandwidthPaths {
                    directory_name: name.to_owned(),
                    gpu_count,
                    raw,
                    run,
                    topo,
                },
            );
        }
    }
    Ok(ProfilePaths {
        datasheets,
        measured,
        nvbandwidth,
    })
}

fn parse_nvbandwidth_dir_name(name: &str) -> Result<(String, u32), String> {
    let Some((id, count)) = name.rsplit_once('x') else {
        return Err(format!("malformed NVBandwidth directory name {name:?}"));
    };
    if !DATASHEET_IDS.contains(&id) {
        return Err(format!("malformed NVBandwidth directory name {name:?}"));
    }
    let gpu_count = count
        .parse::<u32>()
        .map_err(|_| format!("malformed NVBandwidth directory name {name:?}"))?;
    if gpu_count == 0 || format!("{id}x{gpu_count}") != name {
        return Err(format!("malformed NVBandwidth directory name {name:?}"));
    }
    Ok((id.to_owned(), gpu_count))
}

fn read_profiles(
    datasheet_paths: &BTreeMap<String, PathBuf>,
    measured_paths: &BTreeMap<String, PathBuf>,
) -> Result<Vec<Profile>, String> {
    let mut profiles = Vec::with_capacity(DATASHEET_IDS.len());
    for id in DATASHEET_IDS {
        let path = datasheet_paths.get(id).ok_or_else(|| {
            format!(
                "missing datasheet profile for {id:?}: expected {}",
                Path::new("profiles").join(format!("{id}.json")).display()
            )
        })?;
        let json = fs::read_to_string(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        let mut profile: Profile = serde_json::from_str(&json)
            .map_err(|error| format!("invalid profile JSON in {}: {error}", path.display()))?;
        if profile.id != id {
            return Err(format!(
                "profile id {:?} in {} does not match file stem {id:?}",
                profile.id,
                path.display()
            ));
        }
        validate_ceiling(id, &profile.ceiling)?;
        if let Some(measured_path) = measured_paths.get(id) {
            let json = fs::read_to_string(measured_path)
                .map_err(|error| format!("cannot read {}: {error}", measured_path.display()))?;
            let measured = parse_measured(id, &profile.modal_gpu, &json)
                .map_err(|error| format!("{}: {error}", measured_path.display()))?;
            profile.measured = Some(measured);
        }
        profiles.push(profile);
    }
    Ok(profiles)
}

fn attach_nvbandwidth(
    mut profiles: Vec<Profile>,
    evidence_paths: &BTreeMap<String, NvbandwidthPaths>,
) -> Result<Vec<Profile>, String> {
    for profile in &mut profiles {
        if let Some(paths) = evidence_paths.get(&profile.id) {
            let raw = fs::read_to_string(&paths.raw)
                .map_err(|error| format!("cannot read {}: {error}", paths.raw.display()))?;
            let run = fs::read_to_string(&paths.run)
                .map_err(|error| format!("cannot read {}: {error}", paths.run.display()))?;
            let topo = fs::read_to_string(&paths.topo)
                .map_err(|error| format!("cannot read {}: {error}", paths.topo.display()))?;
            let evidence = Nvbandwidth::parse(&raw, &run, &topo).map_err(|error| {
                format!("invalid NVBandwidth evidence for {}: {error}", profile.id)
            })?;
            if usize::try_from(paths.gpu_count).ok() != Some(evidence.devices.len()) {
                return Err(format!(
                    "NVBandwidth directory {} declares {} GPUs but the capture has {}",
                    paths.directory_name,
                    paths.gpu_count,
                    evidence.devices.len()
                ));
            }
            let measured = profile.measured.as_ref().ok_or_else(|| {
                format!(
                    "NVBandwidth evidence for {} has no measured profile",
                    profile.id
                )
            })?;
            evidence.check_identity(measured).map_err(|error| {
                format!("NVBandwidth identity mismatch for {}: {error}", profile.id)
            })?;
            profile.nvbandwidth = Some(evidence);
        }
    }
    Ok(profiles)
}

/// Attaches `profiles/repeats/<id>/*.json`, written by
/// `modal run modal/bench.py --gpu <id> --repeat N`. A repeat must be a
/// passing full run of the same Modal request on the same device model as the
/// canonical profile, or its spread would compare different hardware.
fn attach_repeats(mut profiles: Vec<Profile>, repeats_dir: &Path) -> Result<Vec<Profile>, String> {
    if !repeats_dir.exists() {
        return Ok(profiles);
    }
    let entries = fs::read_dir(repeats_dir)
        .map_err(|error| format!("cannot read {}: {error}", repeats_dir.display()))?;
    for entry in entries {
        let dir = entry
            .map_err(|error| format!("cannot read entry in {}: {error}", repeats_dir.display()))?
            .path();
        let id = dir
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("invalid repeats directory name: {}", dir.display()))?;
        let profile = profiles
            .iter_mut()
            .find(|profile| profile.id == id)
            .ok_or_else(|| format!("repeats directory {} names no profile", dir.display()))?;
        let canonical = profile
            .measured
            .as_ref()
            .ok_or_else(|| format!("repeats for {id} have no measured profile"))?;
        let files = fs::read_dir(&dir)
            .map_err(|error| format!("cannot read {}: {error}", dir.display()))?;
        for file in files {
            let path = file
                .map_err(|error| format!("cannot read entry in {}: {error}", dir.display()))?
                .path();
            let repeat = load_repeat(&path, id, &profile.modal_gpu, canonical)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            profile.repeats.push(repeat);
        }
        // Repeats launched together can share a capture second; the task ID
        // breaks the tie so the README rows do not follow read_dir order.
        profile.repeats.sort_by(|left, right| {
            (&left.measured.captured_at, &left.host.task_id)
                .cmp(&(&right.measured.captured_at, &right.host.task_id))
        });
    }
    Ok(profiles)
}

fn load_repeat(
    path: &Path,
    id: &str,
    modal_gpu: &str,
    canonical: &Measured,
) -> Result<Repeat, String> {
    if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
        return Err("unexpected file in repeats".to_owned());
    }
    let json = fs::read_to_string(path).map_err(|error| format!("cannot read: {error}"))?;
    parse_repeat(id, modal_gpu, canonical, &json)
}

fn validate_transfer_cross_checks(profiles: &[Profile]) -> Result<(), String> {
    for profile in profiles {
        for check in profile.transfer_cross_check() {
            if check.same_link && (check.ratio - 1.0).abs() > 0.05 {
                return Err(format!(
                    "{} {} cross-check differs: NVBandwidth {:.3} GB/s, napkin-bench {:.3} GB/s, ratio {:.5}; investigate before publishing",
                    profile.id,
                    check.metric,
                    check.nvbandwidth_gbps,
                    check.napkin_bench_gbps,
                    check.ratio
                ));
            }
        }
    }
    Ok(())
}

fn validate_ceiling(id: &str, ceiling: &Ceiling) -> Result<(), String> {
    if ceiling.hbm_gbps <= 0.0 {
        return Err(format!("profile {id:?} has nonpositive ceiling.hbm_gbps"));
    }
    if ceiling.nvlink.both_directions_gbps() <= 0.0 {
        return Err(format!(
            "profile {id:?} has nonpositive ceiling.nvlink.both_directions_gbps"
        ));
    }
    if ceiling.compute_tflops.is_empty() {
        return Err(format!(
            "profile {id:?} has an empty ceiling.compute_tflops map"
        ));
    }
    if ceiling.source.is_empty() {
        return Err(format!("profile {id:?} has an empty ceiling.source"));
    }
    if let Some(network) = &ceiling.network {
        validate_network(id, network)?;
    }
    Ok(())
}

fn validate_network(id: &str, network: &Network) -> Result<(), String> {
    if !(network.nic_gbit_per_gpu.is_finite() && network.nic_gbit_per_gpu > 0.0) {
        return Err(format!(
            "profile {id:?} has nonpositive ceiling.network.nic_gbit_per_gpu"
        ));
    }
    if !(network.latency_us.is_finite() && network.latency_us > 0.0) {
        return Err(format!(
            "profile {id:?} has nonpositive ceiling.network.latency_us"
        ));
    }
    if network.gpus_per_node == 0 {
        return Err(format!(
            "profile {id:?} has zero ceiling.network.gpus_per_node"
        ));
    }
    if network.system.is_empty() || !network.source.contains("https://") {
        return Err(format!(
            "profile {id:?} ceiling.network needs a system and an https:// source"
        ));
    }
    Ok(())
}

fn load_collectives(
    nccl_dir: &Path,
    profiles: &[Profile],
) -> Result<Vec<CollectiveEvidence>, String> {
    let entries = fs::read_dir(nccl_dir)
        .map_err(|error| format!("cannot read {}: {error}", nccl_dir.display()))?;
    let required = [
        "run.json",
        "topo.txt",
        "nccl_topology.txt",
        "all_reduce_perf.txt",
        "all_reduce_perf.json",
        "all_gather_perf.txt",
        "all_gather_perf.json",
        "reduce_scatter_perf.txt",
        "reduce_scatter_perf.json",
    ];
    let mut evidence = Vec::new();
    for entry in entries {
        let directory = entry
            .map_err(|error| format!("cannot read entry in {}: {error}", nccl_dir.display()))?
            .path();
        if !directory.is_dir() {
            continue;
        }
        let name = directory
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("invalid NCCL evidence directory {}", directory.display()))?;
        let gpu = name
            .split_once('x')
            .map(|(gpu, _)| gpu)
            .ok_or_else(|| format!("NCCL evidence directory {name:?} must be <gpu>x<count>"))?;
        if !DATASHEET_IDS.contains(&gpu) {
            return Err(format!(
                "NCCL evidence directory {name:?} has GPU id {gpu:?} not in DATASHEET_IDS"
            ));
        }
        for file in required {
            let path = directory.join(file);
            if !path.is_file() {
                return Err(format!("missing NCCL evidence file {}", path.display()));
            }
        }
        let read = |name: &str| -> Result<String, String> {
            let path = directory.join(name);
            fs::read_to_string(&path)
                .map_err(|error| format!("cannot read {}: {error}", path.display()))
        };
        let logical_dir = format!("profiles/nccl-tests/{name}");
        let run_json = read("run.json")?;
        let reduce = read("all_reduce_perf.json")?;
        let gather = read("all_gather_perf.json")?;
        let scatter = read("reduce_scatter_perf.json")?;
        let item =
            collective::parse_evidence(&logical_dir, &run_json, [&reduce, &gather, &scatter])
                .map_err(|error| format!("invalid NCCL evidence in {logical_dir}: {error}"))?;
        if let Some(profile) = profiles.iter().find(|profile| profile.id == item.gpu)
            && let Some(measured) = &profile.measured
            && measured.device_name != item.device_name
        {
            return Err(format!(
                "NCCL evidence in {logical_dir} names {:?}, measured profile {} names {:?}",
                item.device_name, item.gpu, measured.device_name
            ));
        }
        if evidence.iter().any(|existing: &CollectiveEvidence| {
            existing.gpu == item.gpu
                && existing.gpu_count == item.gpu_count
                && existing.topology == item.topology
                && existing.dtype == item.dtype
        }) {
            return Err(format!(
                "duplicate NCCL evidence for {} × {} {} {}",
                item.gpu, item.gpu_count, item.topology, item.dtype
            ));
        }
        evidence.push(item);
    }
    evidence.sort_by(|left, right| {
        (
            &left.gpu,
            left.gpu_count,
            left.topology.to_string(),
            left.dtype.to_string(),
        )
            .cmp(&(
                &right.gpu,
                right.gpu_count,
                right.topology.to_string(),
                right.dtype.to_string(),
            ))
    });
    Ok(evidence)
}
