use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use napkin_profile::collective::{Collective, CollectiveEvidence, Curve, CurvePoint, Topology};
use napkin_profile::{
    Access, Bandwidth, Ceiling, CopyPath, Dtype, Endpoint, GemmAlgo, GemmCheck, GemmShape,
    GemmShapeSuite, GpuState, Latency, Measured, Network, Nvbandwidth, Profile, Repeat, RoundState,
    Span, Statistic, tflops,
};
use serde::Deserialize;

const DATASHEET_IDS: [&str; 4] = ["a100", "h100", "b200", "b300"];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PriceRecordInput {
    id: String,
    provider: String,
    sku: String,
    gpu: String,
    gpus: u32,
    currency: String,
    amount: f64,
    per: PricePerInput,
    terms: PriceTermsInput,
    preemptible: bool,
    date: String,
    source: String,
    note: String,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum PricePerInput {
    Second,
    Minute,
    Hour,
    Year,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum PriceTermsInput {
    OnDemand,
    Spot,
    #[serde(rename = "1-year")]
    OneYear,
    #[serde(rename = "3-year")]
    ThreeYear,
}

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

#[derive(Debug)]
struct ValidationCasePaths {
    id: String,
    observation_file: String,
    source_files: Vec<String>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("napkin build.rs: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").map_err(|e| e.to_string())?;
    let profiles_dir = Path::new(&manifest_dir).join("../../profiles");
    println!("cargo:rerun-if-changed={}", profiles_dir.display());
    let nvbandwidth_dir = profiles_dir.join("nvbandwidth");
    println!("cargo:rerun-if-changed={}", nvbandwidth_dir.display());
    let paths = profile_paths(&profiles_dir, &nvbandwidth_dir)?;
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
    let profiles = load_profiles(&paths.datasheets, &paths.measured)?;
    let nccl_dir = profiles_dir.join("nccl-tests");
    println!("cargo:rerun-if-changed={}", nccl_dir.display());
    let collectives = load_collectives(&nccl_dir, &profiles)?;
    let profiles = attach_nvbandwidth(profiles, &paths.nvbandwidth)?;
    let profiles = attach_repeats(profiles, &profiles_dir.join("repeats"))?;
    validate_transfer_cross_checks(&profiles)?;
    let generated = emit_profiles(&profiles, &collectives);
    let out_dir = env::var("OUT_DIR").map_err(|e| e.to_string())?;
    let output = Path::new(&out_dir).join("profiles.rs");
    fs::write(&output, generated)
        .map_err(|error| format!("cannot write {}: {error}", output.display()))?;
    let prices_dir = Path::new(&manifest_dir).join("../../prices");
    println!("cargo:rerun-if-changed={}", prices_dir.display());
    let prices = load_prices(&prices_dir)?;
    let output = Path::new(&out_dir).join("prices.rs");
    fs::write(&output, emit_prices(&prices)?)
        .map_err(|error| format!("cannot write {}: {error}", output.display()))?;
    let validation_dir = Path::new(&manifest_dir).join("../../validation");
    println!("cargo:rerun-if-changed={}", validation_dir.display());
    let validation_cases = load_validation_cases(&validation_dir)?;
    let output = Path::new(&out_dir).join("validation.rs");
    fs::write(&output, emit_validation_cases(&validation_cases))
        .map_err(|error| format!("cannot write {}: {error}", output.display()))?;
    Ok(())
}

fn load_validation_cases(validation_dir: &Path) -> Result<Vec<ValidationCasePaths>, String> {
    let entries = fs::read_dir(validation_dir)
        .map_err(|error| format!("cannot read {}: {error}", validation_dir.display()))?;
    let mut paths = entries
        .map(|entry| {
            entry.map(|entry| entry.path()).map_err(|error| {
                format!("cannot read entry in {}: {error}", validation_dir.display())
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    let mut cases = Vec::new();
    for case_dir in paths.into_iter().filter(|path| path.is_dir()) {
        let id = case_dir
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("validation case path {} is not UTF-8", case_dir.display()))?
            .to_owned();
        let case_path = case_dir.join("case.json");
        require_validation_file(&case_path, &id)?;
        let case_json = fs::read_to_string(&case_path)
            .map_err(|error| format!("cannot read {}: {error}", case_path.display()))?;
        let case: serde_json::Value = serde_json::from_str(&case_json)
            .map_err(|error| format!("invalid case JSON in {}: {error}", case_path.display()))?;
        let observation_file = case
            .get("observation")
            .and_then(|observation| observation.get("file"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                format!(
                    "{} must declare observation.file as a string",
                    case_path.display()
                )
            })?;
        let mut components = Path::new(observation_file).components();
        if !matches!(
            (components.next(), components.next()),
            (Some(std::path::Component::Normal(_)), None)
        ) {
            return Err(format!(
                "{} declares invalid observation.file {observation_file:?}; expected a filename",
                case_path.display()
            ));
        }
        let run_path = case_dir.join("run.json");
        let observation_path = case_dir.join(observation_file);
        let finding_path = case_dir.join("finding.md");
        for path in [&run_path, &observation_path, &finding_path] {
            require_validation_file(path, &id)?;
        }
        let mut source_files = vec!["case.json".to_owned(), "run.json".to_owned()];
        source_files.push(observation_file.to_owned());
        for name in [
            "nvidia-smi.csv",
            "timer.txt",
            "profiler.txt",
            "followup.json",
        ] {
            if case_dir.join(name).is_file() && !source_files.iter().any(|file| file == name) {
                source_files.push(name.to_owned());
            }
        }
        cases.push(ValidationCasePaths {
            id,
            observation_file: observation_file.to_owned(),
            source_files,
        });
    }
    Ok(cases)
}

fn require_validation_file(path: &Path, id: &str) -> Result<(), String> {
    if path.is_file() {
        Ok(())
    } else {
        Err(format!(
            "validation case {id:?} is missing required file {}",
            path.display()
        ))
    }
}

fn emit_validation_cases(cases: &[ValidationCasePaths]) -> String {
    let mut generated = String::from("static GENERATED_VALIDATION_CASES: &[EmbeddedCase] = &[\n");
    for case in cases {
        let _ = writeln!(
            generated,
            "    EmbeddedCase {{ id: {:?}, case_json: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../validation/{}/case.json\")), run_json: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../validation/{}/run.json\")), observation_json: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../validation/{}/{}\")), finding: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../validation/{}/finding.md\")), source_files: &{:?} }},",
            case.id, case.id, case.id, case.id, case.observation_file, case.id, case.source_files
        );
    }
    generated.push_str("];\n");
    generated
}

fn load_prices(prices_dir: &Path) -> Result<Vec<PriceRecordInput>, String> {
    let entries = fs::read_dir(prices_dir)
        .map_err(|error| format!("cannot read {}: {error}", prices_dir.display()))?;
    let mut paths = entries
        .map(|entry| {
            entry
                .map(|entry| entry.path())
                .map_err(|error| format!("cannot read entry in {}: {error}", prices_dir.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    let mut records = Vec::new();
    let mut ids = std::collections::BTreeSet::new();
    // `napkin breakeven` pairs one provider's H100 and B200 prices under the
    // same terms, so each provider may list one price per GPU and terms.
    let mut offers = std::collections::BTreeSet::new();
    for path in paths {
        if !path.is_file()
            || path.extension().and_then(|extension| extension.to_str()) != Some("json")
        {
            continue;
        }
        let json = fs::read_to_string(&path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        let file_records: Vec<PriceRecordInput> = serde_json::from_str(&json)
            .map_err(|error| format!("invalid price JSON in {}: {error}", path.display()))?;
        for record in file_records {
            validate_price(&record, &path)?;
            if !ids.insert(record.id.clone()) {
                return Err(format!("duplicate price record id {:?}", record.id));
            }
            if !offers.insert((record.provider.clone(), record.gpu.clone(), record.terms)) {
                return Err(format!(
                    "price record {:?} repeats another {} {} record with the same terms",
                    record.id, record.provider, record.gpu
                ));
            }
            records.push(record);
        }
    }
    Ok(records)
}

fn validate_price(record: &PriceRecordInput, path: &Path) -> Result<(), String> {
    let source = path.display();
    if record.id.is_empty()
        || !record
            .id
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(format!(
            "price record in {source} has invalid id {:?}; expected [a-z0-9-]+",
            record.id
        ));
    }
    for (name, value) in [
        ("provider", record.provider.as_str()),
        ("sku", record.sku.as_str()),
        ("note", record.note.as_str()),
    ] {
        if value.trim().is_empty() {
            return Err(format!("price record {:?} has empty {name}", record.id));
        }
    }
    if !DATASHEET_IDS.contains(&record.gpu.as_str()) {
        return Err(format!(
            "price record {:?} has unknown gpu {:?}",
            record.id, record.gpu
        ));
    }
    if record.gpus == 0 {
        return Err(format!("price record {:?} covers zero GPUs", record.id));
    }
    if record.currency.len() != 3
        || !record
            .currency
            .bytes()
            .all(|byte| byte.is_ascii_uppercase())
    {
        return Err(format!(
            "price record {:?} has invalid currency {:?}",
            record.id, record.currency
        ));
    }
    if !(record.amount > 0.0 && record.amount.is_finite()) {
        return Err(format!(
            "price record {:?} has nonpositive or non-finite amount",
            record.id
        ));
    }
    if !record.source.starts_with("https://") {
        return Err(format!(
            "price record {:?} source must start with https://",
            record.id
        ));
    }
    if parse_date(&record.date).is_none() {
        return Err(format!(
            "price record {:?} has invalid calendar date {:?}",
            record.id, record.date
        ));
    }
    Ok(())
}

fn parse_date(value: &str) -> Option<(i32, u8, u8)> {
    if value.len() != 10
        || value.as_bytes().get(4) != Some(&b'-')
        || value.as_bytes().get(7) != Some(&b'-')
    {
        return None;
    }
    let year = value.get(..4)?.parse::<i32>().ok()?;
    let month = value.get(5..7)?.parse::<u8>().ok()?;
    let day = value.get(8..)?.parse::<u8>().ok()?;
    if !value
        .bytes()
        .enumerate()
        .all(|(index, byte)| index == 4 || index == 7 || byte.is_ascii_digit())
        || !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
    {
        return None;
    }
    Some((year, month, day))
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn emit_prices(prices: &[PriceRecordInput]) -> Result<String, String> {
    let mut generated = String::from(
        "#[expect(clippy::unreadable_literal, reason = \"preserve source price precision\")]\nstatic GENERATED_PRICES: &[PriceRecord] = &[\n",
    );
    for record in prices {
        let (year, month, day) = parse_date(&record.date)
            .ok_or_else(|| format!("invalid date in price record {:?}", record.id))?;
        let per = match record.per {
            PricePerInput::Second => "Per::Second",
            PricePerInput::Minute => "Per::Minute",
            PricePerInput::Hour => "Per::Hour",
            PricePerInput::Year => "Per::Year",
        };
        let terms = match record.terms {
            PriceTermsInput::OnDemand => "Terms::OnDemand",
            PriceTermsInput::Spot => "Terms::Spot",
            PriceTermsInput::OneYear => "Terms::Commitment { years: 1 }",
            PriceTermsInput::ThreeYear => "Terms::Commitment { years: 3 }",
        };
        let _ = writeln!(
            generated,
            "    PriceRecord {{ id: {:?}, provider: {:?}, sku: {:?}, gpu: {:?}, gpus: {}, currency: {:?}, amount: {:?}_f64, per: {per}, terms: {terms}, preemptible: {}, date: Date {{ year: {year}, month: {month}, day: {day} }}, source: {:?}, note: {:?} }},",
            record.id,
            record.provider,
            record.sku,
            record.gpu,
            record.gpus,
            record.currency,
            record.amount,
            record.preemptible,
            record.source,
            record.note
        );
    }
    generated.push_str("];\n");
    Ok(generated)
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

fn load_profiles(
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
            let measured: Measured = serde_json::from_str(&json).map_err(|error| {
                format!(
                    "invalid measured profile JSON in {}: {error}",
                    measured_path.display()
                )
            })?;
            validate_measured(id, &profile.modal_gpu, &measured)?;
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
    println!("cargo:rerun-if-changed={}", repeats_dir.display());
    if !repeats_dir.exists() {
        return Ok(profiles);
    }
    let entries = fs::read_dir(repeats_dir)
        .map_err(|error| format!("cannot read {}: {error}", repeats_dir.display()))?;
    for entry in entries {
        let dir = entry
            .map_err(|error| format!("cannot read entry in {}: {error}", repeats_dir.display()))?
            .path();
        println!("cargo:rerun-if-changed={}", dir.display());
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
            let repeat = load_repeat(&path, id, &profile.modal_gpu, canonical)?;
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

/// Parses one repeat and checks it against the canonical run it will be
/// compared with. A repeat must pass every check a canonical run passes, and
/// match its Modal request and device, with one GPU UUID per device.
fn load_repeat(
    path: &Path,
    id: &str,
    modal_gpu: &str,
    canonical: &Measured,
) -> Result<Repeat, String> {
    if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
        return Err(format!("unexpected file in repeats: {}", path.display()));
    }
    let json = fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let repeat: Repeat = serde_json::from_str(&json)
        .map_err(|error| format!("invalid repeat JSON in {}: {error}", path.display()))?;
    validate_measured(id, modal_gpu, &repeat.measured)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    require_same(
        path,
        "gpu_request",
        &repeat.measured.gpu_request,
        &canonical.gpu_request,
    )?;
    require_same(
        path,
        "device_name",
        &repeat.measured.device_name,
        &canonical.device_name,
    )?;
    if usize::try_from(repeat.measured.device_count).ok() != Some(repeat.host.gpu_uuids.len()) {
        return Err(format!(
            "{}: {} GPU UUIDs for {} devices",
            path.display(),
            repeat.host.gpu_uuids.len(),
            repeat.measured.device_count
        ));
    }
    Ok(repeat)
}

fn require_same(path: &Path, field: &str, repeat: &str, canonical: &str) -> Result<(), String> {
    if repeat == canonical {
        return Ok(());
    }
    Err(format!(
        "{}: {field} {repeat:?} differs from the canonical profile's {canonical:?}",
        path.display()
    ))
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
    if ceiling.nvlink_gbps <= 0.0 {
        return Err(format!(
            "profile {id:?} has nonpositive ceiling.nvlink_gbps"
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
    let mut shape_ids = std::collections::BTreeSet::new();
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
        let item = napkin_profile::collective::parse_evidence(
            &logical_dir,
            &run_json,
            [&reduce, &gather, &scatter],
        )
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

fn emit_profiles(profiles: &[Profile], collectives: &[CollectiveEvidence]) -> String {
    let mut generated = String::from("fn generated_profiles() -> Vec<Profile> {\n    vec![\n");
    for profile in profiles {
        generated.push_str("        generated_profile_");
        generated.push_str(&profile.id);
        generated.push_str("(),\n");
    }
    generated.push_str("    ]\n}\n");
    for profile in profiles {
        emit_profile(profile, &mut generated);
    }
    generated.push_str("fn generated_collectives() -> Vec<CollectiveEvidence> {\n    vec![\n");
    for (index, _) in collectives.iter().enumerate() {
        let _ = writeln!(generated, "        generated_collective_{index}(),");
    }
    generated.push_str("    ]\n}\n");
    for (index, evidence) in collectives.iter().enumerate() {
        emit_collective(index, evidence, &mut generated);
        for (curve_index, curve) in evidence.curves.iter().enumerate() {
            emit_curve(index, curve_index, curve, &mut generated);
        }
    }
    generated
}

fn emit_collective(index: usize, evidence: &CollectiveEvidence, generated: &mut String) {
    let fields = [
        ("gpu", string_literal(&evidence.gpu)),
        ("device_name", string_literal(&evidence.device_name)),
        ("gpu_count", format!("{}_u32", evidence.gpu_count)),
        ("topology", topology_literal(evidence.topology).to_owned()),
        ("dtype", dtype_literal(evidence.dtype).to_owned()),
        ("redop", string_literal(&evidence.redop)),
        ("rank_layout", string_literal(&evidence.rank_layout)),
        ("modal_request", string_literal(&evidence.modal_request)),
        ("captured_at", string_literal(&evidence.captured_at)),
        ("driver_version", string_literal(&evidence.driver_version)),
        ("nccl_version", string_literal(&evidence.nccl_version)),
        ("nccl_tests", string_literal(&evidence.nccl_tests)),
        ("raw_dir", string_literal(&evidence.raw_dir)),
    ];
    let _ = writeln!(
        generated,
        "fn generated_collective_{index}() -> CollectiveEvidence {{\n    CollectiveEvidence {{"
    );
    for (field, value) in fields {
        emit_field(generated, "        ", field, &value);
    }
    generated.push_str("        curves: vec![\n");
    for curve_index in 0..evidence.curves.len() {
        let _ = writeln!(
            generated,
            "            generated_curve_{index}_{curve_index}(),"
        );
    }
    generated.push_str("        ],\n    }\n}\n");
}

fn emit_curve(evidence_index: usize, curve_index: usize, curve: &Curve, generated: &mut String) {
    let collective = match curve.collective {
        Collective::AllReduce => "Collective::AllReduce",
        Collective::AllGather => "Collective::AllGather",
        Collective::ReduceScatter => "Collective::ReduceScatter",
    };
    let _ = writeln!(
        generated,
        "#[expect(clippy::unreadable_literal, reason = \"preserve NCCL evidence precision\")]\nfn generated_curve_{evidence_index}_{curve_index}() -> Curve {{\n    Curve {{\n        collective: {collective},\n        command: {},\n        points: vec![",
        string_literal(&curve.command),
    );
    for point in &curve.points {
        emit_curve_point(point, generated);
    }
    generated.push_str("        ],\n    }\n}\n");
}

fn emit_curve_point(point: &CurvePoint, generated: &mut String) {
    let _ = writeln!(
        generated,
        "            CurvePoint {{ bytes: {}_u64, time_us: {}, algbw_gbps: {}, busbw_gbps: {} }},",
        point.bytes,
        float_literal(point.time_us),
        float_literal(point.algbw_gbps),
        float_literal(point.busbw_gbps)
    );
}

fn topology_literal(topology: Topology) -> &'static str {
    match topology {
        Topology::Nvlink => "Topology::Nvlink",
        Topology::Pcie => "Topology::Pcie",
        Topology::Rdma => "Topology::Rdma",
    }
}

fn emit_profile(profile: &Profile, generated: &mut String) {
    let Profile {
        id,
        name,
        architecture,
        modal_gpu,
        memory_gb,
        ceiling,
        measured,
        nvbandwidth,
        repeats,
    } = profile;
    let Ceiling {
        hbm_gbps,
        nvlink_gbps,
        compute_tflops,
        source,
        network,
    } = ceiling;
    if measured.is_some() {
        generated.push_str(
            "#[expect(clippy::unreadable_literal, reason = \"preserve source profile precision\")]\n",
        );
    }
    generated.push_str("fn generated_profile_");
    generated.push_str(id);
    generated.push_str("() -> Profile {\n    Profile {\n");
    emit_field(generated, "        ", "id", &string_literal(id));
    emit_field(generated, "        ", "name", &string_literal(name));
    emit_field(
        generated,
        "        ",
        "architecture",
        &string_literal(architecture),
    );
    emit_field(
        generated,
        "        ",
        "modal_gpu",
        &string_literal(modal_gpu),
    );
    emit_field(
        generated,
        "        ",
        "memory_gb",
        &float_literal(*memory_gb),
    );
    generated.push_str("        ceiling: Ceiling {\n");
    emit_field(
        generated,
        "            ",
        "hbm_gbps",
        &float_literal(*hbm_gbps),
    );
    emit_field(
        generated,
        "            ",
        "nvlink_gbps",
        &float_literal(*nvlink_gbps),
    );
    emit_field(
        generated,
        "            ",
        "compute_tflops",
        &dtype_map(compute_tflops),
    );
    emit_field(generated, "            ", "source", &string_literal(source));
    let network = network
        .as_ref()
        .map_or_else(|| "None".to_owned(), emit_network);
    emit_field(generated, "            ", "network", &network);
    generated.push_str("        },\n");
    let measured = measured.as_ref().map_or_else(
        || "None".to_owned(),
        |measured| format!("Some({})", measured_literal(measured)),
    );
    emit_field(generated, "        ", "measured", &measured);
    let nvbandwidth = nvbandwidth
        .as_ref()
        .map_or_else(|| "None".to_owned(), emit_nvbandwidth);
    emit_field(generated, "        ", "nvbandwidth", &nvbandwidth);
    let repeat_calls = (0..repeats.len())
        .map(|index| format!("generated_repeat_{id}_{index}()"))
        .collect::<Vec<_>>()
        .join(", ");
    emit_field(
        generated,
        "        ",
        "repeats",
        &format!("vec![{repeat_calls}]"),
    );
    generated.push_str("    }\n}\n");
    emit_repeats(id, repeats, generated);
}

fn emit_repeats(id: &str, repeats: &[Repeat], generated: &mut String) {
    for (index, repeat) in repeats.iter().enumerate() {
        let _ = writeln!(
            generated,
            "#[expect(clippy::unreadable_literal, reason = \"preserve source profile precision\")]\n\
             fn generated_repeat_{id}_{index}() -> Repeat {{\n    Repeat {{\n        host: Host {{ \
             cloud_provider: {}, region: {}, task_id: {}, gpu_uuids: {} }},\n        measured: {},\n    }}\n}}",
            string_literal(&repeat.host.cloud_provider),
            string_literal(&repeat.host.region),
            string_literal(&repeat.host.task_id),
            string_vec(&repeat.host.gpu_uuids),
            measured_literal(&repeat.measured),
        );
    }
}

fn emit_network(network: &Network) -> String {
    let Network {
        system,
        nic_gbit_per_gpu,
        gpus_per_node,
        latency_us,
        source,
    } = network;
    format!(
        "Some(Network {{ system: {}, nic_gbit_per_gpu: {}, gpus_per_node: {gpus_per_node}_u32, latency_us: {}, source: {} }})",
        string_literal(system),
        float_literal(*nic_gbit_per_gpu),
        float_literal(*latency_us),
        string_literal(source),
    )
}

fn emit_nvbandwidth(evidence: &Nvbandwidth) -> String {
    let fields = [
        ("version", string_literal(&evidence.version)),
        ("git_version", string_literal(&evidence.git_version)),
        ("repository", string_literal(&evidence.repository)),
        ("commit", string_literal(&evidence.commit)),
        ("command", string_vec(&evidence.command)),
        ("captured_at", string_literal(&evidence.captured_at)),
        ("gpu_request", string_literal(&evidence.gpu_request)),
        ("driver_version", string_literal(&evidence.driver_version)),
        (
            "cuda_runtime_version",
            string_literal(&evidence.cuda_runtime_version),
        ),
        (
            "cuda_driver_version",
            string_literal(&evidence.cuda_driver_version),
        ),
        ("devices", string_vec(&evidence.devices)),
        ("pcie_links", pcie_links_literal(&evidence.pcie_links)),
        ("topology", string_literal(&evidence.topology)),
        ("buffer_bytes", format!("{}_u64", evidence.buffer_bytes)),
        ("samples", format!("{}_u32", evidence.samples)),
        (
            "statistic",
            match evidence.statistic {
                Statistic::Median => "Statistic::Median".to_owned(),
                Statistic::Mean => "Statistic::Mean".to_owned(),
            },
        ),
        ("verified", evidence.verified.to_string()),
        ("bandwidths", bandwidths_literal(&evidence.bandwidths)),
        ("latencies", latencies_literal(&evidence.latencies)),
    ];
    let mut generated = String::from("Some(Nvbandwidth {\n");
    for (name, value) in fields {
        emit_field(&mut generated, "            ", name, &value);
    }
    generated.push_str("        })");
    generated
}

fn string_vec(values: &[String]) -> String {
    format!(
        "vec![{}]",
        values
            .iter()
            .map(|value| string_literal(value))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn pcie_links_literal(links: &[napkin_profile::PcieLink]) -> String {
    let links = links
        .iter()
        .map(|link| {
            format!(
                "PcieLink {{ r#gen: {}_u8, gen_max: {}_u8, width: {}_u8, width_max: {}_u8 }}",
                link.r#gen, link.gen_max, link.width, link.width_max
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("vec![{links}]")
}

fn bandwidths_literal(bandwidths: &[Bandwidth]) -> String {
    let bandwidths = bandwidths
        .iter()
        .map(|bandwidth| {
            let path = match bandwidth.path {
                CopyPath::Ce => "CopyPath::Ce",
                CopyPath::Sm => "CopyPath::Sm",
            };
            let access = match bandwidth.access {
                Some(Access::Read) => "Some(Access::Read)",
                Some(Access::Write) => "Some(Access::Write)",
                None => "None",
            };
            format!(
                "Bandwidth {{ testcase: {}, path: {path}, access: {access}, src: {}, dst: {}, initiator: {}_u32, gbps: {} }}",
                string_literal(&bandwidth.testcase),
                endpoint_literal(bandwidth.src),
                endpoint_literal(bandwidth.dst),
                bandwidth.initiator,
                float_literal(bandwidth.gbps)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("vec![{bandwidths}]")
}

fn latencies_literal(latencies: &[Latency]) -> String {
    let latencies = latencies
        .iter()
        .map(|latency| {
            format!(
                "Latency {{ testcase: {}, a: {}, b: {}, ns: {} }}",
                string_literal(&latency.testcase),
                endpoint_literal(latency.a),
                endpoint_literal(latency.b),
                float_literal(latency.ns)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("vec![{latencies}]")
}

fn endpoint_literal(endpoint: Endpoint) -> String {
    match endpoint {
        Endpoint::Host => "Endpoint::Host".to_owned(),
        Endpoint::Gpu(index) => format!("Endpoint::Gpu({index}_u32)"),
    }
}

fn measured_literal(measured: &Measured) -> String {
    let Measured {
        captured_at,
        gpu_request,
        mode,
        device_name,
        device_count,
        compute_capability,
        sm_count,
        memory_bytes,
        driver_version,
        cuda_version,
        rounds,
        launch_us,
        sync_us,
        host_copy_gbps,
        h2d_gbps,
        d2h_gbps,
        pcie_gen,
        pcie_gen_max,
        pcie_gen_host_max,
        pcie_width,
        pcie_width_max,
        h2d_latency_us,
        d2h_latency_us,
        hbm_gbps,
        elementwise_gbps,
        hbm_latency_ns,
        g2g_gbps,
        g2g_forward_gbps,
        g2g_reverse_gbps,
        g2g_latency_us,
        compute_tflops,
        gemm_shape,
        gemm_shapes,
        checks,
        samples_ms,
        gpu_state,
    } = measured;
    let fields = [
        ("captured_at", string_literal(captured_at)),
        ("gpu_request", string_literal(gpu_request)),
        ("mode", format!("RunMode::{mode:?}")),
        ("device_name", string_literal(device_name)),
        ("device_count", format!("{device_count}_u32")),
        ("compute_capability", string_literal(compute_capability)),
        ("sm_count", format!("{sm_count}_u32")),
        ("memory_bytes", format!("{memory_bytes}_u64")),
        ("driver_version", string_literal(driver_version)),
        ("cuda_version", string_literal(cuda_version)),
        ("rounds", format!("{rounds}_u32")),
        ("launch_us", float_literal(*launch_us)),
        ("sync_us", option_float_literal(*sync_us)),
        ("host_copy_gbps", float_literal(*host_copy_gbps)),
        ("h2d_gbps", float_literal(*h2d_gbps)),
        ("d2h_gbps", float_literal(*d2h_gbps)),
        ("pcie_gen", option_u8_literal(*pcie_gen)),
        ("pcie_gen_max", option_u8_literal(*pcie_gen_max)),
        ("pcie_gen_host_max", option_u8_literal(*pcie_gen_host_max)),
        ("pcie_width", option_u8_literal(*pcie_width)),
        ("pcie_width_max", option_u8_literal(*pcie_width_max)),
        ("h2d_latency_us", option_float_literal(*h2d_latency_us)),
        ("d2h_latency_us", option_float_literal(*d2h_latency_us)),
        ("hbm_gbps", float_literal(*hbm_gbps)),
        ("elementwise_gbps", float_literal(*elementwise_gbps)),
        ("hbm_latency_ns", option_float_literal(*hbm_latency_ns)),
        ("g2g_gbps", option_float_literal(*g2g_gbps)),
        ("g2g_forward_gbps", option_float_literal(*g2g_forward_gbps)),
        ("g2g_reverse_gbps", option_float_literal(*g2g_reverse_gbps)),
        ("g2g_latency_us", option_float_literal(*g2g_latency_us)),
        ("compute_tflops", dtype_map(compute_tflops)),
        (
            "gemm_shape",
            format!(
                "[{}_u32, {}_u32, {}_u32]",
                gemm_shape[0], gemm_shape[1], gemm_shape[2]
            ),
        ),
        (
            "gemm_shapes",
            gemm_shape_suite_literal(gemm_shapes.as_ref()),
        ),
        ("checks", bool_map(checks)),
        ("samples_ms", samples_map(samples_ms)),
        (
            "gpu_state",
            gpu_state
                .as_ref()
                .map_or_else(|| "None".to_owned(), gpu_state_literal),
        ),
    ];
    let mut generated = String::from("Measured {\n");
    for (name, value) in fields {
        emit_field(&mut generated, "            ", name, &value);
    }
    generated.push_str("        }");
    generated
}

fn gemm_shapes_literal(shapes: &[GemmShape]) -> String {
    let values = shapes
        .iter()
        .map(gemm_shape_literal)
        .collect::<Vec<_>>()
        .join(",\n                ");
    format!("vec![{values}]")
}

fn gemm_shape_suite_literal(suite: Option<&GemmShapeSuite>) -> String {
    let Some(suite) = suite else {
        return "None".to_owned();
    };
    format!(
        "Some(GemmShapeSuite {{ captured_at: {}, gpu_request: {}, device_name: {}, driver_version: {}, cuda_version: {}, library: {}, pcie_gen: {}, pcie_width: {}, shapes: {}, checks: {}, samples_ms: {}, gpu_state: {} }})",
        string_literal(&suite.captured_at),
        string_literal(&suite.gpu_request),
        string_literal(&suite.device_name),
        string_literal(&suite.driver_version),
        string_literal(&suite.cuda_version),
        string_literal(&suite.library),
        option_u8_literal(suite.pcie_gen),
        option_u8_literal(suite.pcie_width),
        gemm_shapes_literal(&suite.shapes),
        bool_map(&suite.checks),
        samples_map(&suite.samples_ms),
        suite
            .gpu_state
            .as_ref()
            .map_or_else(|| "None".to_owned(), gpu_state_literal),
    )
}

fn gemm_shape_literal(shape: &GemmShape) -> String {
    let GemmShape {
        name,
        m,
        n,
        k,
        dtype,
        compute_type,
        scale_type,
        trans_a,
        trans_b,
        lda,
        ldb,
        ldc,
        epilogue,
        algorithm,
        workspace_limit_bytes,
        tflops,
        check,
    } = shape;
    format!(
        "GemmShape {{ name: {}, m: {m}_u32, n: {n}_u32, k: {k}_u32, dtype: {}, compute_type: {}, scale_type: {}, trans_a: {}, trans_b: {}, lda: {lda}_u32, ldb: {ldb}_u32, ldc: {ldc}_u32, epilogue: {}, algorithm: {}, workspace_limit_bytes: {workspace_limit_bytes}_u64, tflops: {}, check: {} }}",
        string_literal(name),
        dtype_literal(*dtype),
        string_literal(compute_type),
        string_literal(scale_type),
        string_literal(trans_a),
        string_literal(trans_b),
        string_literal(epilogue),
        gemm_algo_literal(algorithm),
        float_literal(*tflops),
        gemm_check_literal(check),
    )
}

fn gemm_algo_literal(algo: &GemmAlgo) -> String {
    format!(
        "GemmAlgo {{ id: {}, tile: {}, stages: {}, split_k: {}, reduction_scheme: {}, cta_swizzling: {}, custom_option: {}, workspace_bytes: {}_u64, waves: {} }}",
        algo.id,
        algo.tile,
        algo.stages,
        algo.split_k,
        algo.reduction_scheme,
        algo.cta_swizzling,
        algo.custom_option,
        algo.workspace_bytes,
        float_literal(algo.waves),
    )
}

fn gemm_check_literal(check: &GemmCheck) -> String {
    format!(
        "GemmCheck {{ sampled: {}_u32, max_abs_error: {}, rtol: {}, atol: {}, passed: {} }}",
        check.sampled,
        float_literal(check.max_abs_error),
        float_literal(check.rtol),
        float_literal(check.atol),
        check.passed,
    )
}

fn emit_field(generated: &mut String, indent: &str, name: &str, value: &str) {
    let _ = writeln!(generated, "{indent}{name}: {value},");
}

fn string_literal(value: &str) -> String {
    format!("{value:?}.to_owned()")
}

fn float_literal(value: f64) -> String {
    format!("{value:?}_f64")
}

fn option_float_literal(value: Option<f64>) -> String {
    value.map_or_else(
        || "None".to_owned(),
        |value| format!("Some({})", float_literal(value)),
    )
}

fn option_u8_literal(value: Option<u8>) -> String {
    value.map_or_else(|| "None".to_owned(), |value| format!("Some({value}_u8)"))
}

fn dtype_literal(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::Fp4 => "Dtype::Fp4",
        Dtype::Fp8 => "Dtype::Fp8",
        Dtype::Fp16 => "Dtype::Fp16",
        Dtype::Bf16 => "Dtype::Bf16",
        Dtype::Tf32 => "Dtype::Tf32",
        Dtype::Fp32 => "Dtype::Fp32",
    }
}

fn dtype_map(values: &BTreeMap<Dtype, f64>) -> String {
    let entries = values
        .iter()
        .map(|(dtype, value)| format!("({}, {})", dtype_literal(*dtype), float_literal(*value)))
        .collect::<Vec<_>>()
        .join(", ");
    format!("BTreeMap::from([{entries}])")
}

fn bool_map(values: &BTreeMap<String, bool>) -> String {
    let entries = values
        .iter()
        .map(|(name, value)| format!("({}, {value})", string_literal(name)))
        .collect::<Vec<_>>()
        .join(", ");
    format!("BTreeMap::from([{entries}])")
}

fn samples_map(values: &BTreeMap<String, Vec<f64>>) -> String {
    let entries = values
        .iter()
        .map(|(name, samples)| {
            let samples = samples
                .iter()
                .map(|sample| float_literal(*sample))
                .collect::<Vec<_>>()
                .join(", ");
            format!("({}, vec![{samples}])", string_literal(name))
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("BTreeMap::from([{entries}])")
}

fn gpu_state_literal(state: &GpuState) -> String {
    let GpuState {
        source,
        poll_interval_ms,
        max_sm_clock_mhz,
        max_mem_clock_mhz,
        power_limit_w,
        warmup_ms,
        round_ms,
        rounds,
    } = state;
    let rounds = rounds
        .iter()
        .map(|(name, rounds)| {
            let rounds = rounds
                .iter()
                .map(round_state_literal)
                .collect::<Vec<_>>()
                .join(", ");
            format!("({}, vec![{rounds}])", string_literal(name))
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "Some(GpuState {{ source: {}, poll_interval_ms: {}, max_sm_clock_mhz: {max_sm_clock_mhz}_u32, \
         max_mem_clock_mhz: {max_mem_clock_mhz}_u32, power_limit_w: {}, warmup_ms: {}, \
         round_ms: {}, rounds: BTreeMap::from([{rounds}]) }})",
        string_literal(source),
        float_literal(*poll_interval_ms),
        float_literal(*power_limit_w),
        float_literal(*warmup_ms),
        float_literal(*round_ms),
    )
}

fn round_state_literal(round: &RoundState) -> String {
    let RoundState {
        polls,
        wall_ms,
        sm_clock_mhz,
        mem_clock_mhz,
        power_w,
        temperature_c,
        clock_limit_reasons,
    } = round;
    let reasons = clock_limit_reasons
        .iter()
        .map(|(name, count)| format!("({}, {count}_u32)", string_literal(name)))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "RoundState {{ polls: {polls}_u32, wall_ms: {}, sm_clock_mhz: {}, mem_clock_mhz: {}, power_w: {}, \
         temperature_c: {}, clock_limit_reasons: BTreeMap::from([{reasons}]) }}",
        float_literal(*wall_ms),
        option_span_literal(*sm_clock_mhz),
        option_span_literal(*mem_clock_mhz),
        option_float_literal(*power_w),
        option_span_literal(*temperature_c),
    )
}

fn option_span_literal(span: Option<Span>) -> String {
    span.map_or_else(
        || "None".to_owned(),
        |Span { min, median, max }| {
            format!(
                "Some(Span {{ min: {}, median: {}, max: {} }})",
                float_literal(min),
                float_literal(median),
                float_literal(max)
            )
        },
    )
}
