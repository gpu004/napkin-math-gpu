//! Checks `profiles/`, `prices/` and `validation/` and embeds them in the
//! crate, so that a bad file fails the build and never a user's run.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use napkin_profile::committed::{DATASHEET_IDS, load_profiles};
use napkin_profile::embedded::EmbeddedProfiles;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// The directory that holds `profiles/`, `prices/` and `validation/`, seen
/// from this crate's manifest.
const DATA_DIR: &str = "../..";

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
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").map_err(|error| error.to_string())?;
    let out_dir = env::var("OUT_DIR").map_err(|error| error.to_string())?;
    let data_dir = Path::new(&manifest_dir).join(DATA_DIR);
    let out_dir = Path::new(&out_dir);

    let (profiles, collectives) = load_profiles(&watched(&data_dir, "profiles"))?;
    embed(&out_dir.join("profiles.json"), &EmbeddedProfiles(profiles))?;
    embed(&out_dir.join("collectives.json"), &collectives)?;

    let prices = load_prices(&watched(&data_dir, "prices"))?;
    let output = out_dir.join("prices.rs");
    fs::write(&output, emit_prices(&prices)?)
        .map_err(|error| format!("cannot write {}: {error}", output.display()))?;
    let validation_cases = load_validation_cases(&watched(&data_dir, "validation"))?;
    let output = out_dir.join("validation.rs");
    fs::write(&output, emit_validation_cases(&validation_cases))
        .map_err(|error| format!("cannot write {}: {error}", output.display()))?;
    Ok(())
}

/// Names one data directory and has Cargo run this script again when any file
/// in it changes.
fn watched(data_dir: &Path, name: &str) -> PathBuf {
    let directory = data_dir.join(name);
    println!("cargo:rerun-if-changed={}", directory.display());
    directory
}

/// Writes checked values as JSON for the crate to `include_str!`.
///
/// The crate parses that JSON with the same type when `napkin` runs. Parsing
/// it here first, and comparing, means that a user can never be the first to
/// meet a value that JSON cannot carry.
fn embed<T: Serialize + DeserializeOwned + PartialEq>(
    output: &Path,
    values: &T,
) -> Result<(), String> {
    let json = serde_json::to_string(values)
        .map_err(|error| format!("cannot serialize {}: {error}", output.display()))?;
    let parsed: T = serde_json::from_str(&json)
        .map_err(|error| format!("cannot parse {} back: {error}", output.display()))?;
    if parsed != *values {
        return Err(format!(
            "{} parses back to different values",
            output.display()
        ));
    }
    fs::write(output, json).map_err(|error| format!("cannot write {}: {error}", output.display()))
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
