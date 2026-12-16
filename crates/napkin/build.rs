//! Checks `profiles/`, `prices/` and `validation/` and embeds them in the
//! crate, so that a bad file fails the build and never a user's run.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use napkin_profile::committed::{load_prices, load_profiles, load_validation_cases};
use napkin_profile::embedded::EmbeddedProfiles;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// The directory that holds `profiles/`, `prices/` and `validation/`, seen
/// from this crate's manifest.
const DATA_DIR: &str = "../..";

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

    embed(
        &out_dir.join("prices.json"),
        &load_prices(&watched(&data_dir, "prices"))?,
    )?;
    embed(
        &out_dir.join("validation.json"),
        &load_validation_cases(&watched(&data_dir, "validation"))?,
    )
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
