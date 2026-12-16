//! Loads the files of each prediction-versus-observation case under
//! `validation/`.

use std::fs;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

/// The text of one case's files, such as `validation/h100-gemm-bf16/`.
/// `napkin validate` parses them when it renders its report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValidationCase {
    /// Directory name.
    pub id: String,
    /// `case.json`: the workload, prediction inputs and tolerance.
    pub case_json: String,
    /// `run.json`: what the Modal runner recorded.
    pub run_json: String,
    /// The file that `case.json` names as its observation.
    pub observation_json: String,
    /// `finding.md`.
    pub finding: String,
    /// Names of the evidence files that the report links to.
    pub source_files: Vec<String>,
}

/// Loads every case directory under `validation/`, sorted by name.
///
/// # Errors
/// Returns an error naming the first case with a missing file, or whose
/// `case.json` does not name an observation file in the same directory.
pub fn load_validation_cases(validation_dir: &Path) -> Result<Vec<ValidationCase>, String> {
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
        let case_json = read_case_file(&case_path, &id)?;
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
            (Some(Component::Normal(_)), None)
        ) {
            return Err(format!(
                "{} declares invalid observation.file {observation_file:?}; expected a filename",
                case_path.display()
            ));
        }
        let run_json = read_case_file(&case_dir.join("run.json"), &id)?;
        let observation_json = read_case_file(&case_dir.join(observation_file), &id)?;
        let finding = read_case_file(&case_dir.join("finding.md"), &id)?;
        let mut source_files = vec![
            "case.json".to_owned(),
            "run.json".to_owned(),
            observation_file.to_owned(),
        ];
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
        cases.push(ValidationCase {
            id,
            case_json,
            run_json,
            observation_json,
            finding,
            source_files,
        });
    }
    Ok(cases)
}

fn read_case_file(path: &Path, id: &str) -> Result<String, String> {
    if !path.is_file() {
        return Err(format!(
            "validation case {id:?} is missing required file {}",
            path.display()
        ));
    }
    fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
}
