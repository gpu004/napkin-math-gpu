//! Breaks a copy of the committed data one file at a time. Every break must
//! stop the `napkin` build with an error that says what is wrong.

use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use napkin_profile::committed::{load_prices, load_profiles, load_validation_cases};

type TestResult = Result<(), Box<dyn Error>>;
type Break = fn(&Path) -> Result<(), Box<dyn Error>>;

static COPIES: AtomicUsize = AtomicUsize::new(0);

/// A copy of one data directory, such as `profiles/`, removed when dropped.
/// Tests run in parallel in one process, so each copy takes its own number.
struct DataCopy(PathBuf);

impl DataCopy {
    fn of(directory: &str) -> io::Result<Self> {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(directory);
        let copy = Self(std::env::temp_dir().join(format!(
            "napkin-committed-{}-{}",
            std::process::id(),
            COPIES.fetch_add(1, Ordering::Relaxed)
        )));
        copy_directory(&source, &copy.0)?;
        Ok(copy)
    }
}

impl Drop for DataCopy {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn copy_directory(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_directory(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// Changes the first `from` in a file, and fails if there is none, so that a
/// break cannot silently stop breaking anything when the data changes.
fn replace(path: &Path, from: &str, to: &str) -> TestResult {
    let text = fs::read_to_string(path)?;
    if !text.contains(from) {
        return Err(format!("{} does not contain {from:?}", path.display()).into());
    }
    fs::write(path, text.replacen(from, to, 1))?;
    Ok(())
}

fn first_file(directory: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let mut files = fs::read_dir(directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    files.sort();
    Ok(files.into_iter().next().ok_or("empty directory")?)
}

fn assert_each_break_is_rejected<T>(
    directory: &str,
    load: impl Fn(&Path) -> Result<T, String>,
    breaks: &[(&str, Break)],
) -> TestResult {
    let intact = DataCopy::of(directory)?;
    load(&intact.0)?;
    for (expected, apply) in breaks {
        let copy = DataCopy::of(directory)?;
        apply(&copy.0)?;
        let error = load(&copy.0)
            .err()
            .ok_or_else(|| format!("accepted, expected {expected:?}"))?;
        assert!(error.contains(expected), "{error}\nexpected {expected}");
    }
    Ok(())
}

#[test]
fn broken_datasheets_are_rejected() -> TestResult {
    assert_each_break_is_rejected(
        "profiles",
        load_profiles,
        &[
            ("missing datasheet profile for \"b300\"", |profiles| {
                fs::remove_file(profiles.join("b300.json"))?;
                fs::remove_file(profiles.join("b300.measured.json"))?;
                fs::remove_dir_all(profiles.join("nvbandwidth/b300x2"))?;
                Ok(())
            }),
            (
                "b300.measured.json has no matching datasheet file",
                |profiles| Ok(fs::remove_file(profiles.join("b300.json"))?),
            ),
            ("t4.json (id \"t4\" is not in DATASHEET_IDS)", |profiles| {
                fs::copy(profiles.join("h100.json"), profiles.join("t4.json"))?;
                Ok(())
            }),
            ("does not match file stem \"h100\"", |profiles| {
                replace(&profiles.join("h100.json"), "\"h100\"", "\"a100\"")
            }),
            ("unknown field `measured`", |profiles| {
                replace(&profiles.join("h100.json"), "{", "{\"measured\": null,")
            }),
            ("has nonpositive ceiling.hbm_gbps", |profiles| {
                replace(&profiles.join("h100.json"), "3350", "0")
            }),
            (
                "profile \"h100\" has nonpositive ceiling.nvlink.both_directions_gbps",
                |profiles| {
                    replace(
                        &profiles.join("h100.json"),
                        "\"both_directions_gbps\": 900",
                        "\"both_directions_gbps\": 0",
                    )
                },
            ),
            (
                "unknown field `one_way_gbps`, expected `both_directions_gbps`",
                |profiles| {
                    replace(
                        &profiles.join("h100.json"),
                        "\"both_directions_gbps\": 900",
                        "\"both_directions_gbps\": 900, \"one_way_gbps\": 450",
                    )
                },
            ),
            ("has zero ceiling.network.gpus_per_node", |profiles| {
                replace(
                    &profiles.join("h100.json"),
                    "\"gpus_per_node\": 8",
                    "\"gpus_per_node\": 0",
                )
            }),
        ],
    )
}

#[test]
fn broken_runs_and_evidence_are_rejected() -> TestResult {
    assert_each_break_is_rejected(
        "profiles",
        load_profiles,
        &[
            ("has failing check \"elementwise_add\"", |profiles| {
                replace(
                    &profiles.join("h100.measured.json"),
                    "\"elementwise_add\": true",
                    "\"elementwise_add\": false",
                )
            }),
            (
                "NVBandwidth evidence in b300x2 has no measured profile",
                |profiles| Ok(fs::remove_file(profiles.join("b300.measured.json"))?),
            ),
            ("is missing required file", |profiles| {
                Ok(fs::remove_file(
                    profiles.join("nvbandwidth/h100x2/topo.txt"),
                )?)
            }),
            ("declares 4 GPUs but the capture has 2", |profiles| {
                Ok(fs::rename(
                    profiles.join("nvbandwidth/h100x2"),
                    profiles.join("nvbandwidth/h100x4"),
                )?)
            }),
            ("h100 GPU0→GPU1 cross-check differs", |profiles| {
                replace(
                    &profiles.join("h100.measured.json"),
                    "\"g2g_forward_gbps\": 395.",
                    "\"g2g_forward_gbps\": 295.",
                )
            }),
            ("names no profile", |profiles| {
                Ok(fs::rename(
                    profiles.join("repeats/h100"),
                    profiles.join("repeats/h200"),
                )?)
            }),
            ("notes.txt: unexpected file in repeats", |profiles| {
                Ok(fs::write(profiles.join("repeats/h100/notes.txt"), "")?)
            }),
            ("has failing check \"elementwise_add\"", |profiles| {
                replace(
                    &first_file(&profiles.join("repeats/h100"))?,
                    "\"elementwise_add\": true",
                    "\"elementwise_add\": false",
                )
            }),
            ("missing NCCL evidence file", |profiles| {
                Ok(fs::remove_file(
                    profiles.join("nccl-tests/h100x8/all_gather_perf.txt"),
                )?)
            }),
            ("has GPU id \"h200\" not in DATASHEET_IDS", |profiles| {
                Ok(fs::rename(
                    profiles.join("nccl-tests/h100x8"),
                    profiles.join("nccl-tests/h200x8"),
                )?)
            }),
            (
                "invalid NCCL evidence in profiles/nccl-tests/h100x2",
                |profiles| {
                    replace(
                        &profiles.join("nccl-tests/h100x2/all_reduce_perf.json"),
                        "\"validation\"",
                        "\"unvalidated\"",
                    )
                },
            ),
        ],
    )
}

#[test]
fn broken_prices_are_rejected() -> TestResult {
    assert_each_break_is_rejected(
        "prices",
        load_prices,
        &[
            ("invalid price JSON in ", |prices| {
                replace(&prices.join("modal.json"), "\"note\"", "\"remark\"")
            }),
            (
                "unknown variant `2-year`, expected one of `on-demand`, `spot`, `1-year`, `3-year`",
                |prices| replace(&prices.join("aws.json"), "\"1-year\"", "\"2-year\""),
            ),
            (
                "price record \"modal-a100\" has invalid calendar date \"2026-02-30\"",
                |prices| replace(&prices.join("modal.json"), "2026-12-25", "2026-02-30"),
            ),
            (
                "price record \"modal-a100\" has unknown gpu \"t4\"",
                |prices| {
                    replace(
                        &prices.join("modal.json"),
                        "\"gpu\": \"a100\"",
                        "\"gpu\": \"t4\"",
                    )
                },
            ),
            (
                "price record \"modal-a100\" source must start with https://",
                |prices| replace(&prices.join("modal.json"), "\"https://", "\"http://"),
            ),
            ("duplicate price record id \"modal-a100\"", |prices| {
                replace(
                    &prices.join("modal.json"),
                    "\"modal-h100\"",
                    "\"modal-a100\"",
                )
            }),
            (
                "price record \"aws-h100-1y\" repeats another AWS h100 record with the same terms",
                |prices| replace(&prices.join("aws.json"), "\"1-year\"", "\"on-demand\""),
            ),
        ],
    )
}

#[test]
fn broken_validation_cases_are_rejected() -> TestResult {
    assert_each_break_is_rejected(
        "validation",
        load_validation_cases,
        &[
            ("is missing required file", |validation| {
                Ok(fs::remove_file(
                    validation.join("h100-tiny-kernels/finding.md"),
                )?)
            }),
            ("must declare observation.file as a string", |validation| {
                replace(
                    &validation.join("h100-tiny-kernels/case.json"),
                    "\"file\": \"timer.json\"",
                    "\"file\": 1",
                )
            }),
            (
                "declares invalid observation.file \"../h100-gemm-bf16/timer.json\"",
                |validation| {
                    replace(
                        &validation.join("h100-tiny-kernels/case.json"),
                        "\"file\": \"timer.json\"",
                        "\"file\": \"../h100-gemm-bf16/timer.json\"",
                    )
                },
            ),
        ],
    )
}
