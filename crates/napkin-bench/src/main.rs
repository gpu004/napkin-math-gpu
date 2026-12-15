//! `napkin-bench`: measures one or two GPUs and prints a `Measured` JSON
//! profile on stdout. Progress goes to stderr. Exits non-zero if any
//! correctness check fails.

mod cuda;
mod gpu_state;
mod stats;

use std::process::ExitCode;

use napkin_profile::HarnessCommit;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut quick = false;
    let mut evidence = false;
    let mut gpu_request = String::new();
    let mut harness_commit: Option<HarnessCommit> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => quick = true,
            "--evidence" => evidence = true,
            "--gpu-request" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("napkin-bench: --gpu-request needs a value");
                    return ExitCode::from(2);
                }
                gpu_request.clone_from(&args[i]);
            }
            "--harness-commit" => {
                i += 1;
                let parsed = args
                    .get(i)
                    .ok_or_else(|| "--harness-commit needs a value".to_owned())
                    .and_then(|value| value.parse());
                match parsed {
                    Ok(commit) => harness_commit = Some(commit),
                    Err(error) => {
                        eprintln!("napkin-bench: {error}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--help" | "-h" => {
                eprintln!(
                    "usage: napkin-bench --harness-commit <40-hex commit> [--quick] [--evidence] [--gpu-request \"H100!:2\"]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("napkin-bench: unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }
    let Some(harness_commit) = harness_commit else {
        eprintln!(
            "napkin-bench: --harness-commit is required: the output must say which version of this repository made it"
        );
        return ExitCode::from(2);
    };
    // `modal/bench.py --ab` passes `--evidence`: its output goes to
    // `target/evidence/` and never becomes a profile, so it may come from edits
    // that are not committed yet. The build rejects it as a profile all the same.
    if !quick && !evidence && harness_commit == HarnessCommit::NotRecorded {
        eprintln!(
            "napkin-bench: only a --quick or --evidence run may be \"{harness_commit}\"; commit the harness and pass its full hash"
        );
        return ExitCode::from(2);
    }
    // Canonical profiles must come from the Modal GPUs named in
    // `modal/bench.py`, so a run on someone's workstation must not produce
    // a profile that looks like one. Modal sets `MODAL_TASK_ID` in every
    // container it starts, and nowhere else.
    if std::env::var_os("MODAL_TASK_ID").is_none() {
        eprintln!(
            "napkin-bench: MODAL_TASK_ID is not set; run it on Modal with `modal run modal/bench.py --gpu h100`"
        );
        return ExitCode::from(2);
    }
    let cfg = if quick {
        cuda::Config::quick()
    } else {
        cuda::Config::full()
    };
    match cuda::run(&cfg, &gpu_request, harness_commit) {
        Ok(measured) => match serde_json::to_string_pretty(&measured) {
            Ok(json) => {
                println!("{json}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("napkin-bench: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("napkin-bench: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Current UTC date/time as `YYYY-MM-DD`, without a chrono dependency.
#[must_use]
fn iso_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = (secs / 86_400).cast_signed();
    let secs_of_day = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60
    )
}
