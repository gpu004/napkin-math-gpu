use std::io;
use std::process::Command;

const COMMIT: &str = "35b4181706c87ba488aab6c9fbf65d6a748c3696";

/// Runs `napkin-bench` outside Modal and returns why it refused. The missing
/// `MODAL_TASK_ID` is checked last, so seeing it means the arguments passed.
fn refusal(args: &[&str]) -> io::Result<String> {
    let out = Command::new(env!("CARGO_BIN_EXE_napkin-bench"))
        .args(["--gpu-request", "H100!:2"])
        .args(args)
        .env_remove("MODAL_TASK_ID")
        .output()?;
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "");
    Ok(stderr)
}

#[test]
fn refuses_to_run_outside_modal() {
    for args in [
        &["--harness-commit", COMMIT][..],
        &["--quick", "--harness-commit", COMMIT],
        &["--quick", "--harness-commit", "not recorded"],
        &["--evidence", "--harness-commit", "not recorded"],
    ] {
        let stderr = refusal(args).unwrap();
        assert!(stderr.contains("MODAL_TASK_ID"), "{args:?}: {stderr}");
    }
}

#[test]
fn refuses_to_run_without_a_usable_harness_commit() {
    for (args, reason) in [
        (&["--quick"][..], "--harness-commit is required"),
        (&["--harness-commit"], "--harness-commit needs a value"),
        (&["--harness-commit", "35b4181"], "40 lowercase hex digits"),
        (&["--harness-commit", ""], "40 lowercase hex digits"),
        (
            &["--harness-commit", "not recorded"],
            "only a --quick or --evidence run may be",
        ),
    ] {
        let stderr = refusal(args).unwrap();
        assert!(stderr.contains(reason), "{args:?}: {stderr}");
    }
}
