use std::process::Command;

#[test]
fn refuses_to_run_outside_modal() {
    let out = Command::new(env!("CARGO_BIN_EXE_napkin-bench"))
        .args(["--quick", "--gpu-request", "H100!:2"])
        .env_remove("MODAL_TASK_ID")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("MODAL_TASK_ID"), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "");
}
