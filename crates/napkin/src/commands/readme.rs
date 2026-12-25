//! `napkin readme`: rewrites the `<!-- napkin ... -->` blocks in Markdown.

use std::fmt::Write as _;
use std::path::PathBuf;

use clap::Parser as _;
use napkin::{price, table};

use super::{Cli, Command};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Exit non-zero if the marker blocks are stale.
    #[arg(long)]
    check: bool,
    /// Rewrite the files in place (default when neither flag is given).
    #[arg(long, conflicts_with = "check")]
    write: bool,
    /// Markdown files to update.
    #[arg(default_value = "README.md", num_args = 1..)]
    paths: Vec<PathBuf>,
}

impl Args {
    pub(super) fn run(&self) -> Result<String, String> {
        let mut out = String::new();
        let mut stale = Vec::new();
        for path in &self.paths {
            let content = std::fs::read_to_string(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let updated = rewrite_markers(&content)?;
            if self.check {
                if updated == content {
                    let _ = writeln!(out, "{}: napkin blocks are current", path.display());
                } else {
                    stale.push(format!(
                        "{}: napkin blocks are stale; run `napkin readme --write`",
                        path.display()
                    ));
                }
            } else if updated != content {
                std::fs::write(path, &updated)
                    .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
                let _ = writeln!(out, "{}: napkin blocks updated", path.display());
            } else {
                let _ = writeln!(out, "{}: already current", path.display());
            }
        }
        if stale.is_empty() {
            Ok(out)
        } else {
            Err(stale.join("\n"))
        }
    }
}

const MARKER_PREFIX: &str = "<!-- napkin ";
const MARKER_END: &str = "<!-- /napkin -->";

fn parse(tokens: &[&str]) -> Result<Command, String> {
    Cli::try_parse_from(std::iter::once("napkin").chain(tokens.iter().copied()))
        .map(|cli| cli.command)
        .map_err(|error| error.to_string())
}

fn render_marker(command: &str) -> Result<String, String> {
    let tokens: Vec<&str> = command.split_whitespace().collect();
    match tokens.as_slice() {
        ["prices"] => Ok(table::prices(price::builtin()?)),
        ["example", args @ ..] => {
            let example = parse(args)?;
            if matches!(example, Command::Readme(_)) {
                return Err("example markers cannot run readme".to_owned());
            }
            let command_output = example.run()?;
            let mut rendered = format!("```text\n$ napkin {}\n{command_output}", args.join(" "));
            if !rendered.ends_with('\n') {
                rendered.push('\n');
            }
            rendered.push_str("```\n");
            Ok(rendered)
        }
        tokens => match parse(tokens)? {
            table @ (Command::Table(_)
            | Command::Summary(_)
            | Command::UnitCosts
            | Command::Variation
            | Command::Compare(_)
            | Command::Breakeven(_)) => table.run(),
            _ => Err(format!("unsupported marker command {command:?}")),
        },
    }
}

fn rewrite_markers(content: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut lines = content.lines().peekable();
    while let Some(line) = lines.next() {
        out.push_str(line);
        out.push('\n');
        if let Some(rest) = line.trim().strip_prefix(MARKER_PREFIX) {
            let command = rest.strip_suffix("-->").map_or(rest, |c| c).trim();
            let body = render_marker(command)?;
            out.push_str(&body);
            let mut closed = false;
            for skipped in lines.by_ref() {
                if skipped.trim() == MARKER_END {
                    out.push_str(skipped);
                    out.push('\n');
                    closed = true;
                    break;
                }
            }
            if !closed {
                return Err(format!("marker {line:?} has no {MARKER_END} line"));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collective_example_marker_renders_user_facing_command_output() -> Result<(), String> {
        let command = "example collective --gpu h100 --count 2 --topology nvlink --op all-reduce --bytes 16KiB";
        let output = render_marker(command)?;
        assert!(output.starts_with(
            "```text\n$ napkin collective --gpu h100 --count 2 --topology nvlink --op all-reduce --bytes 16KiB\n"
        ));
        assert!(output.contains("H100 SXM 80GB × 2 · nvlink · AllReduce · bf16 sum · 16 KiB"));
        assert!(output.ends_with("\n```\n"));
        Ok(())
    }
}
