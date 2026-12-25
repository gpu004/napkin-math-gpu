//! `napkin`: the GPU napkin-math CLI.

mod commands;

use std::process::ExitCode;

use clap::Parser as _;

use commands::Cli;

fn main() -> ExitCode {
    match Cli::parse().command.run() {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("napkin: {err}");
            ExitCode::from(2)
        }
    }
}
