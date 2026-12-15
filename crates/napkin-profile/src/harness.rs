//! Which version of this repository produced a benchmark run.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Capture time of the newest run made before `napkin-bench` recorded its
/// commit. Only runs up to here may be committed as "not recorded". Never move
/// this date: a newer run without a commit has to be measured again.
const LAST_UNRECORDED_CAPTURE: &str = "2026-11-05T23:50:21Z";

const NOT_RECORDED: &str = "not recorded";

/// The commit of this repository that `napkin-bench` was built from. It tells
/// whether a run came before or after a harness fix such as #32, which a
/// capture time cannot: a run can be made from an old checkout.
///
/// In JSON and on the command line it is either the full hash, 40 lowercase
/// hex digits, or `"not recorded"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum HarnessCommit {
    Commit([u8; 20]),
    /// The run predates this record, or it is a `--quick` run of files that
    /// match no commit.
    NotRecorded,
}

impl HarnessCommit {
    /// The first 7 hex digits, for tables, or `"not recorded"`.
    #[must_use]
    pub fn short(self) -> String {
        let mut text = self.to_string();
        if matches!(self, Self::Commit(_)) {
            text.truncate(7);
        }
        text
    }

    /// Checks that a run captured at `captured_at` may be committed with this
    /// harness commit.
    pub(crate) fn check_recorded(self, captured_at: &str) -> Result<(), String> {
        if self == Self::NotRecorded
            && !(is_utc_timestamp(captured_at) && captured_at <= LAST_UNRECORDED_CAPTURE)
        {
            return Err(format!(
                "its harness_commit is {NOT_RECORDED:?}, which only runs captured up to {LAST_UNRECORDED_CAPTURE} may say; this one was captured {captured_at:?}"
            ));
        }
        Ok(())
    }
}

/// Whether `text` looks like `2026-11-05T23:50:21Z`. Text in this one format
/// sorts by time, so it can be compared with a date without parsing it.
fn is_utc_timestamp(text: &str) -> bool {
    let pattern = b"0000-00-00T00:00:00Z";
    text.len() == pattern.len()
        && text.bytes().zip(pattern).all(|(byte, expected)| {
            byte == *expected || (*expected == b'0' && byte.is_ascii_digit())
        })
}

impl fmt::Display for HarnessCommit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Commit(hash) => hash.iter().try_for_each(|byte| write!(f, "{byte:02x}")),
            Self::NotRecorded => f.write_str(NOT_RECORDED),
        }
    }
}

impl FromStr for HarnessCommit {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        if text == NOT_RECORDED {
            return Ok(Self::NotRecorded);
        }
        parse_hash(text).map(Self::Commit).ok_or_else(|| {
            format!(
                "harness commit {text:?} is neither 40 lowercase hex digits, as `git rev-parse HEAD` prints, nor {NOT_RECORDED:?}"
            )
        })
    }
}

fn parse_hash(text: &str) -> Option<[u8; 20]> {
    let digits = text
        .bytes()
        .map(|byte| match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        })
        .collect::<Option<Vec<u8>>>()?;
    let (pairs, unpaired) = digits.as_chunks::<2>();
    if !unpaired.is_empty() {
        return None;
    }
    let bytes: Vec<u8> = pairs.iter().map(|[high, low]| high << 4 | low).collect();
    bytes.try_into().ok()
}

impl TryFrom<String> for HarnessCommit {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        text.parse()
    }
}

impl From<HarnessCommit> for String {
    fn from(commit: HarnessCommit) -> Self {
        commit.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HASH: &str = "35b4181706c87ba488aab6c9fbf65d6a748c3696";

    #[test]
    fn full_commits_and_not_recorded_round_trip() {
        for (text, short) in [(HASH, "35b4181"), (NOT_RECORDED, NOT_RECORDED)] {
            let commit: HarnessCommit = text.parse().unwrap();
            assert_eq!(commit.to_string(), text);
            assert_eq!(commit.short(), short);
        }
    }

    #[test]
    fn malformed_commits_do_not_parse() {
        let one_digit_more = format!("{HASH}0");
        let uppercase = HASH.to_uppercase();
        let dirty = format!("{HASH}-dirty");
        let not_hex = HASH.replace('b', "g");
        for text in [
            "",
            "35b4181",
            "main",
            &HASH[1..],
            &one_digit_more,
            &uppercase,
            &dirty,
            &not_hex,
        ] {
            assert!(text.parse::<HarnessCommit>().is_err(), "{text:?}");
        }
    }

    #[test]
    fn only_runs_up_to_the_cutoff_may_lack_a_commit() {
        let check = |captured_at: &str| HarnessCommit::NotRecorded.check_recorded(captured_at);
        assert!(check("2026-10-12T22:23:05Z").is_ok());
        assert!(check(LAST_UNRECORDED_CAPTURE).is_ok());
        for captured_at in [
            "2026-11-05T23:50:22Z",
            "2027-01-01T00:00:00Z",
            "",
            "01/02/2027",
            "2026-11-05",
        ] {
            assert!(check(captured_at).is_err(), "{captured_at:?}");
        }
        let recorded: HarnessCommit = HASH.parse().unwrap();
        assert!(recorded.check_recorded("2027-01-01T00:00:00Z").is_ok());
    }
}
