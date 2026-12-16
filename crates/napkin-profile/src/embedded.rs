//! The JSON form in which the `napkin` build embeds the profiles it has
//! checked and assembled. The build writes it and the estimator reads it.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{Measured, Nvbandwidth, Profile, Repeat};

/// Profiles with their runs and evidence attached.
///
/// [`Profile`] leaves those out of its own JSON, so that a datasheet file such
/// as `profiles/h100.json` cannot set them. Here each profile becomes an array
/// that holds the datasheet, then the measured run, the `NVBandwidth` evidence
/// and the repeats.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedProfiles(pub Vec<Profile>);

impl Serialize for EmbeddedProfiles {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(|profile| {
            (
                profile,
                &profile.measured,
                &profile.nvbandwidth,
                &profile.repeats,
            )
        }))
    }
}

impl<'de> Deserialize<'de> for EmbeddedProfiles {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        type Parts = (Profile, Option<Measured>, Option<Nvbandwidth>, Vec<Repeat>);
        let profiles = Vec::<Parts>::deserialize(deserializer)?
            .into_iter()
            .map(|(datasheet, measured, nvbandwidth, repeats)| Profile {
                measured,
                nvbandwidth,
                repeats,
                ..datasheet
            })
            .collect();
        Ok(Self(profiles))
    }
}

#[cfg(test)]
mod tests {
    /// Without `serde_json`'s `float_roundtrip` feature the H100 host RAM
    /// copy rate in `profiles/h100.measured.json` parses to the next `f64` up.
    #[test]
    fn json_floats_parse_to_the_nearest_f64() {
        let text = "117.46042190857735";
        let parsed: f64 = serde_json::from_str(text).unwrap();
        assert_eq!(parsed.to_bits(), text.parse::<f64>().unwrap().to_bits());
    }
}
