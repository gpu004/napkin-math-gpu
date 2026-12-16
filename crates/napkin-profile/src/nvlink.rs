//! The datasheet `NVLink` figure and the one-way rate derived from it.

use std::fmt;

use serde::de::value::MapAccessDeserializer;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

/// `NVLink` bandwidth of one GPU to all its peers together.
///
/// NVIDIA publishes the sum of both directions, but a copy from one GPU to
/// another uses only one. The figure is kept in its own type, behind methods
/// that say which of the two they return, so that the sum cannot stand in for
/// a one-way rate: an H100 has 18 links × 25 GB/s each way, sold as 900 GB/s,
/// and `napkin estimate --ceiling --g2g 900GB` must divide by 450 GB/s.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Nvlink {
    both_directions_gbps: f64,
}

impl Nvlink {
    /// Datasheet total, both directions summed, GB/s (10^9 bytes/s).
    #[must_use]
    pub fn both_directions_gbps(self) -> f64 {
        self.both_directions_gbps
    }

    /// The most one GPU can send, or receive, over `NVLink`, GB/s.
    #[must_use]
    pub fn one_way_gbps(self) -> f64 {
        self.both_directions_gbps / 2.0
    }
}

/// Accepts only an object. A derived implementation would also accept the bare
/// array `"nvlink": [900]`, which drops the key that says the 900 is a sum.
impl<'de> Deserialize<'de> for Nvlink {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(NvlinkVisitor)
    }
}

struct NvlinkVisitor;

impl<'de> Visitor<'de> for NvlinkVisitor {
    type Value = Nvlink;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("struct Nvlink")
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Nvlink, A::Error> {
        let NvlinkFields {
            both_directions_gbps,
        } = NvlinkFields::deserialize(MapAccessDeserializer::new(map))?;
        Ok(Nvlink {
            both_directions_gbps,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NvlinkFields {
    both_directions_gbps: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error(json: &str) -> String {
        serde_json::from_str::<Nvlink>(json)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn one_way_is_half_the_published_total() {
        let h100: Nvlink = serde_json::from_str(r#"{"both_directions_gbps": 900}"#).unwrap();
        assert_eq!(h100.both_directions_gbps(), 900.0);
        assert_eq!(h100.one_way_gbps(), 450.0);
    }

    #[test]
    fn only_an_object_with_the_named_total_parses() {
        assert!(error("[900]").contains("invalid type: sequence"));
        assert!(error("900").contains("invalid type: integer"));
        assert!(error("{}").contains("missing field `both_directions_gbps`"));
        assert!(
            error(r#"{"both_directions_gbps": 900, "one_way_gbps": 450}"#)
                .contains("unknown field `one_way_gbps`")
        );
    }
}
