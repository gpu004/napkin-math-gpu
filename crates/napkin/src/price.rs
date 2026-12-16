//! Built-in GPU prices. `build.rs` checks `prices/` and embeds it as JSON;
//! types come from `napkin-profile`.

use std::sync::LazyLock;

pub use napkin_profile::price::*;

static BUILTIN: LazyLock<Result<Vec<PriceRecord>, String>> = LazyLock::new(|| {
    serde_json::from_str(include_str!(concat!(env!("OUT_DIR"), "/prices.json")))
        .map_err(|error| format!("cannot read the built-in price records: {error}"))
});

/// Returns all built-in price records in file-name order.
///
/// # Errors
/// Returns an error if the embedded JSON does not parse. The build parses the
/// same JSON with the same types, so a crate that compiled does not reach it.
pub fn builtin() -> Result<&'static [PriceRecord], String> {
    BUILTIN.as_deref().map_err(Clone::clone)
}

/// Finds a built-in price record by its identifier.
///
/// # Errors
/// Returns an error if no record has this identifier, or as [`builtin`].
pub fn find(id: &str) -> Result<&'static PriceRecord, String> {
    builtin()?
        .iter()
        .find(|record| record.id == id)
        .ok_or_else(|| format!("no price record {id:?}; run `napkin prices` or pass --price"))
}

/// Pairs each `gpu_a` record with the `gpu_b` record from the same provider,
/// terms, and currency, in record order. AWS on-demand `p5.48xlarge` (H100)
/// pairs with AWS on-demand `p6-b200.48xlarge` (B200); GCP's spot H100 has no
/// partner if GCP lists no spot B200. `prices/` may hold one record per
/// provider, GPU, and terms, so each record has at most one partner.
#[must_use]
pub fn pairs<'a>(
    records: &'a [PriceRecord],
    gpu_a: &str,
    gpu_b: &str,
) -> Vec<(&'a PriceRecord, &'a PriceRecord)> {
    records
        .iter()
        .filter(|a| a.gpu == gpu_a)
        .filter_map(|a| {
            records
                .iter()
                .find(|b| {
                    b.gpu == gpu_b
                        && b.provider == a.provider
                        && b.terms == a.terms
                        && b.currency == a.currency
                })
                .map(|b| (a, b))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile;
    use std::collections::BTreeSet;

    #[test]
    fn builtin_records_have_unique_ids_and_known_gpus() {
        let records = builtin().unwrap();
        let ids: BTreeSet<&str> = records.iter().map(|record| record.id.as_str()).collect();
        assert_eq!(ids.len(), records.len());
        for record in records {
            assert!(profile::find(&record.gpu).is_ok(), "{}", record.gpu);
        }
    }

    #[test]
    fn modal_h100_hourly_price_is_normalized() {
        let record = find("modal-h100").unwrap();
        assert!((record.per_gpu_hour() - 3.9492).abs() < 1e-12);
    }

    #[test]
    fn instance_price_is_divided_across_its_gpus() {
        let record = find("aws-h100").unwrap();
        assert_eq!(record.gpus, 8);
        assert!((record.per_gpu_hour() - 55.04 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn yearly_reservation_is_spread_over_8760_hours() {
        let record = find("azure-h100-1y").unwrap();
        assert_eq!(record.per, Per::Year);
        assert!((record.per_gpu_hour() - 551_221.0 / 8760.0 / 8.0).abs() < 1e-9);
    }

    #[test]
    fn listed_price_includes_currency_billing_unit_and_gpus() {
        let mut record = find("modal-h100").unwrap().clone();
        assert_eq!(record.listed_price(), "$0.001097/s");
        record.currency = "EUR".to_owned();
        assert_eq!(record.listed_price(), "0.001097 EUR/s");
        assert_eq!(
            find("azure-h100-1y").unwrap().listed_price(),
            "$551221/year for 8 GPUs"
        );
    }

    #[test]
    fn terms_label_includes_preemptibility_and_commitment_length() {
        let mut record = find("modal-h100").unwrap().clone();
        assert_eq!(record.terms_label(), "on-demand, preemptible");
        record.preemptible = false;
        assert_eq!(record.terms_label(), "on-demand");
        assert_eq!(
            find("gcp-b200-3y").unwrap().terms_label(),
            "3-year commitment"
        );
    }

    #[test]
    fn pairs_match_provider_and_terms() {
        let ids: Vec<(&str, &str)> = pairs(builtin().unwrap(), "h100", "b200")
            .into_iter()
            .map(|(a, b)| (a.id.as_str(), b.id.as_str()))
            .collect();
        for pair in [
            ("aws-h100", "aws-b200"),
            ("gcp-h100-spot", "gcp-b200-spot"),
            ("modal-h100", "modal-b200"),
        ] {
            assert!(ids.contains(&pair), "{ids:?}");
        }
        assert!(!ids.iter().any(|(a, _)| *a == "gcp-h100"), "{ids:?}");
        assert!(!ids.iter().any(|(a, _)| a.starts_with("azure")), "{ids:?}");
    }

    #[test]
    fn today_is_current_or_later_than_price_cutoff() {
        assert!(Date::today().is_some_and(|today| {
            today
                >= Date {
                    year: 2026,
                    month: 11,
                    day: 5,
                }
        }));
    }
}
