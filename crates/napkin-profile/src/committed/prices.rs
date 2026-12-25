//! Loads the price records under `prices/`.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use super::DATASHEET_IDS;
use crate::price::{Date, PriceRecord};

/// Loads every record in `prices/*.json`, in file-name order.
///
/// # Errors
/// Returns an error naming the first file that does not parse, or the first
/// record that breaks a rule, such as a source that is not an https:// URL.
pub fn load_prices(prices_dir: &Path) -> Result<Vec<PriceRecord>, String> {
    let entries = fs::read_dir(prices_dir)
        .map_err(|error| format!("cannot read {}: {error}", prices_dir.display()))?;
    let mut paths = entries
        .map(|entry| {
            entry
                .map(|entry| entry.path())
                .map_err(|error| format!("cannot read entry in {}: {error}", prices_dir.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    let mut records = Vec::new();
    let mut ids = BTreeSet::new();
    let mut one_price_per_provider_gpu_and_terms = BTreeSet::new();
    for path in paths {
        if !path.is_file()
            || path.extension().and_then(|extension| extension.to_str()) != Some("json")
        {
            continue;
        }
        let json = fs::read_to_string(&path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        let file_records: Vec<PriceRecord> = serde_json::from_str(&json).map_err(|error| {
            bad_date(&json)
                .unwrap_or_else(|| format!("invalid price JSON in {}: {error}", path.display()))
        })?;
        for record in file_records {
            validate_price(&record, &path)?;
            if !ids.insert(record.id.clone()) {
                return Err(format!("duplicate price record id {:?}", record.id));
            }
            if !one_price_per_provider_gpu_and_terms.insert((
                record.provider.clone(),
                record.gpu.clone(),
                record.terms,
            )) {
                return Err(format!(
                    "price record {:?} repeats another {} {} record with the same terms; `napkin breakeven` needs one",
                    record.id, record.provider, record.gpu
                ));
            }
            records.push(record);
        }
    }
    Ok(records)
}

fn validate_price(record: &PriceRecord, path: &Path) -> Result<(), String> {
    let source = path.display();
    if record.id.is_empty()
        || !record
            .id
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(format!(
            "price record in {source} has invalid id {:?}; expected [a-z0-9-]+",
            record.id
        ));
    }
    for (name, value) in [
        ("provider", record.provider.as_str()),
        ("sku", record.sku.as_str()),
        ("note", record.note.as_str()),
    ] {
        if value.trim().is_empty() {
            return Err(format!("price record {:?} has empty {name}", record.id));
        }
    }
    if !DATASHEET_IDS.contains(&record.gpu.as_str()) {
        return Err(format!(
            "price record {:?} has unknown gpu {:?}",
            record.id, record.gpu
        ));
    }
    if record.gpus == 0 {
        return Err(format!("price record {:?} covers zero GPUs", record.id));
    }
    if record.currency.len() != 3
        || !record
            .currency
            .bytes()
            .all(|byte| byte.is_ascii_uppercase())
    {
        return Err(format!(
            "price record {:?} has invalid currency {:?}",
            record.id, record.currency
        ));
    }
    if !(record.amount > 0.0 && record.amount.is_finite()) {
        return Err(format!(
            "price record {:?} has nonpositive or non-finite amount",
            record.id
        ));
    }
    if !record.source.starts_with("https://") {
        return Err(format!(
            "price record {:?} source must start with https://",
            record.id
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
struct DatedRecord {
    id: String,
    date: String,
}

/// Names the record whose date is why a file did not parse. `serde_json` can
/// only give the line, while every other rule here names the record.
fn bad_date(json: &str) -> Option<String> {
    let records: Vec<DatedRecord> = serde_json::from_str(json).ok()?;
    let record = records
        .into_iter()
        .find(|record| record.date.parse::<Date>().is_err())?;
    Some(format!(
        "price record {:?} has invalid calendar date {:?}",
        record.id, record.date
    ))
}
