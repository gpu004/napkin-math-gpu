//! Dated GPU price records, as `prices/*.json` stores them.

use std::fmt;
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Age after which a price record should be re-checked.
pub const STALE_AFTER_DAYS: i64 = 90;

/// Unit used by a provider's listed price.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Per {
    Second,
    Minute,
    Hour,
    /// 365 days (8,760 hours). Azure quotes a 1-year reservation as one
    /// total for the term, e.g. $551,221 for an 8-GPU H100 VM.
    Year,
}

impl Per {
    #[must_use]
    pub fn seconds(self) -> f64 {
        match self {
            Self::Second => 1.0,
            Self::Minute => 60.0,
            Self::Hour => 3600.0,
            Self::Year => 365.0 * 86_400.0,
        }
    }
}

impl fmt::Display for Per {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Second => "s",
            Self::Minute => "min",
            Self::Hour => "h",
            Self::Year => "year",
        })
    }
}

/// Provider's purchase terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Terms {
    OnDemand,
    Spot,
    #[serde(rename = "1-year")]
    OneYear,
    #[serde(rename = "3-year")]
    ThreeYear,
}

impl Terms {
    /// Length of a reservation, savings plan, or committed-use discount, which
    /// bills every hour of the term whether or not a job is running.
    #[must_use]
    pub fn commitment_years(self) -> Option<u8> {
        match self {
            Self::OnDemand | Self::Spot => None,
            Self::OneYear => Some(1),
            Self::ThreeYear => Some(3),
        }
    }
}

impl fmt::Display for Terms {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OnDemand => "on-demand",
            Self::Spot => "spot",
            Self::OneYear => "1-year commitment",
            Self::ThreeYear => "3-year commitment",
        })
    }
}

/// Calendar date without a time zone, written `2026-11-05`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Date {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl Date {
    /// Converts this civil date to days since 1970-01-01.
    #[must_use]
    pub fn days_since_epoch(self) -> i64 {
        let year = i64::from(self.year) - i64::from(self.month <= 2);
        let era = year.div_euclid(400);
        let year_of_era = year - era * 400;
        let month = i64::from(self.month);
        let day_of_year =
            (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(self.day) - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        era * 146_097 + day_of_era - 719_468
    }

    /// Converts days since 1970-01-01 to a civil date.
    #[must_use]
    pub fn from_days(days: i64) -> Self {
        let days = days + 719_468;
        let era = days.div_euclid(146_097);
        let day_of_era = days - era * 146_097;
        let year_of_era =
            (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
        let mut year = year_of_era + era * 400;
        let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let month_prime = (5 * day_of_year + 2) / 153;
        let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
        let month = month_prime + if month_prime < 10 { 3 } else { -9 };
        year += i64::from(month <= 2);
        Self {
            year: i32::try_from(year).unwrap_or(if year < 0 { i32::MIN } else { i32::MAX }),
            month: u8::try_from(month).unwrap_or(1),
            day: u8::try_from(day).unwrap_or(1),
        }
    }

    /// Returns the current UTC calendar date when the system clock is valid.
    #[must_use]
    pub fn today() -> Option<Self> {
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
        let days = i64::try_from(seconds / 86_400).ok()?;
        Some(Self::from_days(days))
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

impl FromStr for Date {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        parse_date(text).ok_or_else(|| format!("invalid calendar date {text:?}"))
    }
}

fn parse_date(value: &str) -> Option<Date> {
    if value.len() != 10
        || value.as_bytes().get(4) != Some(&b'-')
        || value.as_bytes().get(7) != Some(&b'-')
    {
        return None;
    }
    let year = value.get(..4)?.parse::<i32>().ok()?;
    let month = value.get(5..7)?.parse::<u8>().ok()?;
    let day = value.get(8..)?.parse::<u8>().ok()?;
    if !value
        .bytes()
        .enumerate()
        .all(|(index, byte)| index == 4 || index == 7 || byte.is_ascii_digit())
        || !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
    {
        return None;
    }
    Some(Date { year, month, day })
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

impl TryFrom<String> for Date {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        text.parse()
    }
}

impl From<Date> for String {
    fn from(date: Date) -> Self {
        date.to_string()
    }
}

/// One provider price and its dated source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceRecord {
    pub id: String,
    pub provider: String,
    pub sku: String,
    pub gpu: String,
    /// GPUs the listed amount pays for: 1 for Modal's per-GPU price, 8 for
    /// an AWS `p5.48xlarge` instance.
    pub gpus: u32,
    pub currency: String,
    pub amount: f64,
    pub per: Per,
    pub terms: Terms,
    pub preemptible: bool,
    pub date: Date,
    pub source: String,
    pub note: String,
}

impl PriceRecord {
    /// Price formatted with its currency, billing unit, and the GPUs it buys.
    #[must_use]
    pub fn listed_price(&self) -> String {
        let price = if self.currency == "USD" {
            format!("${}/{per}", self.amount, per = self.per)
        } else {
            format!("{} {}/{per}", self.amount, self.currency, per = self.per)
        };
        if self.gpus == 1 {
            price
        } else {
            format!("{price} for {} GPUs", self.gpus)
        }
    }

    /// Terms formatted with any preemptibility qualifier.
    #[must_use]
    pub fn terms_label(&self) -> String {
        if self.preemptible {
            format!("{}, preemptible", self.terms)
        } else {
            self.terms.to_string()
        }
    }

    /// Price normalized to one GPU-hour.
    #[must_use]
    pub fn per_gpu_hour(&self) -> f64 {
        self.amount * 3600.0 / self.per.seconds() / f64::from(self.gpus)
    }

    /// Signed age in days relative to `today`.
    #[must_use]
    pub fn age_days(&self, today: Date) -> i64 {
        today.days_since_epoch() - self.date.days_since_epoch()
    }

    /// Whether this record is more than 90 days old.
    #[must_use]
    pub fn is_stale(&self, today: Date) -> bool {
        self.age_days(today) > STALE_AFTER_DAYS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_become_stale_after_ninety_days() {
        let record = PriceRecord {
            id: "sample".to_owned(),
            provider: "Provider".to_owned(),
            sku: "SKU".to_owned(),
            gpu: "h100".to_owned(),
            gpus: 1,
            currency: "USD".to_owned(),
            amount: 1.0,
            per: Per::Hour,
            terms: Terms::OnDemand,
            preemptible: false,
            date: Date {
                year: 2026,
                month: 10,
                day: 12,
            },
            source: "https://example.com".to_owned(),
            note: "note".to_owned(),
        };
        let today = record.date;
        assert_eq!(record.age_days(today), 0);
        assert!(!record.is_stale(today));
        assert!(!record.is_stale(Date::from_days(today.days_since_epoch() + 90)));
        assert!(record.is_stale(Date::from_days(today.days_since_epoch() + 91)));
    }

    #[test]
    fn date_conversions_round_trip_and_epoch_is_zero() {
        for date in [
            Date {
                year: 2028,
                month: 2,
                day: 29,
            },
            Date {
                year: 1970,
                month: 1,
                day: 1,
            },
        ] {
            assert_eq!(Date::from_days(date.days_since_epoch()), date);
        }
        assert_eq!(
            Date {
                year: 1970,
                month: 1,
                day: 1
            }
            .days_since_epoch(),
            0
        );
    }

    #[test]
    fn dates_that_are_not_on_the_calendar_do_not_parse() {
        assert_eq!(
            "2028-02-29".parse(),
            Ok(Date {
                year: 2028,
                month: 2,
                day: 29
            })
        );
        for text in [
            "2026-02-29",
            "2026-13-01",
            "2026-04-31",
            "2026-4-01",
            "today",
            "",
        ] {
            assert!(text.parse::<Date>().is_err(), "{text:?}");
        }
    }
}
