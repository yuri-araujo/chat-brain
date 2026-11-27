//! egui interface for interactive mode.

pub mod explorer;
pub mod overlay;
pub mod theme;

use crate::settings::DateFormat;

const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/// Formats a UTC unix timestamp in seconds according to the user's chosen `DateFormat`.
pub fn format_date(unix: f64, fmt: DateFormat) -> String {
    let (year, month, day) = civil_from_days((unix / 86_400.0).floor() as i64);
    match fmt {
        DateFormat::DmySlash => format!("{day:02}/{month:02}/{year:04}"),
        DateFormat::Iso => format!("{year:04}-{month:02}-{day:02}"),
        DateFormat::MdySlash => format!("{month:02}/{day:02}/{year:04}"),
        DateFormat::DmyDot => format!("{day:02}.{month:02}.{year:04}"),
        DateFormat::ShortMonth => {
            let mon = MONTHS.get(month.saturating_sub(1) as usize).copied().unwrap_or("Jan");
            format!("{day:02} {mon} {year:04}")
        }
    }
}

/// Days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_dates_across_leap_days_and_formats() {
        assert_eq!(format_date(0.0, DateFormat::Iso), "1970-01-01");
        assert_eq!(format_date(1_738_368_000.0, DateFormat::Iso), "2025-02-01");
        assert_eq!(format_date(1_738_368_000.0, DateFormat::DmySlash), "01/02/2025");
        assert_eq!(format_date(1_738_368_000.0, DateFormat::MdySlash), "02/01/2025");
        assert_eq!(format_date(1_738_368_000.0, DateFormat::DmyDot), "01.02.2025");
        assert_eq!(format_date(1_738_368_000.0, DateFormat::ShortMonth), "01 Feb 2025");
        assert_eq!(format_date(951_782_400.0, DateFormat::DmySlash), "29/02/2000");
        assert_eq!(format_date(-1.0, DateFormat::Iso), "1969-12-31");
    }
}
