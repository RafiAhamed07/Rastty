//! Comma-separated values loading for `RustML`.
//!
//! Math note: a CSV with `n` data rows and `k` numeric columns becomes an
//! `n×k` `Matrix` of features plus an optional length-`n` target vector.
//! Every error reports the 1-based line number it appears on; nothing
//! panics.
//!
//! Ownership note: `parse_csv` borrows `text` and produces an owned
//! `Dataset`; `load_csv` owns the file contents it reads from disk.

use crate::linalg::Matrix;
use crate::MlError;
use std::fs;

/// A loaded CSV dataset: a feature matrix and an optional target vector.
///
/// `xs` holds all non-target columns (`n` rows × `k` cols). `ys` holds the
/// target column (`n` elements) when `target_col` was `Some`; otherwise it
/// is empty. `xs.rows() == ys.len()` always holds.
///
/// Math note: row `i` of `xs` is the feature vector for sample `i`; `ys[i]`
/// is its target (when present).
///
/// # Examples
///
/// ```
/// use rustml::data::parse_csv;
///
/// let data = parse_csv("1.0,2.0\n3.0,4.0", false, None).unwrap();
/// assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
/// assert!(data.ys.is_empty());
/// ```
#[derive(Debug)]
pub struct Dataset {
    pub xs: Matrix,
    pub ys: Vec<f64>,
}

/// Parse CSV text into a [`Dataset`].
///
/// Comma-separated, numeric fields only. Quoted fields are not supported — a
/// `"` anywhere in the input is an error. CRLF, lone `CR`, trailing newlines
/// and blank lines are tolerated. A leading UTF-8 BOM is stripped. Whitespace
/// around values is trimmed.
///
/// Math note: the first `target_col` column (when `Some`) becomes `ys`; the
/// remaining columns become `xs`. With `target_col = None`, all columns go
/// into `xs` and `ys` is empty.
///
/// # Errors
///
/// - [`MlError::CsvEmpty`] when there are no data rows.
/// - [`MlError::CsvParse`] (with the 1-based line number) for a ragged row,
///   a non-numeric field, a `NaN`/`inf` value, or a `"` character.
/// - [`MlError::CsvParse`] when `target_col` is out of range.
///
/// # Examples
///
/// ```
/// use rustml::data::parse_csv;
///
/// let data = parse_csv("a,b\n1.0,2.0\n3.0,4.0", true, Some(1)).unwrap();
/// assert_eq!((data.xs.rows(), data.xs.cols()), (2, 1));
/// assert_eq!(data.ys, vec![2.0, 4.0]);
/// ```
pub fn parse_csv(
    text: &str,
    has_header: bool,
    target_col: Option<usize>,
) -> Result<Dataset, MlError> {
    let text = strip_bom(text);
    let lines = normalize_lines(text);
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut ncols: Option<usize> = None;
    let mut header_seen = false;
    let mut first_data_line: Option<usize> = None;

    for (idx, line) in lines.into_iter().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            // Blank line: skipped for data but still counted in line numbers.
            continue;
        }
        if has_header && !header_seen {
            header_seen = true;
            continue; // Header row is not parsed as data.
        }
        first_data_line.get_or_insert(line_no);
        if line.contains('"') {
            return Err(MlError::CsvParse {
                line: line_no,
                message: "quoted fields are not supported".to_string(),
            });
        }
        let fields: Result<Vec<f64>, MlError> = trimmed
            .split(',')
            .map(|f| parse_field(f, line_no))
            .collect();
        let fields = fields?;
        match ncols {
            None => ncols = Some(fields.len()),
            Some(c) if fields.len() != c => {
                return Err(MlError::CsvParse {
                    line: line_no,
                    message: format!("ragged row: expected {c} fields, got {}", fields.len()),
                });
            }
            Some(_) => {}
        }
        rows.push(fields);
    }

    let Some(ncols) = ncols else {
        return Err(MlError::CsvEmpty);
    };

    if let Some(tc) = target_col {
        if tc >= ncols {
            return Err(MlError::CsvParse {
                line: first_data_line.unwrap_or(1),
                message: format!("target column {tc} out of range for {ncols} columns"),
            });
        }
    }

    let n = rows.len();
    let has_target = target_col.is_some();
    let k = ncols - usize::from(has_target);
    let mut xs_data = Vec::with_capacity(n * k);
    let mut ys_data: Vec<f64> = if has_target {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };

    for fields in rows {
        for (c, &v) in fields.iter().enumerate() {
            match target_col {
                Some(t) if c == t => ys_data.push(v),
                _ => xs_data.push(v),
            }
        }
    }

    // `xs_data` has exactly `n * k` entries by construction, so this succeeds.
    let xs = Matrix::from_vec(n, k, xs_data)?;
    Ok(Dataset { xs, ys: ys_data })
}

/// Load a CSV file from disk into a [`Dataset`].
///
/// See [`parse_csv`] for parsing rules and errors.
///
/// Math note: identical to [`parse_csv`] — the file's bytes become an
/// `n×k` feature matrix plus an optional target vector.
///
/// # Errors
///
/// - [`MlError::CsvIo`] when the file cannot be read.
/// - Errors from [`parse_csv`].
///
/// # Examples
///
/// ```no_run
/// use rustml::data::load_csv;
/// let data = load_csv("datasets/iris.csv", true, Some(4)).unwrap();
/// assert_eq!(data.xs.rows(), 150);
/// assert_eq!(data.ys.len(), 150);
/// ```
pub fn load_csv(
    path: &str,
    has_header: bool,
    target_col: Option<usize>,
) -> Result<Dataset, MlError> {
    let text = fs::read_to_string(path)
        .map_err(|e| MlError::CsvIo(format!("failed to read {path}: {e}")))?;
    parse_csv(&text, has_header, target_col)
}

/// Strip a leading UTF-8 BOM (`U+FEFF`) if present.
fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{FEFF}').unwrap_or(text)
}

/// Normalize line endings (`\r\n`, `\r` → `\n`) and split into lines.
///
/// Line numbers in the result match the original text's 1-based visual lines.
fn normalize_lines(text: &str) -> Vec<String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    normalized.split('\n').map(str::to_string).collect()
}

/// Parse one CSV field into a finite `f64`, reporting the line number on
/// failure.
fn parse_field(field: &str, line: usize) -> Result<f64, MlError> {
    let trimmed = field.trim();
    let v: f64 = trimmed.parse().map_err(|_| MlError::CsvParse {
        line,
        message: format!("non-numeric field: {field:?}"),
    })?;
    if !v.is_finite() {
        return Err(MlError::CsvParse {
            line,
            message: format!("non-finite value: {field:?}"),
        });
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_no_header() {
        let data = parse_csv("1.0,2.0\n3.0,4.0", false, None).unwrap();
        assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
        assert_eq!(data.ys, [] as [f64; 0]);
        assert_eq!(*data.xs.get((0, 0)).unwrap(), 1.0);
        assert_eq!(*data.xs.get((1, 1)).unwrap(), 4.0);
    }

    #[test]
    fn header_and_target() {
        let data = parse_csv("a,b\n1.0,2.0\n3.0,4.0", true, Some(1)).unwrap();
        assert_eq!((data.xs.rows(), data.xs.cols()), (2, 1));
        assert_eq!(data.ys, vec![2.0, 4.0]);
        assert_eq!(*data.xs.get((0, 0)).unwrap(), 1.0);
    }

    #[test]
    fn whitespace_and_crlf() {
        let data = parse_csv(" 1.0 , 2.0 \r\n3.0,4.0\r\n", false, None).unwrap();
        assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
        assert_eq!(*data.xs.get((0, 0)).unwrap(), 1.0);
    }

    #[test]
    fn trailing_newline_and_blank_lines() {
        let data = parse_csv("\n1.0,2.0\n\n3.0,4.0\n", false, None).unwrap();
        assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
    }

    #[test]
    fn bom_stripped() {
        let data = parse_csv("\u{FEFF}1.0,2.0\n3.0,4.0", false, None).unwrap();
        assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
    }

    #[test]
    fn empty_input_err() {
        let err = parse_csv("", false, None).unwrap_err();
        assert!(matches!(err, MlError::CsvEmpty));
    }

    #[test]
    fn ragged_row_err() {
        let err = parse_csv("1.0,2.0\n3.0\n", false, None).unwrap_err();
        match err {
            MlError::CsvParse { line, .. } => assert_eq!(line, 2),
            other => panic!("expected CsvParse, got {other:?}"),
        }
    }

    #[test]
    fn non_numeric_field_err() {
        let err = parse_csv("1.0,abc\n", false, None).unwrap_err();
        match err {
            MlError::CsvParse { line, .. } => assert_eq!(line, 1),
            other => panic!("expected CsvParse, got {other:?}"),
        }
    }

    #[test]
    fn nan_err() {
        let err = parse_csv("1.0,NaN\n", false, None).unwrap_err();
        assert!(matches!(err, MlError::CsvParse { .. }));
    }

    #[test]
    fn inf_err() {
        let err = parse_csv("1.0,inf\n", false, None).unwrap_err();
        assert!(matches!(err, MlError::CsvParse { .. }));
    }

    #[test]
    fn quote_err() {
        let err = parse_csv("1.0,\"2.0\"\n", false, None).unwrap_err();
        match err {
            MlError::CsvParse { line, .. } => assert_eq!(line, 1),
            other => panic!("expected CsvParse, got {other:?}"),
        }
    }

    #[test]
    fn target_out_of_range_err() {
        let err = parse_csv("1.0,2.0\n", false, Some(5)).unwrap_err();
        assert!(matches!(err, MlError::CsvParse { .. }));
    }
}
