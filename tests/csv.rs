use rustml::data::{load_csv, parse_csv};
use rustml::MlError;

macro_rules! assert_relative {
    ($got:expr, $exp:expr) => {
        assert!(
            ($got - $exp).abs() < 1e-9,
            "expected {}, got {}",
            $exp,
            $got
        )
    };
}

#[test]
fn iris_loads_with_header_and_target() {
    let data = load_csv("datasets/iris.csv", true, Some(4)).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (150, 4));
    assert_eq!(data.ys.len(), 150);
    // First row of iris.
    assert_relative!(*data.xs.get((0, 0)).unwrap(), 5.1);
    assert_relative!(*data.xs.get((0, 1)).unwrap(), 3.5);
    assert_relative!(*data.xs.get((0, 2)).unwrap(), 1.4);
    assert_relative!(*data.xs.get((0, 3)).unwrap(), 0.2);
    assert_relative!(data.ys[0], 0.0);
}

#[test]
fn no_header_all_features() {
    let data = parse_csv("1.0,2.0\n3.0,4.0\n", false, None).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
    assert_eq!(data.ys, [] as [f64; 0]);
}

#[test]
fn iris_loads_all_features_with_header_no_target() {
    let data = load_csv("datasets/iris.csv", true, None).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (150, 5));
    assert_eq!(data.ys, [] as [f64; 0]);
}

#[test]
fn iris_header_no_target() {
    let data = load_csv("datasets/iris.csv", true, None).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (150, 5));
    assert_eq!(data.ys, [] as [f64; 0]);
}

#[test]
fn whitespace_around_values() {
    let data = parse_csv(" 1.0 , 2.0 \n3.0 ,4.0\n", false, None).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
    assert_relative!(*data.xs.get((0, 0)).unwrap(), 1.0);
    assert_relative!(*data.xs.get((0, 1)).unwrap(), 2.0);
}

#[test]
fn crlf_line_endings() {
    let data = parse_csv("1.0,2.0\r\n3.0,4.0\r\n", false, None).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
}

#[test]
fn trailing_newline_and_blank_lines() {
    let data = parse_csv("\n1.0,2.0\n\n3.0,4.0\n\n", false, None).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
}

#[test]
fn utf8_bom_stripped() {
    let data = parse_csv("\u{FEFF}1.0,2.0\n3.0,4.0", false, None).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
}

#[test]
fn header_row_skipped() {
    let data = parse_csv("a,b,c\n1.0,2.0,3.0\n4.0,5.0,6.0", true, Some(2)).unwrap();
    assert_eq!((data.xs.rows(), data.xs.cols()), (2, 2));
    assert_eq!(data.ys, vec![3.0, 6.0]);
}

#[test]
fn empty_input_err() {
    let err = parse_csv("", false, None).unwrap_err();
    assert!(matches!(err, MlError::CsvEmpty));
}

#[test]
fn ragged_row_err_reports_line() {
    let err = parse_csv("1.0,2.0\n3.0\n", false, None).unwrap_err();
    match err {
        MlError::CsvParse { line, .. } => assert_eq!(line, 2),
        other => panic!("expected CsvParse, got {other:?}"),
    }
}

#[test]
fn non_numeric_field_err_reports_line() {
    let err = parse_csv("1.0,abc\n4.0,5.0\n", false, None).unwrap_err();
    match err {
        MlError::CsvParse { line, .. } => assert_eq!(line, 1),
        other => panic!("expected CsvParse, got {other:?}"),
    }
}

#[test]
fn nan_err_reports_line() {
    let err = parse_csv("1.0,NaN\n", false, None).unwrap_err();
    match err {
        MlError::CsvParse { line, .. } => assert_eq!(line, 1),
        other => panic!("expected CsvParse, got {other:?}"),
    }
}

#[test]
fn inf_err_reports_line() {
    let err = parse_csv("1.0,inf\n", false, None).unwrap_err();
    match err {
        MlError::CsvParse { line, .. } => assert_eq!(line, 1),
        other => panic!("expected CsvParse, got {other:?}"),
    }
}

#[test]
fn quote_char_err_reports_line() {
    let err = parse_csv("1.0,\"2.0\"\n", false, None).unwrap_err();
    match err {
        MlError::CsvParse { line, .. } => assert_eq!(line, 1),
        other => panic!("expected CsvParse, got {other:?}"),
    }
}

#[test]
fn target_col_out_of_range_err() {
    let err = parse_csv("1.0,2.0\n", false, Some(5)).unwrap_err();
    assert!(matches!(err, MlError::CsvParse { .. }));
}

#[test]
fn load_csv_missing_file_err() {
    let err = load_csv("does_not_exist.csv", false, None).unwrap_err();
    assert!(matches!(err, MlError::CsvIo { .. }));
}

#[test]
fn iris_class_targets() {
    let data = load_csv("datasets/iris.csv", true, Some(4)).unwrap();
    let mut targets: Vec<f64> = data.ys.clone();
    targets.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // Classes are 0, 1, 2 each with 50 samples.
    assert_eq!(targets[0], 0.0);
    assert_eq!(targets[49], 0.0);
    assert_eq!(targets[50], 1.0);
    assert_eq!(targets[99], 1.0);
    assert_eq!(targets[100], 2.0);
    assert_eq!(targets[149], 2.0);
}
