// examples/metrics_check.rs
// Prints metric values at full precision to compare with scripts/reference_metrics.py.
use rustml::metrics::{
    accuracy, f1, f1_macro, mean_squared_error, precision, precision_macro, r2_score, recall,
    recall_macro, ConfusionMatrix,
};

fn main() {
    let yt = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0];
    let yp = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    println!(
        "binary: {:?} {:?} {:?} {:?}",
        accuracy(&yt, &yp).unwrap(),
        precision(&yt, &yp, 1.0).unwrap(),
        recall(&yt, &yp, 1.0).unwrap(),
        f1(&yt, &yp, 1.0).unwrap()
    );
    println!("{:?}", ConfusionMatrix::new(&yt, &yp).unwrap().counts);

    let mt = [0.0, 1.0, 2.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0];
    let mp = [0.0, 2.0, 2.0, 2.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    println!(
        "multi : {:?} {:?} {:?} {:?}",
        accuracy(&mt, &mp).unwrap(),
        precision_macro(&mt, &mp).unwrap(),
        recall_macro(&mt, &mp).unwrap(),
        f1_macro(&mt, &mp).unwrap()
    );
    println!("{:?}", ConfusionMatrix::new(&mt, &mp).unwrap().counts);

    let rt = [3.0, -0.5, 2.0, 7.0];
    let rp = [2.5, 0.0, 2.0, 8.0];
    println!(
        "mse/r2: {:?} {:?}",
        mean_squared_error(&rt, &rp).unwrap(),
        r2_score(&rt, &rp).unwrap()
    );
}
