use std::path::Path;
use ndarray::{Array1, Array2};

use rust_dbcv;

fn main() {
    let csv_path = Path::new("../CSV_test/noisy_moons.csv");

    if !csv_path.exists() {
        panic!("File not found: {}", csv_path.display());
    }

    let mut x_data: Vec<f64> = Vec::new();
    let mut y_data: Vec<i32> = Vec::new();
    let mut num_rows = 0;

    let content = std::fs::read_to_string(csv_path).unwrap();

    let mut lines = content.lines();
    lines.next();

    for line in lines {
        let mut iter = line.split(',');

        let x1 = iter.next().unwrap().parse::<f64>().unwrap();
        let x2 = iter.next().unwrap().parse::<f64>().unwrap();
        let label = iter.next().unwrap().parse::<i32>().unwrap();

        x_data.push(x1);
        x_data.push(x2);
        y_data.push(label);
        
        num_rows += 1;
    }

    let x_matrix = Array2::from_shape_vec((num_rows, 2), x_data).unwrap();
    let y_vector = Array1::from_vec(y_data);

    print!("X Matrix:\n{:?}\n", x_matrix.row(0));
    print!("Y Vector:\n{:?}\n", y_vector[0]);

    print!("X size: {:?}\n", x_matrix.dim());
    print!("Y size: {:?}\n", y_vector.dim());
}