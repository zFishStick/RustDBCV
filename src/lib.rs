use std::collections::HashMap;

use ndarray::{Array2, ArrayView1, ArrayView2};
use kdtree::distance::squared_euclidean;

pub struct DbcvCalculator<'a> {
    x: ArrayView2<'a, f64>,
    y: ArrayView1<'a, i32>,
    metric: String,
    noise_id: i32,
    check_duplicates: bool,
    n_processes: (String, usize),
    enable_dynamic_precision: bool,
    bits_of_precision: usize,
    use_original_mst_implementation: bool,
}

impl<'a> DbcvCalculator<'a> {
    /// Parameters:
    /// - `x`: 2D array of shape (n_samples, n_features)
    /// - `y`: 1D array of shape (n_samples,) containing cluster labels
    /// - `metric`: Distance metric to use (default: "euclidean")
    /// - `noise_id`: Label for noise points (default: -1)
    /// - `check_duplicates`: Whether to check for duplicate points (default: true)
    /// - `enable_dynamic_precision`: Whether to enable dynamic precision (default: false)
    /// - `bits_of_precision`: Number of bits of precision to use (default: 512)
    /// - `use_original_mst_implementation`: Whether to use the original MST implementation (default: false)
    pub fn new(x: ArrayView2<'a, f64>, y: ArrayView1<'a, i32>) -> Self {
        Self {
            x,
            y,
            metric: String::from("sqeuclidean"), // Default metric
            noise_id: -1,
            check_duplicates: true,
            n_processes: (String::from("auto"), 1),
            enable_dynamic_precision: false,
            bits_of_precision: 512,
            use_original_mst_implementation: false,
        }
    }

    pub fn with_noise_id(mut self, noise_id: i32) -> Self {
        self.noise_id = noise_id;
        self
    }

    pub fn with_metric(mut self, metric: &str) -> Self {
        self.metric = metric.to_string();
        self
    }

    // _convert_singleton_clusters_to_noise: cast clusters containing a single instance as noise.
    pub fn _convert_singleton_clusters_to_noise(
        y: ArrayView1<'a, i32>,
        noise_id: i32,
    ) -> Vec<i32> {
        let mut cluster_sizes = HashMap::new();
        for &label in y.iter() {
            *cluster_sizes.entry(label).or_insert(0) += 1;
        }

        y.iter()
            .map(|&label| {
                if cluster_sizes[&label] == 1 {
                    noise_id
                } else {
                    label
                }
            })
            .collect()
    }

    // rank_data: ranks the cluster labels in y, returning a vector of unique labels.
    pub fn rank_data(y: ArrayView1<'_, i32>) -> Vec<i32> {
        let mut unique_labels: Vec<i32> = y.iter().cloned().collect();
        unique_labels.sort_unstable();
        unique_labels.dedup();

        let mut label_to_rank = HashMap::new();
        for (rank, &label) in unique_labels.iter().enumerate() {
            label_to_rank.insert(label, rank as i32);
        }

        y.iter()
            .map(|&label| *label_to_rank.get(&label).unwrap())
            .collect()
    }

    // check_duplicated_samples: checks for duplicated samples in x based on a distance threshold.
    pub fn check_duplicated_samples(x: ArrayView2<f64>, threshold: f64) -> Result<(), String> {
        let n = x.nrows();
        if n <= 1 {
            return Ok(());
        }

        for i in 0..n {
            for j in (i + 1)..n {
                let d2: f64 = x
                    .row(i)
                    .iter()
                    .zip(x.row(j).iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum();
                if d2.sqrt() < threshold {
                    return Err("Duplicated samples have been found in X.".to_string());
                }
            }
        }
        Ok(())
    }

    pub fn calculate(&mut self) -> f64 {
        let mut x = self.x;

        if x.dim().1 != 2 {
            x = x.into_shape_with_order((x.len(), 1)).unwrap();
        }

        let (n, d) = x.dim();

        if n != self.y.len() {
            panic!(
                "Mismatch in X dimensions (n={}) and y dimensions (size={})",
                n,
                self.y.len()
            );
        }

        let y = Self::_convert_singleton_clusters_to_noise(self.y, self.noise_id);

        let non_noise_inds: Vec<bool> = y
            .iter()
            .enumerate()
            .filter_map(|(i, &label)| if label != self.noise_id { Some(true) } else { Some(false) })
            .collect();

        // Filter out noise points from x and y
        let x_filtered: Vec<f64> = self
            .x
            .outer_iter()
            .enumerate()
            .filter_map(|(i, row)| {
                if non_noise_inds[i] {
                    Some(row.to_vec())
                } else {
                    None
                }
            })
            .flatten()
            .collect();

        let y_filtered: Vec<i32> = y
            .iter()
            .enumerate()
            .filter_map(|(i, &label)| {
                if non_noise_inds[i] {
                    Some(label)
                } else {
                    None
                }
            })
            .collect();

        if y_filtered.is_empty() {
            return 0.0;
        }

        let ranked_y = Self::rank_data(ArrayView1::from(&y_filtered));

        let cluster_sizes: HashMap<i32, usize> = ranked_y
            .iter()
            .fold(HashMap::new(), |mut acc, &label| {
                *acc.entry(label).or_insert(0) += 1;
                acc
            });

        let mut cluster_ids = cluster_sizes.keys().cloned().collect::<Vec<i32>>();
        cluster_ids.sort_unstable();

        if self.check_duplicates {
            Self::check_duplicated_samples(self.x.view(), 1e-9).unwrap();
        }

        let ncols = self.x.ncols();
        let dists = Self::compute_pair_to_pair_dists(x_filtered.clone(), ncols, &self.metric);
        
        // print the first 10 distances for debugging
        match dists {
            Ok(dists) => {
                for i in 0..10.min(dists.len()) {
                    println!("Distance[{}]: {}", i, dists[i]);
                }
            }
            Err(e) => {
                println!("Error computing distances: {}", e);
            }
        }

        // DSC: 'Density Sparseness of a Cluster'
        let mut dscs = vec![0.0_f64; cluster_ids.len()];

        // DSPC: 'Density Separation of a Pair of Clusters'
        let mut min_dspcs = vec![f64::INFINITY; cluster_ids.len()];

        // Internal objects = Internal nodes = nodes such that degree(node) > 1 in MST.
        let mut internal_objects_per_cls: HashMap<i32, Vec<usize>> = HashMap::new();

        // Internal core distances = core distances of internal nodes
        let mut internal_core_dists_per_cls: HashMap<i32, Vec<f64>> = HashMap::new();

        // cls_inds[k] = indici dei punti del cluster cluster_ids[k]
        let mut cls_inds: Vec<Vec<usize>> = vec![Vec::new(); cluster_ids.len()];
        for (i, &label) in ranked_y.iter().enumerate() {
            cls_inds[label as usize].push(i);
        }

            // if n_processes == "auto":
            //     n_processes = 4 if y.size > 500 else 1

        if self.n_processes.0 == "auto" {
            if n > 500 {
                self.n_processes.1 = 4;
            } else {
                self.n_processes.1 = 1;
            }
        }
        
        

        0.0
    }

    fn compute_pair_to_pair_dists(
        x: Vec<f64>,
        ncols: usize,
        metric: &str,
    ) -> Result<Vec<f64>, String> {
        let n = x.len() / ncols;
        let mut dists = vec![0.0; n * n];

        for i in 0..n {
            let row_i = &x[i * ncols..(i + 1) * ncols];

            for j in 0..n {
                let idx = i * n + j;
                if i == j {
                    dists[idx] = f64::INFINITY;
                } else {
                    let row_j = &x[j * ncols..(j + 1) * ncols];
                    let dist = match metric {
                        "sqeuclidean" => squared_euclidean(row_i, row_j),
                        _ => return Err(format!("Unsupported metric: {}", metric)),
                    };
                    dists[idx] = dist.max(1e-12);
                }
            }
        }

        Ok(dists)

    // np.maximum(dists, 1e-12, out=dists)
    // # NOTE: set self-distance to +inf to prevent points being self-neighbors.
    // np.fill_diagonal(dists, val=np.inf)
    // return dists

    }

}