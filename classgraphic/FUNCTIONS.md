# Functions reference

Complete table of every public function in the `classgraphic` package.

## Tables (`table.py`)

| Function                 | Location   | What it does                                                                                             |
|--------------------------|------------|----------------------------------------------------------------------------------------------------------|
| `class_imbalance_table`  | `table.py` | Bar/table breakdown of class counts for one set (or two, for comparison).                                |
| `classification_table`   | `table.py` | scikit-learn classification report (precision, recall, F1, support) plus accuracy and balanced accuracy. |
| `comparison_table`       | `table.py` | Compare metrics for two models or one model and a dummy model                                            |
| `confusion_matrix_table` | `table.py` | Confusion matrix as a table, optionally normalized, with MCC.                                            |
| `describe`               | `table.py` | `df.describe()` style stats table with extra quantiles and non-numerical feature stats.                  |
| `prediction_table`       | `table.py` | Real vs predicted labels side by side with a match/mismatch marker.                                      |
| `table`                  | `table.py` | Generic plotly table builder used by the functions above.                                                |

## Charts / visualizations (`viz/`)

| Function               | Location              | What it does                                                                   |
|------------------------|-----------------------|--------------------------------------------------------------------------------|
| `compare`              | `viz/compare.py`      | Bar charts faceting all metrics, comparing two models.                         |
| `class_imbalance`      | `viz/distribution.py` | Pie chart for binary, bar chart for multiclass class counts.                   |
| `prediction_histogram` | `viz/distribution.py` | Histogram of predicted probabilities per class.                                |
| `score_distribution`   | `viz/distribution.py` | Histogram of predicted scores split by the true class.                         |
| `class_error`          | `viz/diagnostic.py`   | Prediction-error breakdown for each real class, optionally normalized.         |
| `compare`              | `viz/compare.py`      | Compare metrics for two models or one model and a dummy model                  |
| `det`                  | `viz/diagnostic.py`   | Detection error tradeoff (DET) curve (probit of FNR vs. FPR).                  |
| `feature_importance`   | `viz/diagnostic.py`   | Feature importances or coefficients from a model.                              |
| `precision_recall`     | `viz/diagnostic.py`   | Precision/recall curve with PR AUC and average precision.                      |
| `threshold`            | `viz/diagnostic.py`   | True positive rate vs. false positive rate across all thresholds.              |
| `roc`                  | `viz/performance.py`  | Receiver Operating Characteristic curve with AUC.                              |
| `cumulative_gains`     | `viz/performance.py`  | Gains chart: % of positives captured vs. % of population sampled.              |
| `lift`                 | `viz/performance.py`  | Lift chart: model gains vs. a random model.                                    |
| `calibration`          | `viz/performance.py`  | Calibration / reliability diagram comparing confidence to observed frequency.  |
| `missing`              | `viz/monitoring.py`   | Heatmap of missing (NaN/None) values across features.                          |
| `view`                 | `viz/monitoring.py`   | Scatter view of features for real and predicted values.                        |
| `model_monitor`        | `viz/monitoring.py`   | Performance metric over rolling time windows — monitors a model in production. |
| `training_curve`       | `viz/monitoring.py`   | Training/validation loss (or metric) curves per epoch.                         |
| `voronoi_diagram`      | `viz/cluster.py`      | Voronoi tessellation / Delauney triangulation of cluster centers.              |

## Metrics (`metrics.py`)

| Function                       | Location     | What it does                                                          |
|--------------------------------|--------------|-----------------------------------------------------------------------|
| `brier`                        | `metrics.py` | Brier score for positive-class probabilities or a probability matrix. |
| `pr_auc`                       | `metrics.py` | Precision-recall AUC via the trapezoid over the PR curve.             |
| `roc_auc`                      | `metrics.py` | ROC AUC (binary, or one-vs-rest for a probability matrix).            |
| `_accuracy` ... `_specificity` | `metrics.py` | Internal per-metric score wrappers used by the metric dictionaries.   |

## Assessment (`assess.py`)

| Function            | Location    | What it does                                                                    |
|---------------------|-------------|---------------------------------------------------------------------------------|
| `assess_metric`     | `assess.py` | Assess a metric in the presence of class imbalance, returning a health verdict. |
| `_load_metric`      | `assess.py` | Look up and validate metric metadata from the metric dictionaries.              |
| `_accepts_callable` | `assess.py` | Check whether a metric callable accepts an `average` argument.                  |
| `_apply_metric`     | `assess.py` | Apply a metric function using its declared signature.                           |
| `_is_balanced`      | `assess.py` | Determine whether all classes are within a margin of an even split.             |
| `_build_comment`    | `assess.py` | Build the human-readable imbalance assessment comment.                          |

## Utilities (`common.py`)

| Function                  | Location    | What it does                                                         |
|---------------------------|-------------|----------------------------------------------------------------------|
| `complementary_hex_color` | `common.py` | Return the complementary hex color of a hex or `rgb(...)` string.    |
| `get_labels`              | `common.py` | Derive class labels (string list or one-hot dataframe) from a model. |
| `heatmap_colorscale`      | `common.py` | Resolve a colorscale from an explicit value or a template.           |
| `light_theme`             | `common.py` | Detect whether a colorscale goes from dark to light.                 |
| `missing_matrix`          | `common.py` | Boolean mask of missing (NaN/None) values.                           |
| `table_template`          | `common.py` | Resolve the template name used for tables.                           |
| `value_count`             | `common.py` | Count class occurrences, returning a `{class: [count]}` mapping.     |

## Templates (`template.py`)

| Function               | Location      | What it does                            |
|------------------------|---------------|-----------------------------------------|
| `set_default_template` | `template.py` | Set the global default Plotly template. |

## Constants (`constants.py`)

| Name                                                                        | Location       | What it is                                        |
|-----------------------------------------------------------------------------|----------------|---------------------------------------------------|
| `WARNING` / `CAUTION` / `INVALID` / `FAIL` / `PASS` / `EQUAL` / `IMBALANCE` | `constants.py` | Emoji status markers used in compare icons.       |
| `ZERO`                                                                      | `constants.py` | Zero-division fallback for empty classes.         |
| `VALID_AVERAGES`                                                            | `constants.py` | Acceptable averaging schemes for metrics.         |
