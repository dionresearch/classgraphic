"""Classification metrics computation for classgraphic."""

import json

import numpy as np
from sklearn.metrics import (
    log_loss,
    precision_recall_curve,
    auc as auc_score,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    fbeta_score,
    cohen_kappa_score,
    matthews_corrcoef,
)
from sklearn.preprocessing import LabelBinarizer

from classgraphic.constants import ZERO
from classgraphic.common import resolve


def _accuracy(yt, yp, labels, average):
    """Calculate accuracy score.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Accuracy score as float
    """
    # works for single and multi
    return accuracy_score(yt, yp)


def _bal_acc(yt, yp, labels, average):
    """Calculate balanced accuracy score.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Balanced accuracy score as float
    """
    return balanced_accuracy_score(yt, yp)


def _brier(y_true, y_prob, labels, average):
    """Calculate Brier score.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        labels: List of labels
        average: Averaging method (ignored)

    Returns:
        Brier score as float
    """
    return brier(y_true, y_prob, labels)


def _brier_from_prob(y_true, y_prob, labels, average):
    """Calculate Brier score from probabilities.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        labels: List of labels
        average: Averaging method

    Returns:
        Brier score as float
    """
    return brier(y_true, y_prob, labels)


def _confusion(y_true, y_pred, labels, average):
    """Return confusion matrix values (tn, fp, fn, tp) for positive class.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Tuple of (tn, fp, fn, tp)
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tp = cm[-1, -1]
    fn = cm[-1, :-1].sum()
    fp = cm[:-1, -1].sum()
    tn = cm[:-1, :-1].sum()
    return tn, fp, fn, tp


def _f1(yt, yp, labels, average):
    """Calculate F1 score.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        F1 score as float
    """
    return fbeta_score(
        yt, yp, beta=1, average=average, labels=[labels[-1]], zero_division=ZERO
    )


def _f_beta(yt, yp, labels, average):
    """Calculate F-beta score.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        F-beta score as float
    """
    return fbeta_score(
        yt, yp, beta=2, average=average, labels=[labels[-1]], zero_division=ZERO
    )


def _fpr(yt, yp, labels, average):
    """Calculate false positive rate.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        False positive rate as float
    """
    _, fp, _, _ = _confusion(yt, yp, labels, average)
    tn, fp, _, _ = _confusion(yt, yp, labels, average)
    return fp / (fp + tn) if (fp + tn) else 0.0


def _kappa(yt, yp, labels, average):
    """Calculate Cohen's Kappa.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Cohen's Kappa score as float

    Raises:
        NotImplementedError: If not binary problem
    """
    if len(labels) != 2:
        raise NotImplementedError("Cohen's Kappa requires a binary problem")
    return cohen_kappa_score(yt, yp, labels=labels)


def _log_loss(y_true, y_prob, labels, average):
    """Calculate log loss.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        labels: List of labels
        average: Averaging method

    Returns:
        Log loss as float
    """
    return log_loss(y_true, y_prob, labels=labels)


def _mcc(yt, yp, labels, average):
    """Calculate Matthews correlation coefficient.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Matthews correlation coefficient as float
    """
    return matthews_corrcoef(yt, yp)


def _pr_auc(y_true, y_scores, labels, average):
    """Calculate precision-recall AUC.

    Args:
        y_true: True labels
        y_scores: Prediction scores
        labels: List of labels
        average: Averaging method

    Returns:
        Precision-recall AUC as float
    """
    return pr_auc(y_true, y_scores, labels)


def _pr_auc_from_pred(y_true, y_pred, labels, average):
    """Calculate precision-recall AUC from predictions.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Precision-recall AUC as float

    Raises:
        NotImplementedError: Not computable from predictions alone
    """
    # Not computable from predictions alone; signal via exception in caller.
    raise NotImplementedError


def _pr_auc_from_prob(y_true, y_prob, labels, average):
    """Calculate precision-recall AUC from probabilities.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        labels: List of labels
        average: Averaging method

    Returns:
        Precision-recall AUC as float
    """
    # Handle case where y_prob is 2D (probabilities for each class)
    if y_prob.ndim == 2:
        # For binary classification with 2D probabilities, use last column as positive class
        return _pr_auc(y_true, y_prob, None, None)
    else:
        # For 1D case (already probabilities), pass directly to _pr_auc
        return _pr_auc(y_true, y_prob, None, None)


def _precision(yt, yp, labels, average):
    """Calculate precision score.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Precision score as float
    """
    return precision_score(
        yt, yp, average=average, labels=[labels[-1]], zero_division=ZERO
    )


def _recall(yt, yp, labels, average):
    """Calculate recall score.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Recall score as float
    """
    return recall_score(
        yt, yp, average=average, labels=[labels[-1]], zero_division=ZERO
    )


def _roc_auc(y_true, y_scores, labels, average):
    """Calculate ROC AUC.

    Args:
        y_true: True labels
        y_scores: Prediction scores
        labels: List of labels
        average: Averaging method

    Returns:
        ROC AUC as float
    """
    return roc_auc(y_true, y_scores, labels)


def _specificity(yt, yp, labels, average):
    """Calculate specificity.

    Args:
        yt: True labels
        yp: Predicted labels
        labels: List of labels
        average: Averaging method

    Returns:
        Specificity as float
    """
    tn, fp, _, _ = _confusion(yt, yp, labels, average)
    return tn / (tn + fp) if (tn + fp) else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def brier(y_true, y_prob, labels):
    """Brier score for positive-class probabilities or a probability matrix.

    For a probability matrix the positive class is taken as the last column, and
    the binary targets are the indicator for that class.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        labels: List of labels

    Returns:
        Brier score as float
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_prob.ndim == 1:
        y = y_true.astype(int)
        p = y_prob
    else:
        y = (y_true == labels[-1]).astype(int)
        p = y_prob[:, -1]
    return float(np.mean((y - p) ** 2))


def pr_auc(y_true, y_scores, labels):
    """Precision-Recall AUC via trapezoid over the precision/recall curve.

    Binary problem only; scores are the positive-class probabilities.

    Args:
        y_true: True labels
        y_scores: Prediction scores
        labels: List of labels

    Returns:
        Precision-Recall AUC as float
    """
    y_true = np.asarray(y_true)
    if labels is None:
        # When labels not provided, assume binary classification with classes 0 and 1
        y = (y_true == 1).astype(int)
        if y_scores.ndim == 2:
            y_scores = y_scores[:, -1]
    else:
        y = (y_true == labels[-1]).astype(int)
    if y_scores.ndim == 2:
        y_scores = y_scores[:, -1]
    precision, recall, _ = precision_recall_curve(y, y_scores)
    # auc needs an increasing x axis; sort by recall ascending
    order = np.argsort(recall)
    return float(auc_score(recall[order], precision[order]))


def roc_auc(y_true, y_scores, labels):
    """ROC AUC.

    A single probability array is treated as binary. A probability matrix uses
    one-vs-rest averaging across classes.

    Args:
        y_true: True labels
        y_scores: Prediction scores
        labels: List of labels

    Returns:
        ROC AUC as float
    """
    y_true = np.asarray(y_true)
    if y_scores.ndim == 1:
        y = (y_true == labels[1]).astype(int)
        return float(roc_auc_score(y, y_scores))
    lb = LabelBinarizer().fit(np.unique(y_true))
    oh = lb.transform(y_true)
    if oh.shape[1] == 1:
        y = (y_true == labels[0]).astype(int)
        return float(roc_auc_score(y, y_scores[:, -1]))
    aucs = []
    for j in range(oh.shape[1]):
        cls = oh[:, j].astype(int)
        if cls.sum() == 0 or cls.sum() == len(cls):
            continue
        aucs.append(roc_auc_score(cls, y_scores[:, j]))
    return float(np.mean(aucs))


# key: metric reference
# value: (display name, callable(y_true, y_pred_or_prob) -> float, hint, min, max,
#         impact binary, impact multiclass, % cautious, % unusable)
PROB_METRICS = {
    "roc_auc": ("ROC AUC", _roc_auc, "higher is better", 0.0, 1.0, False, True, 15, 2),
    "pr_auc": ("PR AUC", _pr_auc, "higher is better", 0.0, 1.0, True, True, 10, 2),
    "brier": ("Brier score", _brier, "lower is better", 0.0, 1.0, True, True, 5, 2),
    "logloss": ("Log loss", _log_loss, "lower is better", 0.0, 1.0, True, True, 5, 2),
}
SCALE_1P_METRICS = {
    "accuracy": (
        "accuracy",
        _accuracy,
        "higher is better",
        0.0,
        1.0,
        True,
        True,
        10,
        5,
    ),
    "precision": (
        "precision",
        _precision,
        "higher is better",
        0.0,
        1.0,
        True,
        True,
        10,
        5,
    ),
    "recall": ("recall", _recall, "higher is better", 0.0, 1.0, False, False, 0, 0),
    "f1": ("f1", _f1, "higher is better", 0.0, 1.0, True, True, 10, 5),
    "f_beta": (
        "f-beta",
        _f_beta,
        "higher is better",
        0.0,
        1.0,
        True,
        True,
        10,
        5,
    ),
    "specificity": (
        "specificity",
        _specificity,
        "higher is better",
        0.0,
        1.0,
        False,
        False,
        0,
        0,
    ),
    "fpr": (
        "false positive rate",
        _fpr,
        "lower is better",
        0.0,
        1.0,
        False,
        False,
        0,
        0,
    ),
    "bal_acc": (
        "balanced accuracy",
        _bal_acc,
        "higher is better",
        0.0,
        1.0,
        False,
        False,
        0,
        0,
    ),
    "kappa": (
        "Cohen's kappa",
        _kappa,
        "higher is better",
        -1.0,
        1.0,
        True,
        True,
        15,
        2,
    ),
    "mcc": ("Matthews coeff.", _mcc, "higher is better", -1.0, 1.0, False, False, 0, 0),
}


METRIC_EXPLANATIONS = {
    # --- PROB_METRICS (probability/metric outputs) ---
    "roc_auc": (
        "ROC AUC — Area under the Receiver Operating Characteristic curve.<br>"
        "Measures how well a model ranks/ separates the positive class from the negative class<br>"
        "across every possible threshold. Equals the probability that a random positive example<br>"
        "scores higher than a random negative one. 0.5 = random, 1.0 = perfect.<br>"
        "Higher is better."
    ),
    "pr_auc": (
        "PR AUC — Area under the Precision-Recall curve.<br>"
        "Summarizes the tradeoff between precision and recall across thresholds.<br>"
        "Especially informative for imbalanced datasets (unlike ROC AUC).<br>"
        "1.0 = perfect, lower = worse. Higher is better."
    ),
    "brier": (
        "Brier score — Mean squared error between predicted probabilities and the actual<br>"
        "0/1 outcome: mean((predicted - observed)^2).<br>"
        "A proper scoring rule for probabilistic predictions.<br>"
        "0.0 = perfect, 1.0 = worst. Lower is better."
    ),
    "logloss": (
        "Log loss (logarithmic loss) — Negative log-likelihood of the predicted probabilities<br>"
        "relative to the true labels: -mean(y*log(p) + (1-y)*log(1-p)).<br>"
        "Heavily penalizes confident wrong predictions.<br>"
        "0.0 = perfect (lower bound), higher = worse. Lower is better."
    ),
    # --- SCALE_1P_METRICS (0..1 / score-based metrics) ---
    "accuracy": (
        "Accuracy — Fraction of all predictions that were correct:<br>"
        "(TP + TN) / (TP + TN + FP + FN).<br>"
        "Simple overall correctness, but misleading on imbalanced data.<br>"
        "Higher is better."
    ),
    "precision": (
        "Precision — Of the examples the model flagged positive, how many truly were:<br>"
        "TP / (TP + FP). Measures how many positive predictions are correct.<br>"
        "Higher is better."
    ),
    "recall": (
        "Recall (Sensitivity / True Positive Rate) — Of the actual positives, how many were<br>"
        "caught: TP / (TP + FN). Measures completeness of positive detection.<br>"
        "Higher is better."
    ),
    "f1": (
        "F1 score — Harmonic mean of precision and recall:<br>"
        "2 * (precision * recall) / (precision + recall).<br>"
        "Balances the two into a single number, sensitive to both false positives and false negatives.<br>"
        "Higher is better."
    ),
    "f_beta": (
        "F-beta score — Generalization of F1 that lets you weight recall vs. precision via beta.<br>"
        "Beta > 1 favors recall; beta < 1 favors precision; beta = 1 is F1.<br>"
        "Higher is better."
    ),
    "specificity": (
        "Specificity (True Negative Rate) — Of the actual negatives, how many were correctly<br>"
        "identified: TN / (TN + FP). Complement of FPR (specificity = 1 - fpr).<br>"
        "Higher is better."
    ),
    "fpr": (
        "False Positive Rate (Fall-out) — Of the actual negatives, the fraction incorrectly<br>"
        "flagged as positive: FP / (FP + TN). Equals 1 - specificity.<br>"
        "Lower is better."
    ),
    "bal_acc": (
        "Balanced Accuracy — Average of recall and specificity:<br>"
        "(recall + specificity) / 2.<br>"
        "Compensates for class imbalance by treating both classes equally.<br>"
        "Higher is better."
    ),
    "kappa": (
        "Cohen's Kappa — Agreement between predictions and ground truth corrected for the<br>"
        "agreement expected by chance: (p_o - p_e) / (1 - p_e).<br>"
        "Accounts for random luck in matching.<br>"
        "Higher is better."
    ),
    "mcc": (
        "Matthews Correlation Coefficient (MCC) — Correlation between predicted and actual<br>"
        "binary labels, returning a value between -1 and +1:<br>"
        "+1 perfect prediction, 0 random, -1 total disagreement.<br>"
        "Well-balanced even with very unequal class sizes.<br>"
        "Higher is better."
    ),
}


def compute_metrics(
    model_a, model_b, X, y, y_pred_a, y_pred_b, y_prob_a, y_prob_b, labels, average
):
    """Compute every metric, skipping those that raise."""
    from classgraphic.assess import assess_metric

    # list of dicts: key, label, value_a, value_b, min, max, direction, assessment
    metrics = []

    def _add(key, label, va, vb, vmin, vmax, direction, res):
        metrics.append(
            {
                "key": key,
                "label": label,
                "value_a": float(va),
                "value_b": float(vb),
                "min": vmin,
                "max": vmax,
                "direction": direction,
                "res": res,
            }
        )

    if y_pred_a is not None and y_pred_b is not None:
        # Prediction based metrics
        for key, (
            label,
            func,
            direction,
            vmin,
            vmax,
            imp_bc,
            imp_m,
            pct_c,
            pct_u,
        ) in SCALE_1P_METRICS.items():
            try:
                va = func(y, y_pred_a, labels, average)
                vb = func(y, y_pred_b, labels, average)
                res = assess_metric(
                    key,
                    y,
                    y_pred_a,
                    average=average,
                    collections=SCALE_1P_METRICS,
                    return_score=False,
                )
                _add(key, label, va, vb, vmin, vmax, direction, res)
            except Exception:
                continue

    if y_prob_a is not None and y_prob_b is not None:
        # Probability-based metrics
        if y_prob_a is not None or y_prob_b is not None:
            y_prob_a = resolve(X, model_a, y_prob_a, is_pred=False)
            y_prob_b = resolve(X, model_b, y_prob_b, is_pred=False)
            for key, (
                label,
                func,
                direction,
                vmin,
                vmax,
                imp_bc,
                imp_m,
                pct_c,
                pct_u,
            ) in PROB_METRICS.items():
                try:
                    va = func(y, y_prob_a, labels, average)
                    vb = func(y, y_prob_b, labels, average)
                    res = assess_metric(
                        key,
                        y,
                        y_prob_a,
                        average=average,
                        collections=PROB_METRICS,
                        return_score=False,
                    )
                    _add(key, label, va, vb, vmin, vmax, direction, res)
                except Exception:
                    continue
    return metrics


explanations = {k: v.replace("<br>", "") for k, v in METRIC_EXPLANATIONS.items()}

hover = f"""
(function() {{
    const definitions = {json.dumps(explanations)};
    const gd = document.getElementById('{{plot_id}}');
    if (!gd) return;

    // Create floating tooltip
    let tooltip = document.getElementById('plotly-table-tooltip');
    if (!tooltip) {{
        tooltip = document.createElement('div');
        tooltip.id = 'plotly-table-tooltip';
        Object.assign(tooltip.style, {{
            position: 'fixed',
            display: 'none',
            backgroundColor: '#222',
            color: '#fff',
            padding: '8px 12px',
            borderRadius: '4px',
            fontSize: '13px',
            fontFamily: 'sans-serif',
            maxWidth: '300px',
            zIndex: '99999',
            pointerEvents: 'none',
            boxShadow: '0 2px 8px rgba(0,0,0,0.3)'
        }});
        document.body.appendChild(tooltip);
    }}

    // Helper: Finds the metric text for whichever cell/text element is hovered
    function getHoveredDefinition(target) {{
        // Walk up to the cell container (<g class="column-cell">)
        const cellGroup = target.closest('.column-cell');
        if (!cellGroup) return null;

        // Check direct text inside this cell
        const text = cellGroup.textContent.trim();
        if (definitions[text]) return definitions[text];

        // OPTIONAL: Trigger on the ENTIRE ROW by finding the row index
        const colBlock = cellGroup.closest('.column-block');
        if (colBlock) {{
            const cellsInCol = Array.from(colBlock.querySelectorAll('.column-cell'));
            const rowIndex = cellsInCol.indexOf(cellGroup);
            const firstCol = gd.querySelector('.table .cells .column-block');
            if (firstCol && rowIndex > -1) {{
                const metricCell = firstCol.querySelectorAll('.column-cell')[rowIndex];
                const metricName = metricCell ? metricCell.textContent.trim() : '';
                if (definitions[metricName]) return definitions[metricName];
            }}
        }}
        return null;
    }}

    gd.addEventListener('mouseover', (e) => {{
        const def = getHoveredDefinition(e.target);
        if (def) {{
            tooltip.textContent = def;
            tooltip.style.display = 'block';
            e.target.style.cursor = 'help';
        }}
    }});

    gd.addEventListener('mousemove', (e) => {{
        if (tooltip.style.display === 'block') {{
            tooltip.style.left = (e.clientX + 14) + 'px';
            tooltip.style.top = (e.clientY + 14) + 'px';
        }}
    }});

    gd.addEventListener('mouseout', (e) => {{
        if (!e.relatedTarget || !e.relatedTarget.closest('.column-cell')) {{
            tooltip.style.display = 'none';
        }}
    }});
}})();
"""
