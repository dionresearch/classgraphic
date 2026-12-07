"""assess_metric — imbalance-aware assessment for classification metrics.

Wraps a metric callable (like your PROB_METRICS / SCALE_1P_METRICS entries) and
returns, alongside the score, a severity verdict about how badly the input is
class-imbalanced and whether that imbalance should make you distrust the score.

Verdict levels (from healthiest to most severe):
    balanced      -> classes are within `balanced_margin` of an even split
    imbalanced    -> not balanced, but the rarest class is still
                     >= the metric's %cautious threshold  (within codified bounds)
    cautious      -> below %cautious but >= %unusable
    unusable      -> below %unusable
"""

from __future__ import annotations

import inspect
from collections import Counter
from typing import Callable, Mapping, Optional, Sequence, Any

import numpy as np
from sklearn.utils.multiclass import unique_labels

from classgraphic.constants import VALID_AVERAGES
from classgraphic.metrics import PROB_METRICS, SCALE_1P_METRICS


# --------------------------------------------------------------------------- #
# Metric lookup / application (deals with 7-tuple impact-only metrics like MCC #
# and 9-tuple metrics that carry %cautious/%unusable)                          #
# --------------------------------------------------------------------------- #
def _load_metric(metric_key: str, collections: Mapping[str, dict]) -> dict:
    """Look up metric metadata by key from one or more metric collections.

    Validates that the matched tuple has 7 or 9 elements and returns a
    normalized metadata dict describing the metric.

    Args:
        metric_key: Reference key of the metric (e.g. ``"mcc"``) within
            ``collections``.
        collections: Mapping of named collections to iterate (e.g.
            ``{"PROB_METRICS": ..., "SCALE_1P_METRICS": ...}``).

    Returns:
        dict: Metadata with keys ``display``, ``fn``, ``hint``, ``min``,
        ``max``, ``impact_binary``, ``impact_multiclass``, ``cautious``,
        and ``unusable``.

    Raises:
        ValueError: If ``collections`` is None, the tuple is malformed, or a
            9-element tuple has missing threshold values.
        KeyError: If ``metric_key`` is not found in any collection.
    """
    if collections is None:
        raise ValueError(
            "Provide `collections` (e.g. PROB_METRICS + SCALE_1P_METRICS)."
        )
    for coll in collections.items():
        if metric_key not in coll:
            continue
        tup = coll[1]
        if len(tup) not in (7, 9):
            raise ValueError(
                f"Metric '{metric_key}' tuple must have 7 or 9 elements, "
                f"got {len(tup)}."
            )
        display, fn, hint, lo, hi, ib, im = tup[:7]
        cautious = tup[7] if len(tup) == 9 else None
        unusable = tup[8] if len(tup) == 9 else None
        if len(tup) == 9 and (cautious is None or unusable is None):
            raise ValueError(f"Metric '{metric_key}' has partial threshold tuple.")
        return {
            "display": display,
            "fn": fn,
            "hint": hint,
            "min": lo,
            "max": hi,
            "impact_binary": ib,
            "impact_multiclass": im,
            "cautious": cautious,
            "unusable": unusable,
        }
    raise KeyError(
        f"'{metric_key}' not found in collections {list(collections)}. "
        f"Known keys: {sorted(k for c in collections.values() for k in c)}"
    )


def _accepts_callable(fn: Callable, name: str) -> bool:
    """Examine actual parameters of a callable to see if they include `name`.

    Returns True if `fn` has an explicit `name` kwarg or accepts **kwargs.

    Args:
        fn: a function
        nameL the name of the parameter (eg. `average`)

    Returns:
        bool: if fn has name arg
    """
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    for p in sig.parameters.values():
        if p.kind == p.VAR_KEYWORD:
            return True
        if p.name == name and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            return True
    return False


def _apply_metric(
    metric: dict, y_true, y_pred, labels, average: str, n_classes: int
) -> float:
    """Apply a metric function using its declared signature.

    Prefers the ``average`` argument when the metric accepts it, and omits it
    for binary metrics that don't declare a parameter of that name.

    Args:
        metric: Metadata dict returned by ``_load_metric``, keyed on ``fn``.
        y_true: Ground-truth labels.
        y_pred: Predicted labels or probabilities.
        labels: Unique true labels.
        average: Averaging scheme to pass when supported.
        n_classes: Number of classes in the problem.

    Returns:
        float: The computed metric score.
    """
    fn = metric["fn"]
    if _accepts_callable(fn, "average"):
        return fn(y_true, y_pred, labels=labels, average=average)
    return fn(y_true, y_pred, labels=labels)


# --------------------------------------------------------------------------- #
# Imbalance assessment                                                        #
# --------------------------------------------------------------------------- #
def _is_balanced(fractions: np.ndarray, n_classes: int, margin: float) -> bool:
    """All classes within `margin` (fraction points) of an even split."""
    ideal = 1.0 / n_classes
    return bool(np.all(np.abs(np.asarray(fractions) - ideal) <= margin))


def _build_comment(
    *,
    display: str,
    n_total: int,
    n_classes: int,
    pct_min: float,
    min_count: int,
    status: str,
    impact: bool,
    cautious_pct: Optional[float],
    unusable_pct: Optional[float],
    balanced_margin: float,
    average: str,
) -> str:
    base = (
        f"{n_total} samples, {n_classes} class(es), "
        f"rarest class {pct_min:.1f}% ({min_count} samples).<br>"
    )

    below = "100 samples" if min_count < 101 else f"{cautious_pct}%"
    if not impact:
        if status == "balanced":
            return (
                f"{base}Class balance is within {balanced_margin:.0%}. "
                f"NOT an imbalance concern: '{display}' is robust to class "
                f"imbalance (conditioned on true class / built to be). No action needed."
            )
        return (
            f"{base} NOTE: '{display}' is robust to class imbalance, so "
            f"imbalance does NOT degrade this score. Still report per-class "
            f"if the rare class matters operationally (average={average})."
        )

    # Metric IS sensitive to imbalance:
    if status == "balanced":
        return (
            f"{base}Classes are balanced within {balanced_margin:.0%}.<br>"
            f"No imbalance concern for '{display}' (average={average})."
        )
    if status == "imbalanced":
        return (
            f"{base}The metric IS sensitive to imbalance, but "
            f"scalar is still usable.<br>Report "
            f"per-class and interpret with modest caution (average={average})."
        )
    if status == "cautious":
        return (
            f"{base}"
            f"Rare-event regime (below {below}). Do not trust this single number.<br>Report "
            f"per-class precision/recall/F1, PR AUC and bootstrap CIs;<br>"
            f"consider class weights / SMOTE / resampling (average={average})."
        )
    return (
        f"{base} BELOW the unusable threshold ({unusable_pct}%) — severe "
        f"imbalance / rare event.<br> '{display}' is effectively unreliable here.<br>"
        f"Rely on per-class metrics, PR AUC, MCC or balanced accuracy<br>and use "
        f"resampling / weighting (average={average})."
    )


def assess_metric(
    metric_key: str,
    y_true,
    y_pred,
    average: str = "macro",
    *,
    collections: Optional[Mapping[str, dict]] = None,
    balanced_margin: float = 0.05,
    return_score: bool = True,
) -> dict:
    """Assess a classification metric in the presence of class imbalance.

    Parameters
    ----------
    metric_key : str
        Key into one of the metric dictionaries (e.g. ``"bal_acc"``).
    y_true : array-like, shape (n_samples,)
        Ground-truth labels. Used to (a) determine the number of classes and
        (b) drive the imbalance assessment (minority count, status, comment).
    y_pred : array-like, shape (n_samples,)
        Predicted labels (or probabilities/decision scores for PROB_METRICS).
        Passed straight through to the metric callable.
    average : {"binary", "micro", "macro", "weighted"}
        Averaging scheme used for multiclass metrics. Ignored for binary
        metrics that don't accept an ``average`` argument.
    collections : Mapping[str, dict], optional
        Mapping of ``{"PROB_METRICS": ..., "SCALE_1P_METRICS": ...}``. Defaults
        to the bundled demo dictionaries (see ``DEMO_COLLECTIONS``).
    balanced_margin : float
        Max deviation (fraction points) of any class from an even split for it
        to count as ``balanced``. Defaults to 0.05 (5 percentage points).
    return_score : bool
        If True, include the computed score in the result.

    Returns
    -------
    dict
        Keys: ``metric``, ``display``, ``average``, ``n_samples``,
        ``n_classes``, ``classes``, ``class_counts``, ``minority_count``,
        ``minority_fraction``, ``status`` (``"balanced"``/``"imbalanced"``/
        ``"cautious"``/``"unusable"``), ``impact`` (bool),
        ``cautious_percent``, ``unusable_percent``, ``comment``.
        ``score`` is included when ``return_score`` is True.

    Raises
    ------
    ValueError
        If ``average`` is invalid, a tuple is malformed, or ``y_true`` has
        fewer than 2 classes.
    """
    if average not in VALID_AVERAGES:
        raise ValueError(f"average must be one of {VALID_AVERAGES}, got {average!r}.")

    y_true = np.asarray(y_true).ravel()
    if y_true.size == 0:
        raise ValueError("y_true is empty.")

    # --- counts / distribution -------------------------------------------- #
    counts = Counter(y_true.tolist())
    n_total = len(y_true)
    n_classes = len(counts)
    if n_classes < 2:
        raise ValueError(
            f"Need at least 2 classes to assess imbalance, found {n_classes}."
        )
    min_count = min(counts.values())
    minority_fraction = min_count / n_total
    pct_min = minority_fraction * 100.0
    fractions = np.array(list(counts.values()), dtype=float) / n_total

    # --- metric metadata --------------------------------------------------- #
    metric = _load_metric(metric_key, collections)

    # impact flag is binary or multiclass depending on class count
    impact = metric["impact_multiclass"] if n_classes > 2 else metric["impact_binary"]

    # --- score ------------------------------------------------------------- #
    score = None
    if return_score:
        labels = unique_labels(np.asarray(y_true))
        score = _apply_metric(metric, y_true, y_pred, labels, average, n_classes)

    # --- status verdict ---------------------------------------------------- #
    if _is_balanced(fractions, n_classes, balanced_margin):
        status = "balanced"
    elif pct_min >= metric["cautious"] and min_count > 100:
        status = "imbalanced"
    elif pct_min >= metric["unusable"] or (min_count <= 100 and min_count > 20):
        status = "cautious"
    else:
        status = "unusable"

    comment = _build_comment(
        display=metric["display"],
        n_total=n_total,
        n_classes=n_classes,
        pct_min=pct_min,
        min_count=min_count,
        status=status,
        impact=impact,
        cautious_pct=metric["cautious"],
        unusable_pct=metric["unusable"],
        balanced_margin=balanced_margin,
        average=average,
    )

    return {
        "metric": metric_key,
        "display": metric["display"],
        "average": average,
        "n_samples": n_total,
        "n_classes": n_classes,
        "classes": list(counts.keys()),
        "class_counts": {int(k): int(v) for k, v in counts.items()},
        "minority_count": min_count,
        "minority_fraction": minority_fraction,
        "status": status,
        "impact": impact,
        "cautious_percent": metric["cautious"],
        "unusable_percent": metric["unusable"],
        "score": score,
        "comment": comment,
    }


if __name__ == "__main__":
    # binary, heavily imbalanced (96 neg / 4 pos = 4%)
    y_true = np.array([0] * 96 + [1] * 4)
    y_pred = np.array([0] * 100)  # predicts all negative
    collections = PROB_METRICS | SCALE_1P_METRICS
    print(
        assess_metric(
            "accuracy",
            y_true,
            y_pred,
            average="binary",
            collections=collections,
            return_score=False,
        )["comment"]
    )
    # -> accuracy: rarest class 4.0% — BELOW the unusable threshold (5%): severely
    #    imbalanced / rare event. 'accuracy' is effectively unreliable here...

    print(
        assess_metric(
            "roc_auc",
            y_true,
            y_pred,
            average="macro",
            collections=collections,
            return_score=False,
        )["comment"]
    )
    # -> accuracy: rarest class 4.0% — BELOW the unusable threshold (5%): severely
    #    imbalanced / rare event. 'accuracy' is effectively unreliable here...

    print(
        assess_metric(
            "precision",
            y_true,
            y_pred,
            average="macro",
            collections=collections,
            return_score=False,
        )["comment"]
    )
    # -> precision: rarest class 4.0% — below the cautious threshold (10%) ...
    #    consider class weights / SMOTE / resampling...

    print(
        assess_metric(
            "recall",
            y_true,
            y_pred,
            average="macro",
            collections=collections,
            return_score=False,
        )["comment"]
    )
    # -> recall: ... NOT an imbalance concern: 'recall' is robust to class
    #    imbalance (conditioned on true class / built to be). No action needed.

    # balanced multiclass example
    y_true2 = np.repeat([0, 1, 2, 3], 25)
    y_pred2 = np.array([0, 1, 2, 3] * 25)
    res = assess_metric(
        "f1", y_true2, y_pred2, average="macro", collections=collections
    )
    print(res["status"], res["impact"], res["comment"])
    # -> balanced  True  ...Classes are balanced within 5%. No imbalance concern...
