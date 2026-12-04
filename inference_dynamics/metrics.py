"""Group accuracy, normalized cue residual, and paired uncertainty estimates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np


def _array(value: Any, dtype: Any | None = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _probabilities(value: Any, from_logits: bool) -> np.ndarray:
    value = _array(value, np.float64)
    if value.ndim < 1 or value.shape[-1] < 2 or not np.isfinite(value).all():
        raise ValueError("Class distributions must be finite with at least two classes.")
    if from_logits:
        value = value - value.max(axis=-1, keepdims=True)
        value = np.exp(value)
        return value / value.sum(axis=-1, keepdims=True)
    if np.any(value < 0) or not np.allclose(value.sum(axis=-1), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("Probability vectors must be nonnegative and sum to one.")
    return value / value.sum(axis=-1, keepdims=True)


def js_distance(first: Any, second: Any, *, from_logits: bool = True) -> np.ndarray:
    """Square-root Jensen-Shannon divergence using natural logarithms."""
    first = _probabilities(first, from_logits)
    second = _probabilities(second, from_logits)
    if first.shape != second.shape:
        raise ValueError("Jensen-Shannon arguments must have matching shapes.")
    midpoint = (first + second) / 2

    def relative_entropy(distribution: np.ndarray) -> np.ndarray:
        terms = np.zeros_like(distribution)
        positive = distribution > 0
        terms[positive] = distribution[positive] * (
            np.log(distribution[positive]) - np.log(midpoint[positive])
        )
        return terms.sum(axis=-1)

    divergence = (relative_entropy(first) + relative_entropy(second)) / 2
    return np.sqrt(np.maximum(divergence, 0.0))


@dataclass(frozen=True)
class NCRResult:
    values: np.ndarray
    valid: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray

    def summary(self, source_ids: Sequence[str] | None = None) -> dict[str, Any]:
        values = self.values[self.valid]
        if source_ids is not None:
            ids = _array(source_ids, str)
            if ids.shape != self.values.shape:
                raise ValueError("source_ids must match the NCR vector.")
            values = np.asarray([
                self.values[(ids == sample_id) & self.valid].mean()
                for sample_id in dict.fromkeys(ids[self.valid].tolist())
            ])
        return {
            "ncr": float(values.mean()) if values.size else None,
            "ncr_median": float(np.median(values)) if values.size else None,
            "ncr_valid_count": int(self.valid.sum()),
            "ncr_undefined_count": int((~self.valid).sum()),
            "ncr_coverage": float(self.valid.mean()) if self.valid.size else 0.0,
            "ncr_aggregation_units": int(values.size),
            "ncr_unit": "source_mean" if source_ids is not None else "image_cue_pair",
        }


def normalized_cue_residual(
    reset_logits: Any, reference_logits: Any, original_logits: Any,
    *, epsilon: float = 1e-8,
) -> NCRResult:
    """Ratio of reset-reference to original-reference Jensen-Shannon distances."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    numerator = js_distance(reset_logits, reference_logits)
    denominator = js_distance(original_logits, reference_logits)
    if numerator.ndim != 1 or numerator.shape != denominator.shape:
        raise ValueError("NCR expects matching [N, C] logit matrices.")
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > epsilon)
    values = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=values, where=valid)
    return NCRResult(values, valid, numerator, denominator)


def _classification_rows(
    logits: Any, labels: Any, groups: Any, aligned: Any,
    source_ids: Sequence[str] | None, multi_cue: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    probabilities = _probabilities(logits, True)
    if probabilities.ndim != 2:
        raise ValueError("Classification logits must have shape [N, C].")
    labels = _array(labels, np.int64)
    groups = _array(groups)
    aligned = _array(aligned, bool)
    n = len(probabilities)
    if n == 0 or any(item.shape != (n,) for item in (labels, groups, aligned)):
        raise ValueError("Classification metadata must contain one entry per prediction.")
    if labels.min() < 0 or labels.max() >= probabilities.shape[1]:
        raise ValueError("A task label is outside the classifier output range.")
    if source_ids is None:
        return probabilities, labels, groups, aligned, "image_cue_pair"
    source_ids = _array(source_ids, str)
    if source_ids.shape != (n,):
        raise ValueError("source_ids must match the number of predictions.")
    ordered_sources = list(dict.fromkeys(source_ids.tolist()))
    if len(ordered_sources) == n:
        return probabilities, labels, groups, aligned, "source_image"
    if multi_cue == "error":
        raise ValueError("Repeated source images require separate cue reports or multi_cue='mean_probability'.")
    if multi_cue != "mean_probability":
        raise ValueError("multi_cue must be error or mean_probability.")
    pooled_probabilities, pooled_labels, pooled_groups, pooled_aligned = [], [], [], []
    for source in ordered_sources:
        index = np.flatnonzero(source_ids == source)
        for name, array in (("label", labels), ("group", groups), ("alignment", aligned)):
            if len(set(array[index].tolist())) != 1:
                raise ValueError(f"Source {source} has inconsistent {name}; report its cue conditions separately.")
        pooled_probabilities.append(probabilities[index].mean(0))
        pooled_labels.append(labels[index[0]])
        pooled_groups.append(groups[index[0]])
        pooled_aligned.append(aligned[index[0]])
    return (
        np.stack(pooled_probabilities), np.asarray(pooled_labels), np.asarray(pooled_groups),
        np.asarray(pooled_aligned), "source_mean_probability",
    )


def classification_metrics(
    logits: Any, labels: Any, groups: Any, aligned: Any,
    *, expected_groups: Sequence[Any] | None = None,
    source_ids: Sequence[str] | None = None, multi_cue: str = "error",
    missing_groups: str = "error",
) -> dict[str, Any]:
    """Accuracy percentages with explicit group support and aggregation units."""
    probabilities, labels, groups, aligned, unit = _classification_rows(
        logits, labels, groups, aligned, source_ids, multi_cue,
    )
    if missing_groups not in {"error", "report"}:
        raise ValueError("missing_groups must be error or report.")
    correct = probabilities.argmax(1) == labels
    observed = set(groups.tolist())
    expected = observed if expected_groups is None else set(_array(expected_groups).tolist())
    unknown = observed - expected
    missing = expected - observed
    if unknown:
        raise ValueError(f"Unexpected group labels: {sorted(unknown, key=str)}")
    if missing and missing_groups == "error":
        raise ValueError(f"Expected evaluation groups have no observations: {sorted(missing, key=str)}")
    group_accuracy: dict[str, float | None] = {}
    group_count: dict[str, int] = {}
    for group in sorted(expected, key=str):
        selected = groups == group
        key = str(group)
        group_count[key] = int(selected.sum())
        group_accuracy[key] = float(100 * correct[selected].mean()) if selected.any() else None
    observed_worst = min(value for value in group_accuracy.values() if value is not None)
    return {
        "average_accuracy": float(100 * correct.mean()),
        "accuracy": float(100 * correct.mean()),
        "worst_group_accuracy": None if missing else observed_worst,
        "worst_observed_group_accuracy": observed_worst,
        "aligned_accuracy": float(100 * correct[aligned].mean()) if aligned.any() else None,
        "count": int(len(labels)), "aligned_count": int(aligned.sum()),
        "group_accuracy": group_accuracy, "group_count": group_count,
        "missing_groups": sorted((str(group) for group in missing)),
        "worst_group_scope": "declared_groups" if expected_groups is not None else "observed_groups",
        "classification_unit": unit,
    }


def evaluate_logits(
    logits: Any, labels: Any, groups: Any, aligned: Any,
    reference_logits: Any | None = None, original_logits: Any | None = None,
    *, expected_groups: Sequence[Any] | None = None,
    source_ids: Sequence[str] | None = None, multi_cue: str = "error",
    missing_groups: str = "error", epsilon: float = 1e-8,
) -> dict[str, Any]:
    result = classification_metrics(
        logits, labels, groups, aligned, expected_groups=expected_groups,
        source_ids=source_ids, multi_cue=multi_cue, missing_groups=missing_groups,
    )
    if (reference_logits is None) != (original_logits is None):
        raise ValueError("NCR requires both original and cue-removed logits.")
    if reference_logits is not None:
        residual = normalized_cue_residual(logits, reference_logits, original_logits, epsilon=epsilon)
        result.update(residual.summary(source_ids=source_ids))
    return result


def cluster_bootstrap(
    values: Any, source_ids: Sequence[str] | None = None,
    *, statistic: Callable[[np.ndarray], Any] | None = None,
    n_resamples: int = 2000, confidence: float = 0.95, seed: int = 17,
) -> dict[str, Any]:
    """Percentile interval by resampling source images with their cue records intact."""
    values = _array(values, np.float64)
    if values.ndim == 0 or len(values) == 0:
        raise ValueError("Bootstrap values must have a nonempty leading observation axis.")
    if not np.isfinite(values).all():
        raise ValueError("Select the declared valid subset before bootstrapping.")
    if n_resamples < 2 or not 0 < confidence < 1:
        raise ValueError("Use at least two resamples and a confidence strictly between zero and one.")
    if source_ids is None:
        source_ids = np.arange(len(values)).astype(str)
    source_ids = _array(source_ids, str)
    if source_ids.shape != (len(values),):
        raise ValueError("source_ids must match the observation axis.")
    clusters = list(dict.fromkeys(source_ids.tolist()))
    memberships = [np.flatnonzero(source_ids == source) for source in clusters]
    if statistic is None:
        def statistic(selected):
            return selected.mean(axis=0)
    rng = np.random.default_rng(seed)
    statistics = []
    for _ in range(n_resamples):
        selected = rng.integers(0, len(memberships), len(memberships))
        indices = np.concatenate([memberships[index] for index in selected])
        statistics.append(statistic(values[indices]))
    statistics = np.asarray(statistics)
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(statistics, [alpha, 1 - alpha], axis=0)
    return {
        "estimate": np.asarray(statistic(values)).tolist(),
        "lower": lower.tolist(), "upper": upper.tolist(),
        "confidence": confidence, "n_resamples": n_resamples,
        "n_clusters": len(clusters), "n_observations": len(values), "seed": seed,
    }


def aggregate_runs(
    runs: Sequence[Mapping[str, Any]], metric_keys: Sequence[str] | None = None
) -> dict[str, Any]:
    """Aggregate independent runs with sample standard deviation (ddof=1)."""
    if not runs:
        raise ValueError("At least one run is required.")
    if metric_keys is None:
        common = set.intersection(*(set(run) for run in runs))
        metric_keys = sorted(
            key for key in common
            if all(isinstance(run[key], (float, int, np.number)) and not isinstance(run[key], bool) for run in runs)
        )
    result = {}
    for key in metric_keys:
        values = np.asarray([run[key] for run in runs], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Run metric {key} contains undefined values.")
        result[key] = {
            "mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "n_runs": len(values), "values": values.tolist(),
        }
    return result


def layer_error(predicted_layers: Any, target_layers: Any, last_layer: int) -> dict[str, Any]:
    """Physical-layer error and no-reset decisions reported on explicit subsets."""
    predicted = _array(predicted_layers, np.int64)
    target = _array(target_layers, np.int64)
    if predicted.ndim != 1 or predicted.shape != target.shape or last_layer < 1:
        raise ValueError("Layer vectors must match and last_layer must be positive.")
    if np.any((predicted < -1) | (predicted > last_layer) | (target < -1) | (target > last_layer)):
        raise ValueError("Layer decisions must be -1 or a physical network layer.")
    active = (predicted >= 0) & (target >= 0)
    predicted_no_reset = predicted == -1
    target_no_reset = target == -1
    return {
        "layer_error": float(np.abs(predicted[active] - target[active]).mean() / last_layer) if active.any() else None,
        "layer_error_count": int(active.sum()),
        "layer_decision_accuracy": float((predicted == target).mean()) if len(target) else None,
        "no_reset_precision": float(target_no_reset[predicted_no_reset].mean()) if predicted_no_reset.any() else None,
        "no_reset_recall": float(predicted_no_reset[target_no_reset].mean()) if target_no_reset.any() else None,
        "predicted_no_reset_count": int(predicted_no_reset.sum()),
        "target_no_reset_count": int(target_no_reset.sum()),
    }


def paired_pre_post_metrics(
    pre_logits: Any, post_logits: Any, original_logits: Any, reference_logits: Any,
    labels: Any, groups: Any, aligned: Any, valid_mask: Any,
    *, expected_groups: Sequence[Any] | None = None, epsilon: float = 1e-8,
) -> dict[str, Any]:
    """Compare interventions on one fixed subset with both candidates available."""
    arrays = [_array(value) for value in (pre_logits, post_logits, original_logits, reference_logits, labels, groups, aligned)]
    valid = _array(valid_mask, bool)
    if valid.ndim != 1 or any(len(value) != len(valid) for value in arrays):
        raise ValueError("Paired comparison arrays must share one observation axis.")
    if not valid.any():
        return {"paired_count": 0, "pre_post_wg_gap": None, "ncr_reduction": None}
    pre, post, original, reference, labels, groups, aligned = [value[valid] for value in arrays]
    pre_metrics = evaluate_logits(
        pre, labels, groups, aligned, reference, original, expected_groups=expected_groups,
        missing_groups="report", epsilon=epsilon,
    )
    post_metrics = evaluate_logits(
        post, labels, groups, aligned, reference, original, expected_groups=expected_groups,
        missing_groups="report", epsilon=epsilon,
    )
    wg_pre, wg_post = pre_metrics["worst_group_accuracy"], post_metrics["worst_group_accuracy"]
    ncr_pre, ncr_post = pre_metrics["ncr"], post_metrics["ncr"]
    return {
        "paired_count": int(valid.sum()),
        "pre_post_wg_gap": None if wg_pre is None or wg_post is None else wg_pre - wg_post,
        "ncr_reduction": None if ncr_pre is None or ncr_post is None else ncr_post - ncr_pre,
        "pre": pre_metrics, "post": post_metrics,
    }
