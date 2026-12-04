"""Summaries and figures computed directly from committed dynamics scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..metrics import cluster_bootstrap
from .cache import DynamicsCache


def _trace_arrays(cache: DynamicsCache) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    records = [record for record in cache.records.values() if record["relevant"]]
    if not records:
        raise ValueError("No cue pairs pass the configured relevance threshold.")
    layers = np.asarray(records[0]["layer_ids"], dtype=int)
    if any(record["layer_ids"] != layers.tolist() for record in records):
        raise ValueError("All scans in one report must use the same layer lattice.")
    locality = np.asarray([record["locality"] for record in records], dtype=float)
    withdrawability = np.asarray([record["withdrawability"] for record in records], dtype=float)
    if not np.isfinite(locality).all() or not np.isfinite(withdrawability).all():
        raise ValueError("Relevant cue pairs contain undefined dynamics values.")
    return records, layers, locality, withdrawability


def _first_run(values: np.ndarray, layers: np.ndarray, threshold: float, persistence: int) -> np.ndarray:
    onset = np.full(len(values), -1, dtype=int)
    for start in range(len(layers) - persistence + 1):
        if not np.all(np.diff(layers[start : start + persistence]) == 1):
            continue
        qualifying = (values[:, start : start + persistence] <= threshold).all(1) & (onset < 0)
        onset[qualifying] = layers[start]
    return onset


def summarize_scan(
    cache: DynamicsCache,
    *, locality_threshold: float = 0.5, locality_persistence: int = 2,
    n_resamples: int = 2000, seed: int = 17,
) -> dict[str, Any]:
    """Report stable lock-in and an explicitly thresholded locality-order statistic."""
    if not 0 <= locality_threshold <= 1 or locality_persistence < 1:
        raise ValueError("Invalid locality-onset rule.")
    records, layers, locality, withdrawability = _trace_arrays(cache)
    source_ids = [record.get("source_id", record["id"]) for record in records]
    lock = np.asarray([record["lock_layer"] for record in records], dtype=int)
    target = np.asarray([record["target_layer"] for record in records], dtype=int)
    stable = lock >= 0
    locality_onset = _first_run(locality, layers, locality_threshold, locality_persistence)
    locality_first = stable & (locality_onset >= 0) & (locality_onset < lock)
    depth = lock[stable] / layers[-1] if layers[-1] else np.asarray([])
    reasons: dict[str, int] = {}
    for record in cache.records.values():
        reason = record.get("reason", "unspecified")
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "provenance": cache.metadata,
        "total_pairs": len(cache), "relevant_pairs": len(records),
        "source_images": len(set(source_ids)),
        "relevance_coverage": len(records) / len(cache),
        "stable_lock_count": int(stable.sum()), "stable_lock_percent": float(100 * stable.mean()),
        "no_stable_lock_count": int((~stable).sum()),
        "actionable_count": int((target >= 0).sum()), "actionable_percent": float(100 * (target >= 0).mean()),
        "lock_depth_median": float(np.median(depth)) if depth.size else None,
        "lock_depth_q25": float(np.quantile(depth, 0.25)) if depth.size else None,
        "lock_depth_q75": float(np.quantile(depth, 0.75)) if depth.size else None,
        "locality_first_percent_of_relevant": float(100 * locality_first.mean()),
        "locality_first_percent_of_locked": float(100 * locality_first[stable].mean()) if stable.any() else None,
        "locality_first_count": int(locality_first.sum()),
        "locality_order_rule": {"threshold": locality_threshold, "persistence": locality_persistence},
        "stable_lock_interval": cluster_bootstrap(stable.astype(float), source_ids, n_resamples=n_resamples, seed=seed),
        "locality_first_interval": cluster_bootstrap(locality_first.astype(float), source_ids, n_resamples=n_resamples, seed=seed),
        "layer_ids": layers.tolist(), "normalized_depth": (layers / layers[-1]).tolist(),
        "locality": cluster_bootstrap(locality, source_ids, n_resamples=n_resamples, seed=seed),
        "withdrawability": cluster_bootstrap(withdrawability, source_ids, n_resamples=n_resamples, seed=seed),
        "no_reset_reasons": reasons,
        "rate_unit": "image_cue_pair", "confidence_cluster": "source_image",
        "rate_intervals_unit": "fraction",
    }


def plot_scan(
    cache: DynamicsCache, output_dir: str | Path,
    *, locality_threshold: float = 0.5, locality_persistence: int = 2,
    n_resamples: int = 2000, seed: int = 17,
) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    summary = summarize_scan(
        cache, locality_threshold=locality_threshold, locality_persistence=locality_persistence,
        n_resamples=n_resamples, seed=seed,
    )
    records, layers, _, _ = _trace_arrays(cache)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.asarray(summary["normalized_depth"])
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), constrained_layout=True)
    for key, color, label in (
        ("locality", "#3F709A", "Locality"),
        ("withdrawability", "#BC704B", "Withdrawability"),
    ):
        curve = summary[key]
        axes[0].plot(x, curve["estimate"], color=color, label=label, linewidth=1.8)
        axes[0].fill_between(x, curve["lower"], curve["upper"], color=color, alpha=0.16, linewidth=0)
    wd_threshold = cache.metadata["dynamics_config"]["withdrawability_threshold"]
    axes[0].axhline(wd_threshold, color="#737373", linestyle="--", linewidth=0.9)
    axes[0].set(xlabel="Normalized layer depth", ylabel="Score", title="Evidence dynamics")
    axes[0].legend(frameon=False, loc="best")
    lock_depths = np.asarray([record["lock_layer"] / layers[-1] for record in records if record["lock_layer"] >= 0])
    bins = np.linspace(0, 1, 11)
    axes[1].hist(lock_depths, bins=bins, color="#56857B", edgecolor="white", linewidth=0.7)
    axes[1].set(xlabel="Normalized lock-in depth", ylabel="Pair count", title="Stable lock-in")
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].text(0.98, 0.97, f"No stable lock: {summary['no_stable_lock_count']}", transform=axes[1].transAxes, ha="right", va="top", fontsize=8)
    targets = np.asarray([record["target_layer"] for record in records])
    active_layers = sorted(set(targets[targets >= 0].tolist()))
    frequencies = [(targets == layer).sum() for layer in active_layers]
    axes[2].bar(active_layers, frequencies, color="#8D7BA8", width=0.8)
    axes[2].set(xlabel="Physical reset layer", ylabel="Pair count", title="Dynamics-derived targets")
    axes[2].set_xlim(layers[0] - 0.5, layers[-1] + 0.5)
    axes[2].set_ylim(0, max(frequencies) * 1.18 if frequencies else 1)
    axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True))
    if not frequencies:
        axes[2].text(0.5, 0.5, "No actionable reset layer", transform=axes[2].transAxes,
                     ha="center", va="center", fontsize=9, color="#737373")
    axes[2].text(0.98, 0.97, f"No reset: {(targets < 0).sum()}", transform=axes[2].transAxes, ha="right", va="top", fontsize=8)
    paths = {suffix: output_dir / f"dynamics.{suffix}" for suffix in ("png", "pdf")}
    for suffix, path in paths.items():
        fig.savefig(path, dpi=300 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)
    paths["summary"] = output_dir / "dynamics_summary.json"
    with paths["summary"].open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize committed layer-withdrawal scans.")
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--locality-threshold", type=float, default=0.5)
    parser.add_argument("--locality-persistence", type=int, default=2)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    paths = plot_scan(
        DynamicsCache(args.scan), args.output_dir,
        locality_threshold=args.locality_threshold, locality_persistence=args.locality_persistence,
        n_resamples=args.bootstrap_resamples, seed=args.seed,
    )
    print(json.dumps({key: str(path) for key, path in paths.items()}, indent=2))


def analyze_cache(
    cache_path: str | Path, output_dir: str | Path,
    *, bootstrap: int = 2000, seed: int = 17, locality_threshold: float = 0.5,
    locality_persistence: int = 2,
) -> dict[str, Path]:
    return plot_scan(
        DynamicsCache(cache_path), output_dir, n_resamples=bootstrap, seed=seed,
        locality_threshold=locality_threshold, locality_persistence=locality_persistence,
    )


if __name__ == "__main__":
    main()
