"""Estimate how participant count affects model recovery at fixed trials.

The script keeps the original 54 trials per participant and writes a results
table, an analysis manifest, and a single-panel PNG/PDF/SVG figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


from alternative_models import MODEL_NAMES
from fit_model_recovery import (
    DEFAULT_DATA_DIR,
    FITTED_PREDICTION,
    load_manifest,
    prepare_prediction_grids,
)
from generate_simulated_datasets import build_prediction_table


OUTPUT_DIR = DEFAULT_DATA_DIR / "model_recovery"
PARTICIPANT_COUNTS = (5, 10, 20, 40, 80)
RECOVERY_TARGET = 0.90
DISPLAY_NAMES = {"bayes": "Bayesian", "heuristic": "Heuristic"}
MODEL_COLORS = {"bayes": "#2B6CB0", "heuristic": "#D97706"}
MODEL_STYLES = {
    "bayes": {"marker": "o", "markersize": 6, "linewidth": 2, "zorder": 3},
    "heuristic": {
        "marker": "s", "markersize": 3.5, "linewidth": 1.4,
        "linestyle": "--", "zorder": 4,
    },
}


def prediction_grids(manifest: dict, beta_points: int, gamma_points: int):
    beta_grid = np.geomspace(0.5, 50.0, beta_points)
    gamma_grid = np.linspace(0.0, 1.5, gamma_points)
    _, grids = prepare_prediction_grids(manifest, beta_grid, gamma_grid)
    return {model: predictions for model, (_, predictions) in grids.items()}


def generating_ratings(manifest: dict):
    params = manifest["parameters"]
    box_info = manifest["box"]
    _, predictions = build_prediction_table(
        box=(box_info["brownie"], box_info["cupcake"]),
        keep=int(manifest["items_kept"]),
        decision_set=[tuple(d) for d in manifest["decisions"]],
        beta=float(params["beta"]),
        rho=None if params["rho"] is None else tuple(params["rho"]),
        projection=float(params["projection"]),
        norm=params["norm"],
        gamma=float(params["gamma"]),
    )
    return predictions


def simulate_trial_means(
    mu: np.ndarray,
    n_participants: int,
    n_replications: int,
    rng: np.random.Generator,
    noise_sd: float,
    preference_sd: float,
    common_sd: float,
) -> np.ndarray:
    """Simulate participant ratings and return replication-level trial means."""
    n_trials = len(mu)
    common = rng.normal(0, common_sd, (n_replications, n_participants, 1))
    preference = rng.normal(
        0, preference_sd, (n_replications, n_participants, 1)
    )
    error_b = rng.normal(
        0, noise_sd, (n_replications, n_participants, n_trials)
    )
    error_c = rng.normal(
        0, noise_sd, (n_replications, n_participants, n_trials)
    )
    rating_b = np.clip(
        np.rint(
            mu[None, None, :, 0]
            + common
            + preference / 2
            + error_b
        ),
        0,
        100,
    )
    rating_c = np.clip(
        np.rint(
            mu[None, None, :, 1]
            + common
            - preference / 2
            + error_c
        ),
        0,
        100,
    )
    return (rating_b - rating_c).mean(axis=1)


def select_models(observed: np.ndarray, grids: dict):
    """Select by BIC using predictions without added noise, rounding, or clipping."""
    n = observed.shape[1]
    observed_centered = observed - observed.mean(axis=1, keepdims=True)
    bic_parts = []
    for model in MODEL_NAMES:
        candidates = grids[model]
        candidates = candidates - candidates.mean(axis=1, keepdims=True)
        residual = observed_centered[:, None, :] - candidates[None, :, :]
        variance = np.maximum(np.mean(residual**2, axis=2), 1e-12)
        n_parameters = 2 if model == "choice" else 3
        bic = n_parameters * math.log(n) + n * (
            np.log(2 * math.pi * variance) + 1
        )
        bic_parts.append(np.min(bic, axis=1))
    return np.asarray(MODEL_NAMES)[np.argmin(np.stack(bic_parts, axis=1), axis=1)]


def wilson_interval(successes: int, total: int, z: float = 1.959964):
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(
        p * (1 - p) / total + z**2 / (4 * total**2)
    ) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_scenario(
    n_participants: int,
    predictions: dict,
    grids: dict,
    n_replications: int,
    seed: int,
    noise_sd: float,
    preference_sd: float,
    common_sd: float,
):
    rows = []
    for model_index, model in enumerate(("bayes", "heuristic")):
        rng = np.random.default_rng(seed + 100_003 * model_index)
        observed = simulate_trial_means(
            predictions[model],
            n_participants,
            n_replications,
            rng,
            noise_sd,
            preference_sd,
            common_sd,
        )
        selected = select_models(observed, grids)
        successes = int(np.sum(selected == model))
        lower, upper = wilson_interval(successes, n_replications)
        rows.append(
            {
                "analysis": "participants",
                "strategy": "original_54",
                "generating_model": model,
                "n_participants": n_participants,
                "trials_per_participant": observed.shape[1],
                "n_simulations": n_replications,
                "recovered": successes,
                "recovery_rate": successes / n_replications,
                "ci95_lower": lower,
                "ci95_upper": upper,
            }
        )
    return rows


def write_rows(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def earliest_target(rows: list[dict]):
    return {
        model: min(
            (
                row["n_participants"]
                for row in rows
                if row["generating_model"] == model
                and row["recovery_rate"] >= RECOVERY_TARGET
            ),
            default=None,
        )
        for model in DISPLAY_NAMES
    }


def plot_results(rows: list[dict], output_dir: Path, n_replications: int):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(3.5, 3.1), layout="constrained")

    for model in ("bayes", "heuristic"):
        current = sorted(
            (r for r in rows if r["generating_model"] == model),
            key=lambda r: int(r["n_participants"]),
        )
        x = np.array([int(r["n_participants"]) for r in current])
        y = 100 * np.array([float(r["recovery_rate"]) for r in current])
        low = 100 * np.array([float(r["ci95_lower"]) for r in current])
        high = 100 * np.array([float(r["ci95_upper"]) for r in current])
        ax.fill_between(x, low, high, color=MODEL_COLORS[model], alpha=0.14)
        ax.plot(
            x,
            y,
            color=MODEL_COLORS[model],
            label=DISPLAY_NAMES[model],
            **MODEL_STYLES[model],
        )

    ax.axhline(100 * RECOVERY_TARGET, color="#6B7280",
               linestyle=(0, (3, 3)), linewidth=0.9, label="90% target")
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(PARTICIPANT_COUNTS)
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.7)
    ax.tick_params(direction="out", length=3)
    ax.set_title("Model recovery by participant count", loc="left", fontweight="bold")
    ax.set_xlabel("Number of participants\n(54 trials per participant)")
    ax.set_ylabel("Correct model recovery (%)")
    ax.legend(
        loc="lower right",
        frameon=False,
        title=f"{n_replications:,} datasets per model per size\n95% Wilson intervals",
        title_fontsize=7,
    )
    fig.savefig(
        output_dir / "design_recovery_rate.png",
        dpi=400,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        output_dir / "design_recovery_rate.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        output_dir / "design_recovery_rate.svg",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def run(args):
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    if int(manifest["n_trials_per_participant"]) != 54:
        raise ValueError("This design analysis expects the existing 54-trial design")

    grids = prediction_grids(
        manifest, beta_points=args.beta_points, gamma_points=args.gamma_points
    )
    predictions = generating_ratings(manifest)

    params = manifest["parameters"]
    noise_sd = float(params["response_noise_sd"])
    preference_sd = float(params["preference_sd"])
    common_sd = float(params["common_rating_sd"])
    rows = []

    for i, n_participants in enumerate(PARTICIPANT_COUNTS):
        rows.extend(
            evaluate_scenario(
                n_participants,
                predictions,
                grids,
                args.replications,
                args.seed + 10_000 * i,
                noise_sd,
                preference_sd,
                common_sd,
            )
        )

    results_path = output_dir / "design_recovery_results.csv"
    write_rows(results_path, rows)

    target_summary = {
        "participants_at_or_above_90_percent": earliest_target(rows),
    }
    analysis_manifest = {
        "purpose": "Estimate participant requirements at fixed trials for model recovery",
        "selection_criterion": "BIC",
        "fitted_prediction": FITTED_PREDICTION,
        "candidate_models": list(MODEL_NAMES),
        "reported_generating_models": ["bayes", "heuristic"],
        "n_simulations_per_model_per_design": args.replications,
        "participant_grid": list(PARTICIPANT_COUNTS),
        "participant_analysis_trials_per_participant": 54,
        "uncertainty": "95% Wilson binomial confidence interval",
        "simulation_parameters": {
            "response_noise_sd": noise_sd,
            "preference_sd": preference_sd,
            "common_rating_sd": common_sd,
        },
        "target_summary": target_summary,
        "interpretation_limit": (
            "One-factor-at-a-time design analysis; results are conditional on the "
            "specified generating parameters and noise model, not a universal power rule."
        ),
    }
    (output_dir / "design_recovery_manifest.json").write_text(
        json.dumps(analysis_manifest, indent=2), encoding="utf-8"
    )
    plot_results(rows, output_dir, args.replications)

    print(json.dumps(target_summary, indent=2))
    print(f"Wrote design-recovery outputs to {output_dir}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--replications", type=int, default=200)
    parser.add_argument("--beta-points", type=int, default=61)
    parser.add_argument("--gamma-points", type=int, default=121)
    parser.add_argument("--seed", type=int, default=20261127)
    return parser


def validate_args(args):
    if args.replications < 20:
        raise ValueError("--replications must be at least 20")
    if min(args.beta_points, args.gamma_points) < 2:
        raise ValueError("parameter grids require at least two points")


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    validate_args(parsed)
    run(parsed)
