"""Fit candidate models with BIC and summarize model recovery.

The script treats each simulated dataset as one complete experiment. Within a
dataset, it averages the primary outcome (brownie rating - cupcake rating) over
participants for each of the 54 trials. Candidate models are fit to these trial
means, which avoids treating repeated trials from the same participant as fully
independent observations.

The model mean mu[m,t](theta) is the continuous, noise-free predicted brownie
rating minus cupcake rating, with no added noise, rounding, or clipping.
Response noise and participant-level variation
enter the simulated observations. The fitted intercept and residual variance
are separate terms in the Gaussian likelihood.

Mean-structure parameters
-------------------------
Bayesian model  : beta is estimated on a log-spaced grid.
Heuristic model : gamma is estimated on a linear grid.
Choice model    : no preference parameter.

All models estimate a dataset intercept and residual variance. Therefore the
BIC parameter counts are 3 for Bayesian, 3 for Heuristic, and 2 for Choice.

Usage
-----
Run after generate_simulated_datasets.py::

    python3 fit_model_recovery.py

Specify another simulation directory::

    python3 fit_model_recovery.py --data-dir path/to/simulated_data

Outputs
-------
model_selection_results.csv
    Dataset-level BIC values, selected model, fitted beta/gamma, and delta BIC.
confusion_counts.csv
    Counts with generating models in rows and selected models in columns.
confusion_percent.csv
    Row-normalized recovery percentages.
model_recovery_confusion.png/.pdf/.svg
    Presentation-ready confusion-matrix figure.
analysis_manifest.json
    Fitting grids, BIC definition, and recovery summary.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from alternative_models import (
    K_CONDITIONS,
    MODEL_NAMES,
    W_CONDITIONS,
    choice_model,
    heuristic_model,
)
from inferred_preference_model import expected_ratings, posteriors


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "simulated_data"
FITTED_PREDICTION = (
    "mu[m,t](theta) is the continuous, deterministic predicted brownie rating "
    "minus predicted cupcake rating. The fitted predictions receive no added "
    "noise, rounding, or clipping."
)
DISPLAY_NAMES = {
    "bayes": "Bayesian",
    "heuristic": "Heuristic",
    "choice": "Choice",
}
# Study design previously stored in simulated_data/manifest.json.
STUDY_MANIFEST = {
    "box": {"brownie": 5, "cupcake": 5},
    "items_kept": 5,
    "decisions": [[0, 5], [1, 4], [2, 3], [3, 2], [4, 1], [5, 0]],
    "n_K_conditions": 3,
    "n_W_conditions": 3,
    "n_trials_per_participant": 54,
    "models": ["bayes", "heuristic", "choice"],
    "taste_space": "r_brownie + r_cupcake = 1",
    "replications_per_model": 200,
    "total_datasets": 600,
    "n_participants_per_dataset": 40,
    "parameters": {
        "beta": 10.0,
        "rho": [4.0, 2.0],
        "gamma": 0.5,
        "projection": 0.0,
        "norm": "sum1",
        "response_noise_sd": 20.0,
        "preference_sd": 10.0,
        "common_rating_sd": 5.0,
    },
    "base_seed": 644,
    "primary_outcome": "rating_diff = rating_brownie - rating_cupcake",
}


def load_manifest():
    """Return a copy of the hardcoded 644 study design."""
    return copy.deepcopy(STUDY_MANIFEST)


def load_truth(data_dir: Path):
    path = data_dir / "dataset_truth.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing dataset truth file: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    truth = {row["dataset_id"]: row["generating_model"] for row in rows}
    if len(truth) != len(rows):
        raise ValueError("dataset_truth.csv contains duplicate dataset_id values")
    return truth


def load_trial_means(data_dir: Path, n_trials: int):
    """Stream the long response file and return one mean difference per trial."""
    path = data_dir / "simulated_datasets.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"missing simulated response file: {path}")

    sums = {}
    counts = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dataset_id = row["dataset_id"]
            trial_index = int(row["trial_id"]) - 1
            if not 0 <= trial_index < n_trials:
                raise ValueError(
                    f"trial_id {trial_index + 1} is outside 1..{n_trials}"
                )
            if dataset_id not in sums:
                sums[dataset_id] = np.zeros(n_trials, dtype=float)
                counts[dataset_id] = np.zeros(n_trials, dtype=int)
            sums[dataset_id][trial_index] += float(row["rating_diff"])
            counts[dataset_id][trial_index] += 1

    means = {}
    for dataset_id in sums:
        if np.any(counts[dataset_id] == 0):
            missing = np.flatnonzero(counts[dataset_id] == 0) + 1
            raise ValueError(f"{dataset_id} is missing trials {missing.tolist()}")
        means[dataset_id] = sums[dataset_id] / counts[dataset_id]
    return means


def ordered_trials(manifest):
    decision_set = [tuple(d) for d in manifest["decisions"]]
    return [
        (K, W, decision)
        for K in K_CONDITIONS
        for W in W_CONDITIONS
        for decision in decision_set
    ]


def bayesian_prediction(beta, manifest, trials):
    box_info = manifest["box"]
    box = (box_info["brownie"], box_info["cupcake"])
    keep = manifest["items_kept"]
    params = manifest["parameters"]
    rho_value = params["rho"]
    rho = None if rho_value is None else tuple(rho_value)
    decision_set = [tuple(d) for d in manifest["decisions"]]
    values = []

    for K in K_CONDITIONS:
        for W in W_CONDITIONS:
            posterior_matrix, all_decisions = posteriors(
                box=box,
                k=keep,
                K=K,
                W=W,
                beta=float(beta),
                rho=rho,
                projection=params["projection"],
                norm=params["norm"],
            )
            by_decision = {
                decision: expected_ratings(posterior_matrix[i])
                for i, decision in enumerate(all_decisions)
            }
            for decision in decision_set:
                rating_b, rating_c = by_decision[decision]
                values.append(rating_b - rating_c)

    if len(values) != len(trials):
        raise AssertionError("Bayesian prediction length does not match trial design")
    return np.asarray(values, dtype=float)


def heuristic_prediction(gamma, manifest, trials):
    keep = manifest["items_kept"]
    return 100 * np.asarray(
        [
            heuristic_model(d, K, W, gamma=float(gamma), keep=keep)
            for K, W, d in trials
        ],
        dtype=float,
    )


def choice_prediction(manifest, trials):
    keep = manifest["items_kept"]
    return 100 * np.asarray(
        [choice_model(d, K, W, keep=keep) for K, W, d in trials],
        dtype=float,
    )



def profile_gaussian_bic(observed, predicted, n_parameters):
    """Profile an intercept and Gaussian variance, then calculate BIC."""
    intercept = float(np.mean(observed - predicted))
    residual = observed - predicted - intercept
    n = len(observed)
    variance = max(float(np.mean(residual ** 2)), 1e-12)
    log_likelihood = -0.5 * n * (math.log(2 * math.pi * variance) + 1)
    bic = n_parameters * math.log(n) - 2 * log_likelihood
    return {
        "bic": bic,
        "log_likelihood": log_likelihood,
        "intercept": intercept,
        "residual_sd": math.sqrt(variance),
    }


def prepare_prediction_grids(manifest, beta_grid, gamma_grid):
    """Build the model means directly, without noise, rounding, or clipping."""
    trials = ordered_trials(manifest)
    expected_n = manifest["n_trials_per_participant"]
    if len(trials) != expected_n:
        raise ValueError(
            f"manifest implies {len(trials)} trials but records {expected_n}"
        )

    print(f"Precomputing {len(beta_grid)} Bayesian prediction vectors...")
    bayesian = np.stack(
        [bayesian_prediction(beta, manifest, trials) for beta in beta_grid]
    )
    heuristic = np.stack(
        [heuristic_prediction(gamma, manifest, trials) for gamma in gamma_grid]
    )
    choice = choice_prediction(manifest, trials)[None, :]
    return trials, {
        "bayes": (beta_grid, bayesian),
        "heuristic": (gamma_grid, heuristic),
        "choice": (np.array([np.nan]), choice),
    }


def fit_one_dataset(observed, grids):
    fits = {}
    for model in MODEL_NAMES:
        parameter_grid, prediction_grid = grids[model]
        n_parameters = 2 if model == "choice" else 3
        candidates = [
            profile_gaussian_bic(observed, prediction, n_parameters)
            for prediction in prediction_grid
        ]
        best_index = int(np.argmin([candidate["bic"] for candidate in candidates]))
        best = candidates[best_index]
        best["parameter"] = (
            "" if model == "choice" else float(parameter_grid[best_index])
        )
        fits[model] = best

    ordered = sorted(MODEL_NAMES, key=lambda model: fits[model]["bic"])
    return fits, ordered[0], fits[ordered[1]]["bic"] - fits[ordered[0]]["bic"]


def write_selection_results(path: Path, results):
    columns = [
        "dataset_id",
        "generating_model",
        "selected_model",
        "delta_bic",
        "bic_bayes",
        "bic_heuristic",
        "bic_choice",
        "fitted_beta",
        "fitted_gamma",
        "bayes_intercept",
        "heuristic_intercept",
        "choice_intercept",
        "bayes_residual_sd",
        "heuristic_residual_sd",
        "choice_residual_sd",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow(result)


def confusion_matrices(results):
    index = {model: i for i, model in enumerate(MODEL_NAMES)}
    counts = np.zeros((len(MODEL_NAMES), len(MODEL_NAMES)), dtype=int)
    for result in results:
        counts[
            index[result["generating_model"]],
            index[result["selected_model"]],
        ] += 1
    row_totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(
        100 * counts,
        row_totals,
        out=np.zeros_like(counts, dtype=float),
        where=row_totals > 0,
    )
    return counts, percentages


def write_matrix(path: Path, matrix, number_format):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["generating_model"] + list(MODEL_NAMES))
        for i, model in enumerate(MODEL_NAMES):
            writer.writerow([model] + [number_format(x) for x in matrix[i]])


def plot_confusion_matrix(counts, percentages, output_dir: Path):
    """Plot row-normalized recovery; rows are truth and columns are selections."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    image = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    labels = [DISPLAY_NAMES[model] for model in MODEL_NAMES]
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Selected model")
    ax.set_ylabel("Generating model")
    ax.set_title("Model recovery by BIC", pad=12, fontweight="bold")

    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if percentages[i, j] >= 55 else "#172033"
            ax.text(
                j,
                i,
                f"{percentages[i, j]:.1f}%\n(n={counts[i, j]})",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="bold" if i == j else "normal",
            )

    for i in range(len(labels)):
        ax.add_patch(
            plt.Rectangle(
                (i - 0.5, i - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#173f7a",
                linewidth=1.8,
            )
        )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Datasets selected (%)")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for suffix, kwargs in (
        ("png", {"dpi": 300}),
        ("pdf", {}),
        ("svg", {}),
    ):
        fig.savefig(
            output_dir / f"model_recovery_confusion.{suffix}",
            bbox_inches="tight",
            facecolor="white",
            **kwargs,
        )
    plt.close(fig)


def run(args):
    data_dir = Path(args.data_dir).resolve()
    output_dir = (
        Path(args.out).resolve() if args.out else data_dir / "model_recovery"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    truth = load_truth(data_dir)
    trial_means = load_trial_means(
        data_dir, int(manifest["n_trials_per_participant"])
    )
    if set(truth) != set(trial_means):
        missing_truth = sorted(set(trial_means) - set(truth))
        missing_data = sorted(set(truth) - set(trial_means))
        raise ValueError(
            f"truth/data mismatch; missing truth={missing_truth[:5]}, "
            f"missing data={missing_data[:5]}"
        )

    beta_grid = np.geomspace(args.beta_min, args.beta_max, args.beta_points)
    gamma_grid = np.linspace(args.gamma_min, args.gamma_max, args.gamma_points)
    _, grids = prepare_prediction_grids(manifest, beta_grid, gamma_grid)

    results = []
    for index, dataset_id in enumerate(sorted(trial_means), start=1):
        fits, selected, delta_bic = fit_one_dataset(trial_means[dataset_id], grids)
        results.append(
            {
                "dataset_id": dataset_id,
                "generating_model": truth[dataset_id],
                "selected_model": selected,
                "delta_bic": f"{delta_bic:.6f}",
                "bic_bayes": f"{fits['bayes']['bic']:.6f}",
                "bic_heuristic": f"{fits['heuristic']['bic']:.6f}",
                "bic_choice": f"{fits['choice']['bic']:.6f}",
                "fitted_beta": f"{fits['bayes']['parameter']:.6f}",
                "fitted_gamma": f"{fits['heuristic']['parameter']:.6f}",
                "bayes_intercept": f"{fits['bayes']['intercept']:.6f}",
                "heuristic_intercept": f"{fits['heuristic']['intercept']:.6f}",
                "choice_intercept": f"{fits['choice']['intercept']:.6f}",
                "bayes_residual_sd": f"{fits['bayes']['residual_sd']:.6f}",
                "heuristic_residual_sd": f"{fits['heuristic']['residual_sd']:.6f}",
                "choice_residual_sd": f"{fits['choice']['residual_sd']:.6f}",
            }
        )
        if index % 50 == 0 or index == len(trial_means):
            print(f"Fit {index}/{len(trial_means)} datasets")

    write_selection_results(output_dir / "model_selection_results.csv", results)
    counts, percentages = confusion_matrices(results)
    write_matrix(output_dir / "confusion_counts.csv", counts, lambda x: str(int(x)))
    write_matrix(
        output_dir / "confusion_percent.csv",
        percentages,
        lambda x: f"{float(x):.6f}",
    )
    plot_confusion_matrix(counts, percentages, output_dir)

    overall_accuracy = float(np.trace(counts) / counts.sum())
    per_model_accuracy = {
        model: float(percentages[i, i] / 100)
        for i, model in enumerate(MODEL_NAMES)
    }
    analysis_manifest = {
        "selection_criterion": "BIC",
        "analysis_unit": "54 participant-averaged trial difference scores per dataset",
        "primary_outcome": "rating_brownie - rating_cupcake",
        "likelihood": "Gaussian likelihood with fitted dataset intercept and residual variance",
        "fitted_prediction": FITTED_PREDICTION,
        "bic_parameter_counts": {"bayes": 3, "heuristic": 3, "choice": 2},
        "beta_grid": {
            "minimum": args.beta_min,
            "maximum": args.beta_max,
            "points": args.beta_points,
            "spacing": "log",
        },
        "gamma_grid": {
            "minimum": args.gamma_min,
            "maximum": args.gamma_max,
            "points": args.gamma_points,
            "spacing": "linear",
        },
        "n_datasets": len(results),
        "overall_recovery_accuracy": overall_accuracy,
        "per_model_recovery_accuracy": per_model_accuracy,
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(analysis_manifest, indent=2), encoding="utf-8"
    )

    print(f"Overall recovery accuracy: {100 * overall_accuracy:.1f}%")
    print("Rows: generating model; columns: selected model")
    print(counts)
    print(f"Wrote model-recovery outputs to {output_dir}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out", default=None)
    parser.add_argument("--beta-min", type=float, default=0.5)
    parser.add_argument("--beta-max", type=float, default=50.0)
    parser.add_argument("--beta-points", type=int, default=61)
    parser.add_argument("--gamma-min", type=float, default=0.0)
    parser.add_argument("--gamma-max", type=float, default=1.5)
    parser.add_argument("--gamma-points", type=int, default=121)
    return parser


def validate_args(args):
    if args.beta_min <= 0 or args.beta_max <= args.beta_min:
        raise ValueError("beta bounds must satisfy 0 < beta_min < beta_max")
    if args.beta_points < 2:
        raise ValueError("beta grid requires at least two points")
    if args.gamma_min < 0 or args.gamma_max <= args.gamma_min:
        raise ValueError("gamma bounds must satisfy 0 <= gamma_min < gamma_max")
    if args.gamma_points < 2:
        raise ValueError("gamma grid requires at least two points")


if __name__ == "__main__":
    parsed_args = build_parser().parse_args()
    validate_args(parsed_args)
    run(parsed_args)
