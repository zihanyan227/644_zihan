"""Generate repeated simulated datasets for all three inferred-preference models.

Default design
--------------
Box: 5 brownies + 5 cupcakes
A keeps: 5 items
Conditions: 3 knowledge (K) x 3 care (W) x 6 legal decisions = 54 trials
Replications: 200 independently generated datasets per model (600 total)
Participants: 40 per dataset

The six mathematically possible decisions are 0B+5C, 1B+4C, ..., 5B+0C.
If the experiment intentionally uses only five of them, pass the exact five with
``--decisions``. The excluded decision must be an explicit design choice.

Examples
--------
Generate the default 600 datasets::

    python3 generate_simulated_datasets.py

Quick code check::

    python3 generate_simulated_datasets.py --replications 2 --n-participants 3 \
        --out /tmp/inferred_preference_smoke

Outputs
-------
simulated_datasets.csv.gz
    Long-format participant responses. One row per dataset x participant x trial.
dataset_truth.csv
    One row per simulated dataset with its generating model, seed, and parameters.
model_predictions.csv
    Noise-free predictions used as the means for data generation.
manifest.json
    Complete design and parameter record for reproducibility.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from alternative_models import (
    K_CONDITIONS,
    MODEL_NAMES,
    W_CONDITIONS,
    choice_model,
    heuristic_model,
    preference_ratings,
)
from inferred_preference_model import (
    DEFAULT_BOX,
    DEFAULT_KEEP,
    decisions,
    expected_ratings,
    posteriors,
)


DEFAULT_REPLICATIONS = 200
DEFAULT_N_PARTICIPANTS = 40
DEFAULT_RESPONSE_NOISE = 20.0
DEFAULT_PREFERENCE_SD = 10.0
DEFAULT_COMMON_SD = 5.0
DEFAULT_BETA = 10.0
DEFAULT_RHO = (4.0, 2.0)
DEFAULT_GAMMA = 0.5
DEFAULT_PROJECTION = 0.0
DEFAULT_NORM = "sum1"
DEFAULT_SEED = 644
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "simulated_data"


def parse_decision_set(text: str | None, box: tuple[int, int], keep: int):
    """Parse and validate a semicolon-separated decision list."""
    legal = decisions(*box, keep)
    if text is None:
        return legal

    parsed = []
    for token in text.split(";"):
        pieces = token.strip().split(",")
        if len(pieces) != 2:
            raise ValueError(
                f"invalid decision {token!r}; use a semicolon-separated list such as "
                '"5,0;4,1;3,2;2,3;1,4"'
            )
        decision = tuple(int(x.strip()) for x in pieces)
        if decision not in legal:
            raise ValueError(
                f"decision {decision} is not legal for box={box}, keep={keep}; "
                f"legal decisions are {legal}"
            )
        if decision in parsed:
            raise ValueError(f"decision {decision} appears more than once")
        parsed.append(decision)
    if not parsed:
        raise ValueError("at least one decision is required")
    return parsed


def build_prediction_table(
    box: tuple[int, int],
    keep: int,
    decision_set: list[tuple[int, int]],
    beta: float,
    rho: tuple[float, float] | None,
    projection: float,
    norm: str,
    gamma: float,
):
    """Compute each model's noise-free 0-100 ratings for every trial."""
    trials = []
    predictions = {model: [] for model in MODEL_NAMES}

    for K in K_CONDITIONS:
        for W in W_CONDITIONS:
            bayes_posts, all_decisions = posteriors(
                box=box,
                k=keep,
                K=K,
                W=W,
                beta=beta,
                rho=rho,
                projection=projection,
                norm=norm,
            )
            bayes_by_decision = {
                decision: expected_ratings(bayes_posts[i])
                for i, decision in enumerate(all_decisions)
            }

            for decision in decision_set:
                trial_id = len(trials) + 1
                trials.append(
                    {
                        "trial_id": trial_id,
                        "K": K,
                        "W": W,
                        "decision_brownie": decision[0],
                        "decision_cupcake": decision[1],
                    }
                )
                predictions["bayes"].append(bayes_by_decision[decision])
                predictions["heuristic"].append(
                    preference_ratings(
                        heuristic_model(decision, K, W, gamma=gamma, keep=keep)
                    )
                )
                predictions["choice"].append(
                    preference_ratings(choice_model(decision, K, W, keep=keep))
                )

    return trials, {
        model: np.asarray(values, dtype=float)
        for model, values in predictions.items()
    }


def write_predictions(path: Path, trials, predictions):
    columns = [
        "trial_id",
        "K",
        "W",
        "decision_brownie",
        "decision_cupcake",
        "model",
        "mu_brownie",
        "mu_cupcake",
        "mu_diff",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for model in MODEL_NAMES:
            for trial, (mu_b, mu_c) in zip(trials, predictions[model]):
                writer.writerow(
                    {
                        **trial,
                        "model": model,
                        "mu_brownie": f"{mu_b:.6f}",
                        "mu_cupcake": f"{mu_c:.6f}",
                        "mu_diff": f"{mu_b - mu_c:.6f}",
                    }
                )


def simulate_ratings(mu, n_participants, rng, noise_sd, preference_sd, common_sd):
    """Draw brownie and cupcake ratings under the project's response model."""
    shape = (n_participants, len(mu))
    common = rng.normal(0, common_sd, size=(n_participants, 1))
    preference = rng.normal(0, preference_sd, size=(n_participants, 1))
    error_b = rng.normal(0, noise_sd, size=shape)
    error_c = rng.normal(0, noise_sd, size=shape)
    brownie = mu[None, :, 0] + common + preference / 2 + error_b
    cupcake = mu[None, :, 1] + common - preference / 2 + error_c
    return (
        np.rint(brownie).clip(0, 100).astype(int),
        np.rint(cupcake).clip(0, 100).astype(int),
    )


def generate(args):
    box = (args.box_brownie, args.box_cupcake)
    decision_set = parse_decision_set(args.decisions, box, args.keep)
    rho = None if args.no_rho else (args.rho_a, args.rho_b)
    trials, predictions = build_prediction_table(
        box=box,
        keep=args.keep,
        decision_set=decision_set,
        beta=args.beta,
        rho=rho,
        projection=args.projection,
        norm=args.norm,
        gamma=args.gamma,
    )

    output_dir = Path(args.out).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    response_path = output_dir / "simulated_datasets.csv.gz"
    truth_path = output_dir / "dataset_truth.csv"
    prediction_path = output_dir / "model_predictions.csv"
    manifest_path = output_dir / "manifest.json"

    write_predictions(prediction_path, trials, predictions)

    response_columns = [
        "dataset_id",
        "generating_model",
        "dataset_replication",
        "dataset_seed",
        "participant_id",
        "presentation_order",
        "trial_id",
        "K",
        "W",
        "decision_brownie",
        "decision_cupcake",
        "mu_brownie",
        "mu_cupcake",
        "mu_diff",
        "rating_brownie",
        "rating_cupcake",
        "rating_diff",
    ]
    truth_columns = [
        "dataset_id",
        "generating_model",
        "dataset_replication",
        "dataset_seed",
        "n_participants",
        "n_trials",
        "beta",
        "rho_a",
        "rho_b",
        "gamma",
        "projection",
        "norm",
        "response_noise_sd",
        "preference_sd",
        "common_rating_sd",
    ]

    total_datasets = len(MODEL_NAMES) * args.replications
    dataset_counter = 0
    with gzip.open(response_path, "wt", newline="", encoding="utf-8") as response_file, \
            truth_path.open("w", newline="", encoding="utf-8") as truth_file:
        response_writer = csv.DictWriter(response_file, fieldnames=response_columns)
        truth_writer = csv.DictWriter(truth_file, fieldnames=truth_columns)
        response_writer.writeheader()
        truth_writer.writeheader()

        for model_index, model in enumerate(MODEL_NAMES):
            mu = predictions[model]
            for replication in range(1, args.replications + 1):
                dataset_counter += 1
                dataset_id = f"{model}_{replication:04d}"
                dataset_seed = args.seed + model_index * 1_000_000 + replication
                rng = np.random.default_rng(dataset_seed)

                rating_b, rating_c = simulate_ratings(
                    mu, args.n_participants, rng, args.noise,
                    args.preference_sd, args.common_sd,
                )

                truth_writer.writerow(
                    {
                        "dataset_id": dataset_id,
                        "generating_model": model,
                        "dataset_replication": replication,
                        "dataset_seed": dataset_seed,
                        "n_participants": args.n_participants,
                        "n_trials": len(trials),
                        "beta": args.beta,
                        "rho_a": "" if rho is None else rho[0],
                        "rho_b": "" if rho is None else rho[1],
                        "gamma": args.gamma,
                        "projection": args.projection,
                        "norm": args.norm,
                        "response_noise_sd": args.noise,
                        "preference_sd": args.preference_sd,
                        "common_rating_sd": args.common_sd,
                    }
                )

                for participant_index in range(args.n_participants):
                    order = rng.permutation(len(trials))
                    for presentation_order, trial_index in enumerate(order, start=1):
                        trial = trials[trial_index]
                        mu_b, mu_c = mu[trial_index]
                        rb = rating_b[participant_index, trial_index]
                        rc = rating_c[participant_index, trial_index]
                        response_writer.writerow(
                            {
                                "dataset_id": dataset_id,
                                "generating_model": model,
                                "dataset_replication": replication,
                                "dataset_seed": dataset_seed,
                                "participant_id": participant_index + 1,
                                "presentation_order": presentation_order,
                                **trial,
                                "mu_brownie": f"{mu_b:.6f}",
                                "mu_cupcake": f"{mu_c:.6f}",
                                "mu_diff": f"{mu_b - mu_c:.6f}",
                                "rating_brownie": rb,
                                "rating_cupcake": rc,
                                "rating_diff": rb - rc,
                            }
                        )

                if dataset_counter % 25 == 0 or dataset_counter == total_datasets:
                    print(f"Generated {dataset_counter}/{total_datasets} datasets")

    manifest = {
        "box": {"brownie": box[0], "cupcake": box[1]},
        "items_kept": args.keep,
        "decisions": [list(d) for d in decision_set],
        "n_K_conditions": len(K_CONDITIONS),
        "n_W_conditions": len(W_CONDITIONS),
        "n_trials_per_participant": len(trials),
        "models": list(MODEL_NAMES),
        "taste_space": "r_brownie + r_cupcake = 1",
        "replications_per_model": args.replications,
        "total_datasets": total_datasets,
        "n_participants_per_dataset": args.n_participants,
        "parameters": {
            "beta": args.beta,
            "rho": rho,
            "gamma": args.gamma,
            "projection": args.projection,
            "norm": args.norm,
            "response_noise_sd": args.noise,
            "preference_sd": args.preference_sd,
            "common_rating_sd": args.common_sd,
        },
        "base_seed": args.seed,
        "primary_outcome": "rating_diff = rating_brownie - rating_cupcake",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote outputs to {output_dir}")
    print(
        f"Design: {len(K_CONDITIONS)} K x {len(W_CONDITIONS)} W x "
        f"{len(decision_set)} decisions = {len(trials)} trials"
    )
    print(
        f"Datasets: {args.replications} per model x {len(MODEL_NAMES)} models "
        f"= {total_datasets} total"
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=DEFAULT_REPLICATIONS)
    parser.add_argument("--n-participants", type=int, default=DEFAULT_N_PARTICIPANTS)
    parser.add_argument("--noise", type=float, default=DEFAULT_RESPONSE_NOISE)
    parser.add_argument("--preference-sd", type=float, default=DEFAULT_PREFERENCE_SD)
    parser.add_argument("--common-sd", type=float, default=DEFAULT_COMMON_SD)
    parser.add_argument("--box-brownie", type=int, default=DEFAULT_BOX[0])
    parser.add_argument("--box-cupcake", type=int, default=DEFAULT_BOX[1])
    parser.add_argument("--keep", type=int, default=DEFAULT_KEEP)
    parser.add_argument(
        "--decisions",
        default=None,
        help='explicit semicolon-separated decisions, e.g. "5,0;4,1;3,2;2,3;1,4"',
    )
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--rho-a", type=float, default=DEFAULT_RHO[0])
    parser.add_argument("--rho-b", type=float, default=DEFAULT_RHO[1])
    parser.add_argument("--no-rho", action="store_true")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--projection", type=float, default=DEFAULT_PROJECTION)
    parser.add_argument("--norm", choices=("sum1", "fixA"), default=DEFAULT_NORM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def validate_args(args):
    if args.replications < 1:
        raise ValueError("--replications must be at least 1")
    if args.n_participants < 1:
        raise ValueError("--n-participants must be at least 1")
    if min(args.box_brownie, args.box_cupcake, args.keep) < 1:
        raise ValueError("box counts and keep must be positive")
    if args.keep >= args.box_brownie + args.box_cupcake:
        raise ValueError("keep must be smaller than the total number of items")
    if min(args.noise, args.preference_sd, args.common_sd) < 0:
        raise ValueError("noise standard deviations cannot be negative")
    if args.beta <= 0:
        raise ValueError("beta must be positive")
    if not args.no_rho and min(args.rho_a, args.rho_b) <= 0:
        raise ValueError("rho Beta parameters must be positive")


if __name__ == "__main__":
    parsed_args = build_parser().parse_args()
    validate_args(parsed_args)
    generate(parsed_args)
