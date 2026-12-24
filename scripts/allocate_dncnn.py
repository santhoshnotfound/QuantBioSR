import sys
import json
import itertools

from pathlib import Path
from decimal import Decimal

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.dncnn import ResidualDnCNN
from models.mixed_precision import calculate_weight_cost


RESULTS = ROOT / "results" / "dncnn"

RANKING_FILE = RESULTS / "layer_sensitivity_ranking.csv"

BUDGETS = [
    4.01,
    4.10,
    4.25,
    4.50,
    5.00
]

SEED = 42
RANDOM_TRIALS = 10


def enumerate_allocations(weight_counts):

    n = len(weight_counts)

    masks = np.array(
        list(itertools.product([0, 1], repeat=n)),
        dtype=np.int64
    )

    additional_costs = masks @ (4 * weight_counts)

    return masks, additional_costs


def select_optimal(
    masks,
    costs,
    scores,
    budget
):

    feasible = np.flatnonzero(costs <= budget)

    benefits = masks[feasible] @ scores

    # Maximize benefit, then minimize weight cost.
    order = np.lexsort((
        costs[feasible],
        -benefits
    ))

    return feasible[order[0]]


def build_allocation(layers, mask):

    return {
        layer: int(8 if selected else 4)
        for layer, selected in zip(layers, mask)
    }


def main():

    RESULTS.mkdir(exist_ok=True)

    ranking = pd.read_csv(RANKING_FILE)

    required = {
        "layer",
        "weight_count",
        "osg_score",
        "frequency_score",
        "topology_score",
        "reconstruction_score"
    }

    if not required.issubset(ranking.columns):
        raise ValueError("Missing ranking columns.")

    if ranking["layer"].duplicated().any():
        raise ValueError("Duplicate layer names.")

    layers = ranking["layer"].tolist()

    weight_counts = ranking[
        "weight_count"
    ].to_numpy(dtype=np.int64)

    total_weights = int(weight_counts.sum())

    model = ResidualDnCNN()

    import torch.nn as nn

    actual_counts = {
        name: module.weight.numel()
        for name, module in model.named_modules()
        if isinstance(
            module,
            (nn.Conv2d, nn.ConvTranspose2d)
        )
    }

    csv_counts = dict(zip(layers, weight_counts))

    if actual_counts != csv_counts:
        raise ValueError("Ranking and model do not match.")

    objectives = {
        "OSG-MPQ": ranking[
            "osg_score"
        ].to_numpy(),

        "PSNR-MPQ": ranking[
            "reconstruction_score"
        ].to_numpy(),

        "Frequency-MPQ": ranking[
            "frequency_score"
        ].to_numpy(),

        "Topology-MPQ": ranking[
            "topology_score"
        ].to_numpy()
    }

    for name, scores in objectives.items():

        if not np.isfinite(scores).all():
            raise ValueError(
                f"Invalid scores for {name}"
            )

    masks, costs = enumerate_allocations(
        weight_counts
    )

    rng = np.random.default_rng(SEED)

    records = []
    allocation_store = {}

    def save_allocation(
        method,
        target_budget,
        allocation,
        trial=0
    ):

        stats = calculate_weight_cost(
            model,
            allocation
        )

        protected = [
            name
            for name, bits in allocation.items()
            if bits == 8
        ]

        key = (
            f"{method}_"
            f"{target_budget:.2f}_"
            f"{trial}"
        )

        allocation_store[key] = {
            "method": method,
            "target_budget": target_budget,
            "trial": trial,
            "allocation": allocation,
            **stats
        }

        records.append({
            "allocation_id": key,
            "method": method,
            "target_budget": target_budget,
            "trial": trial,
            "protected_layers": len(protected),
            "protected_layer_names": ";".join(protected),
            **stats
        })

    print("=" * 65)
    print("QUANTBIOSR: MIXED-PRECISION ALLOCATION")
    print("=" * 65)

    print("Convolution layers:", len(layers))
    print("Total convolution weights:", total_weights)
    print("Candidate allocations:", len(masks))

    # Uniform precision baselines.

    for bits in (32, 8, 4):

        method = {
            32: "FP32",
            8: "Uniform-INT8",
            4: "Uniform-INT4"
        }[bits]

        save_allocation(
            method,
            float(bits),
            {layer: bits for layer in layers}
        )

    for target in BUDGETS:

        budget = int(
            (Decimal(str(target)) - Decimal(4))
            * total_weights
        )

        print("\n" + "=" * 65)
        print(f"TARGET BUDGET: {target:.2f} bits")
        print("Additional bit allowance:", budget)
        print("=" * 65)

        osg_index = select_optimal(
            masks,
            costs,
            objectives["OSG-MPQ"],
            budget
        )

        # Match comparison methods to the actual
        # weight cost achieved by OSG-MPQ.

        matched_budget = int(costs[osg_index])

        for method, scores in objectives.items():

            index = select_optimal(
                masks,
                costs,
                scores,
                matched_budget
            )

            allocation = build_allocation(
                layers,
                masks[index]
            )

            save_allocation(
                method,
                target,
                allocation
            )

            stats = calculate_weight_cost(
                model,
                allocation
            )

            protected = [
                name
                for name, bits in allocation.items()
                if bits == 8
            ]

            print(f"\n{method}")

            print(
                "Average bits:",
                round(stats["average_bits"], 6)
            )

            print(
                "Weight size:",
                round(stats["weight_kib"], 4),
                "KiB"
            )

            print(
                "Compression:",
                round(stats["compression_ratio"], 4),
                "x"
            )

            print("INT8 protected:", protected)

        # Random allocations with the closest
        # feasible cost to the OSG allocation.

        feasible = np.flatnonzero(
            costs <= matched_budget
        )

        gaps = matched_budget - costs[feasible]

        # Select randomly among the closest-cost
        # feasible allocations, without replacement.

        shuffled = rng.permutation(len(feasible))

        ordered = shuffled[
            np.argsort(
                gaps[shuffled],
                kind="stable"
            )
        ]

        chosen = feasible[
            ordered[:RANDOM_TRIALS]
        ]

        for trial, index in enumerate(chosen):

            allocation = build_allocation(
                layers,
                masks[index]
            )

            save_allocation(
                "Random-MPQ",
                target,
                allocation,
                trial=trial
            )

    summary = pd.DataFrame(records)

    summary.to_csv(
        RESULTS / "mpq_allocations.csv",
        index=False
    )

    with open(
        RESULTS / "mpq_allocations.json",
        "w"
    ) as file:

        json.dump(
            allocation_store,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("ALLOCATION COMPLETE")
    print("=" * 65)

    print("Total configurations:", len(summary))

    print("\nOSG-MPQ summary:")

    columns = [
        "target_budget",
        "average_bits",
        "weight_kib",
        "compression_ratio",
        "protected_layers",
        "protected_layer_names"
    ]

    print(
        summary[
            summary["method"] == "OSG-MPQ"
        ][columns].to_string(index=False)
    )

    print("\nSaved files:")
    print("results/dncnn/mpq_allocations.csv")
    print("results/dncnn/mpq_allocations.json")


if __name__ == "__main__":
    main()