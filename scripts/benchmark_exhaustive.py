
from pathlib import Path
from itertools import product

import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

BUDGETS = [
    4.01,
    4.10,
    4.25,
    4.50,
    5.00,
]

TOP_K = 5
EPS = 1e-12

OBJECTIVES = {
    "OSG": "predicted_osg",
    "PSNR": "predicted_psnr",
    "Frequency": "predicted_frequency",
    "Topology": "predicted_topology",
}


# ============================================================
# LOAD LAYER SENSITIVITY
# ============================================================

ranking = pd.read_csv(
    RESULTS / "layer_sensitivity_ranking.csv"
)

ranking = ranking.sort_values(
    "layer"
).reset_index(drop=True)

required_columns = [
    "layer",
    "weight_count",
    "frequency_score",
    "topology_score",
    "reconstruction_score",
    "osg_score",
]

assert set(required_columns).issubset(
    ranking.columns
)

assert ranking["layer"].is_unique

layers = ranking["layer"].tolist()

weights = ranking["weight_count"].to_numpy(
    dtype=np.int64
)

total_weights = int(weights.sum())

frequency_scores = ranking[
    "frequency_score"
].to_numpy(dtype=float)

topology_scores = ranking[
    "topology_score"
].to_numpy(dtype=float)

psnr_scores = ranking[
    "reconstruction_score"
].to_numpy(dtype=float)

osg_scores = ranking[
    "osg_score"
].to_numpy(dtype=float)

assert np.isfinite(
    ranking[required_columns[2:]].to_numpy()
).all()

n_layers = len(layers)

assert n_layers == 13
assert total_weights == 465216

print("=" * 80)
print("QUANTBIOSR EXHAUSTIVE ALLOCATION SEARCH")
print("=" * 80)

print("Quantizable layers:", n_layers)
print("Quantizable weights:", total_weights)
print("Possible allocations:", 2 ** n_layers)


# ============================================================
# ALLOCATION SIGNATURE
# ============================================================

def make_signature(allocation):

    canonical = json.dumps(
        allocation,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()[:20]


# ============================================================
# ENUMERATE ALL POSSIBLE ALLOCATIONS
# ============================================================

records = []
allocation_lookup = {}

for mask in product(
    [0, 1],
    repeat=n_layers,
):

    protected = np.asarray(
        mask,
        dtype=np.int64,
    )

    bits = 4 + 4 * protected

    total_bits = int(
        np.dot(weights, bits)
    )

    average_bits = (
        total_bits / total_weights
    )

    weight_kib = (
        total_bits / 8 / 1024
    )

    compression_ratio = (
        32 / average_bits
    )

    allocation = {
        layer: int(bit)
        for layer, bit in zip(layers, bits)
    }

    signature = make_signature(
        allocation
    )

    protected_names = [
        layer
        for layer, flag in zip(
            layers,
            protected,
        )
        if flag
    ]

    allocation_lookup[signature] = (
        allocation
    )

    records.append({
        "signature": signature,

        "protected_layers": int(
            protected.sum()
        ),

        "protected_layer_names": ";".join(
            protected_names
        ),

        "total_weights": total_weights,

        "total_bits": total_bits,

        "average_bits": average_bits,

        "weight_kib": weight_kib,

        "compression_ratio": compression_ratio,

        "predicted_frequency": float(
            np.dot(
                protected,
                frequency_scores,
            )
        ),

        "predicted_topology": float(
            np.dot(
                protected,
                topology_scores,
            )
        ),

        "predicted_psnr": float(
            np.dot(
                protected,
                psnr_scores,
            )
        ),

        "predicted_osg": float(
            np.dot(
                protected,
                osg_scores,
            )
        ),
    })


all_allocations = pd.DataFrame(records)

assert len(all_allocations) == 8192
assert all_allocations["signature"].is_unique

all_allocations.to_csv(
    RESULTS / "exhaustive_all_allocations.csv",
    index=False,
)

print(
    "\nEnumerated allocations:",
    len(all_allocations),
)


# ============================================================
# LOAD EXISTING GREEDY ALLOCATIONS
# ============================================================

with open(
    RESULTS / "mpq_allocations.json",
    "r",
) as file:

    existing_allocations = json.load(file)


# ============================================================
# CANDIDATE MANAGEMENT
# ============================================================

candidate_records = []
candidate_json = {}

candidate_mapping = []


def register_candidate(
    row,
    method,
    budget,
    rank,
):

    signature = row["signature"]

    allocation_id = (
        f"{method}_{budget:.2f}_{rank}"
    )

    allocation = allocation_lookup[
        signature
    ]

    metadata = {
        "allocation_id": allocation_id,
        "method": method,
        "target_budget": float(budget),
        "trial": int(rank),
        "signature": signature,
        "allocation": allocation,
        "total_weights": total_weights,
        "total_bits": int(row["total_bits"]),
        "average_bits": float(
            row["average_bits"]
        ),
        "weight_kib": float(
            row["weight_kib"]
        ),
        "compression_ratio": float(
            row["compression_ratio"]
        ),
    }

    candidate_json[allocation_id] = (
        metadata
    )

    candidate_mapping.append({
        key: value
        for key, value in metadata.items()
        if key != "allocation"
    })

    candidate_records.append({
        **row.to_dict(),
        "allocation_id": allocation_id,
        "method": method,
        "target_budget": budget,
        "rank": rank,
    })


# ============================================================
# EXACT OBJECTIVE OPTIMIZATION
# ============================================================

budget_records = []

for budget in BUDGETS:

    print("\n" + "=" * 80)
    print(f"TARGET BUDGET: {budget:.2f}")
    print("=" * 80)

    feasible = all_allocations[
        all_allocations["average_bits"]
        <= budget + EPS
    ].copy()

    print(
        "Feasible allocations:",
        len(feasible),
    )

    budget_records.append({
        "target_budget": budget,
        "feasible_allocations": len(feasible),
    })

    for objective, column in OBJECTIVES.items():

        ordered = feasible.sort_values(
            [
                column,
                "total_bits",
                "signature",
            ],
            ascending=[
                False,
                True,
                True,
            ],
        )

        best = ordered.iloc[0]

        print(
            f"\n{objective} optimum"
        )

        print(
            "Actual average bits:",
            round(
                best["average_bits"],
                6,
            ),
        )

        print(
            "Predicted objective:",
            round(best[column], 6),
        )

        print(
            "Protected layers:",
            best["protected_layer_names"],
        )

        for rank, (_, row) in enumerate(
            ordered.head(TOP_K).iterrows()
        ):

            register_candidate(
                row,
                f"Exact-{objective}",
                budget,
                rank,
            )

    # --------------------------------------------------------
    # Include original greedy allocations
    # --------------------------------------------------------

    for allocation_id, item in (
        existing_allocations.items()
    ):

        if not np.isclose(
            item["target_budget"],
            budget,
        ):

            continue

        if item["method"] not in [
            "OSG-MPQ",
            "PSNR-MPQ",
            "Frequency-MPQ",
            "Topology-MPQ",
        ]:

            continue

        signature = make_signature(
            item["allocation"]
        )

        rows = all_allocations[
            all_allocations["signature"]
            == signature
        ]

        assert len(rows) == 1

        row = rows.iloc[0]

        assert (
            row["average_bits"]
            <= budget + EPS
        )

        register_candidate(
            row,
            f"Greedy-{item['method']}",
            budget,
            0,
        )


# ============================================================
# PREDICTED PARETO FRONTIER
# ============================================================

def pareto_frontier(frame):

    values = frame[[
        "average_bits",
        "predicted_frequency",
        "predicted_topology",
        "predicted_psnr",
    ]].to_numpy(dtype=float, copy=True)

    # Convert all objectives to minimization.
    values[:, 1:] *= -1

    keep = np.ones(
        len(values),
        dtype=bool,
    )

    for i in range(len(values)):

        if not keep[i]:
            continue

        active = np.flatnonzero(keep)

        current = values[i]

        others = values[active]

        dominates_current = (
            np.all(
                others <= current + EPS,
                axis=1,
            )
            & np.any(
                others < current - EPS,
                axis=1,
            )
        )

        if dominates_current.any():

            keep[i] = False
            continue

        dominated = (
            np.all(
                current <= others + EPS,
                axis=1,
            )
            & np.any(
                current < others - EPS,
                axis=1,
            )
        )

        keep[active[dominated]] = False

    return frame.loc[keep].copy()


pareto = pareto_frontier(
    all_allocations[
        all_allocations["average_bits"]
        <= max(BUDGETS) + EPS
    ].reset_index(drop=True)
)

pareto = pareto.sort_values(
    "average_bits"
)

pareto.to_csv(
    RESULTS / "exhaustive_predicted_pareto.csv",
    index=False,
)


# ============================================================
# GREEDY VS EXACT COMPARISON
# ============================================================

comparison_records = []

for budget in BUDGETS:

    for objective, column in OBJECTIVES.items():

        greedy_method = (
            f"{objective}-MPQ"
        )

        greedy_items = [
            item
            for item in existing_allocations.values()
            if item["method"] == greedy_method
            and np.isclose(
                item["target_budget"],
                budget,
            )
        ]

        if not greedy_items:
            continue

        greedy_signature = make_signature(
            greedy_items[0]["allocation"]
        )

        greedy = all_allocations[
            all_allocations["signature"]
            == greedy_signature
        ].iloc[0]

        feasible = all_allocations[
            all_allocations["average_bits"]
            <= budget + EPS
        ]

        exact = feasible.sort_values(
            [column, "total_bits", "signature"],
            ascending=[False, True, True],
        ).iloc[0]

        greedy_score = float(
            greedy[column]
        )

        exact_score = float(
            exact[column]
        )

        optimality_gap = (
            100
            * (exact_score - greedy_score)
            / max(abs(exact_score), EPS)
        )

        comparison_records.append({
            "target_budget": budget,
            "objective": objective,
            "greedy_bits": greedy["average_bits"],
            "exact_bits": exact["average_bits"],
            "greedy_score": greedy_score,
            "exact_score": exact_score,
            "optimality_gap_pct": optimality_gap,
            "identical_allocation": (
                greedy_signature
                == exact["signature"]
            ),
            "greedy_signature": greedy_signature,
            "exact_signature": exact["signature"],
            "greedy_layers": (
                greedy["protected_layer_names"]
            ),
            "exact_layers": (
                exact["protected_layer_names"]
            ),
        })


# ============================================================
# DEDUPLICATE CANDIDATES
# ============================================================

candidates = pd.DataFrame(
    candidate_records
)

mapping = pd.DataFrame(
    candidate_mapping
)

unique_candidates = candidates.drop_duplicates(
    subset=["signature"]
).copy()

unique_json = {}

for _, row in unique_candidates.iterrows():

    allocation_id = row["allocation_id"]

    unique_json[allocation_id] = (
        candidate_json[allocation_id]
    )


# ============================================================
# SAVE RESULTS
# ============================================================

candidates.to_csv(
    RESULTS / "exhaustive_candidates.csv",
    index=False,
)

unique_candidates.to_csv(
    RESULTS / "exhaustive_unique_candidates.csv",
    index=False,
)

mapping.to_csv(
    RESULTS / "exhaustive_candidate_mapping.csv",
    index=False,
)

pd.DataFrame(budget_records).to_csv(
    RESULTS / "exhaustive_budget_summary.csv",
    index=False,
)

comparison = pd.DataFrame(
    comparison_records
)

comparison.to_csv(
    RESULTS / "exhaustive_greedy_comparison.csv",
    index=False,
)

with open(
    RESULTS / "exhaustive_allocations.json",
    "w",
) as file:

    json.dump(
        candidate_json,
        file,
        indent=2,
    )

with open(
    RESULTS / "exhaustive_unique_allocations.json",
    "w",
) as file:

    json.dump(
        unique_json,
        file,
        indent=2,
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("GREEDY VS EXACT OPTIMIZATION")
print("=" * 80)

print(
    comparison[[
        "target_budget",
        "objective",
        "greedy_bits",
        "exact_bits",
        "greedy_score",
        "exact_score",
        "optimality_gap_pct",
        "identical_allocation",
    ]].round(6).to_string(index=False)
)

print("\n" + "=" * 80)
print("EXACT OBJECTIVE SIGNATURES")
print("=" * 80)

best_candidates = candidates[
    candidates["method"].str.startswith("Exact-")
    & (candidates["rank"] == 0)
]

print(
    best_candidates.pivot(
        index="target_budget",
        columns="method",
        values="signature",
    ).to_string()
)

print("\n" + "=" * 80)
print("EXHAUSTIVE SEARCH COMPLETE")
print("=" * 80)

print(
    "Total enumerated allocations:",
    len(all_allocations),
)

print(
    "Predicted Pareto allocations:",
    len(pareto),
)

print(
    "Total shortlisted candidates:",
    len(candidates),
)

print(
    "Unique shortlisted candidates:",
    len(unique_candidates),
)

print(
    "Redundant candidate evaluations avoided:",
    len(candidates) - len(unique_candidates),
)

print("\nSaved files:")

for filename in [
    "exhaustive_all_allocations.csv",
    "exhaustive_candidates.csv",
    "exhaustive_unique_candidates.csv",
    "exhaustive_candidate_mapping.csv",
    "exhaustive_budget_summary.csv",
    "exhaustive_greedy_comparison.csv",
    "exhaustive_predicted_pareto.csv",
    "exhaustive_allocations.json",
    "exhaustive_unique_allocations.json",
]:

    print(f"results/{filename}")
