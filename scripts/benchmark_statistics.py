
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("results")
N_RESAMPLES = 10000
SEED = 42

rng = np.random.default_rng(SEED)

METRICS = {
    "psnr": 1,
    "ssim": 1,
    "fp32_high_spectral_error": -1,
    "fp32_cldice": 1,
    "fp32_endpoint_error": -1,
    "fp32_component_error": -1,
    "gt_cldice": 1,
    "gt_high_spectral_error": -1,
    "gt_endpoint_error": -1,
    "gt_component_error": -1,
}

BUDGETS = [4.01, 4.10, 4.25, 4.50, 5.00]

raw = pd.read_csv(
    RESULTS / "mpq_unique_benchmark.csv"
)

mapping = pd.read_csv(
    RESULTS / "mpq_allocation_mapping.csv"
)

KEYS = ["image_id", "signal_level"]

assert not raw.duplicated(
    ["signature"] + KEYS
).any(), "Duplicate benchmark records"

assert mapping["allocation_id"].is_unique

records = []
skipped = []


def get_allocation(method, budget=None):

    rows = mapping[mapping["method"] == method]

    if budget is not None:
        rows = rows[
            np.isclose(rows["target_budget"], budget)
        ]

    assert len(rows) == 1, (method, budget)

    return rows.iloc[0]


def get_predictions(signature):

    return raw[
        raw["signature"] == signature
    ].set_index(KEYS)[list(METRICS)].sort_index()


def paired_statistics(differences):

    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]

    n = len(d)

    if n < 2:
        raise ValueError("Insufficient image clusters")

    observed = d.mean()

    indices = rng.integers(
        0, n, size=(N_RESAMPLES, n)
    )

    boot = d[indices].mean(axis=1)

    ci_low, ci_high = np.percentile(
        boot, [2.5, 97.5]
    )

    signs = rng.choice(
        [-1, 1], size=(N_RESAMPLES, n)
    )

    perm = (signs * d).mean(axis=1)

    p = (
        np.sum(
            np.abs(perm) >= abs(observed) - 1e-15
        ) + 1
    ) / (N_RESAMPLES + 1)

    sd = d.std(ddof=1)

    effect = observed / sd if sd > 0 else np.nan

    return {
        "n_clusters": n,
        "mean_improvement": observed,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value": p,
        "cohen_dz": effect,
        "positive_cluster_fraction": np.mean(d > 0),
    }


def compare(a, b, budget, label, metadata):

    assert a.index.equals(b.index), (
        "Mismatched evaluation samples"
    )

    for metric, direction in METRICS.items():

        paired = pd.concat(
            [
                a[metric].rename("a"),
                b[metric].rename("b"),
            ],
            axis=1,
        ).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        # Retain complete signal-level clusters.
        expected_levels = a.index.get_level_values(
            "signal_level"
        ).nunique()

        counts = paired.groupby(
            level="image_id"
        ).size()

        valid_ids = counts[
            counts == expected_levels
        ].index

        paired = paired[
            paired.index.get_level_values(
                "image_id"
            ).isin(valid_ids)
        ]

        delta = direction * (
            paired["a"] - paired["b"]
        )

        clustered = delta.groupby(
            level="image_id"
        ).mean()

        stats = paired_statistics(clustered)

        records.append({
            "target_budget": budget,
            "comparison": label,
            "metric": metric,
            "osg_mean": paired["a"].mean(),
            "baseline_mean": paired["b"].mean(),
            "n_pairs": len(paired),
            **metadata,
            **stats,
        })


def compare_allocations(a, b, budget):

    label = f"OSG-MPQ vs {b['method']}"

    if a["signature"] == b["signature"]:

        skipped.append({
            "target_budget": budget,
            "comparison": label,
            "reason": "Identical allocation signature",
        })

        return

    compare(
        get_predictions(a["signature"]),
        get_predictions(b["signature"]),
        budget,
        label,
        {
            "osg_bits": a["average_bits"],
            "baseline_bits": b["average_bits"],
            "storage_matched": (
                a["total_bits"] == b["total_bits"]
            ),
        },
    )


for budget in BUDGETS:

    print(f"Evaluating budget {budget:.2f}")

    osg = get_allocation("OSG-MPQ", budget)

    for method in [
        "Uniform-INT4",
        "Uniform-INT8",
        "FP32",
    ]:

        compare_allocations(
            osg,
            get_allocation(method),
            budget,
        )

    for method in [
        "PSNR-MPQ",
        "Frequency-MPQ",
        "Topology-MPQ",
    ]:

        compare_allocations(
            osg,
            get_allocation(method, budget),
            budget,
        )

    random_rows = mapping[
        (mapping["method"] == "Random-MPQ")
        & np.isclose(
            mapping["target_budget"], budget
        )
    ]

    if not random_rows.empty:

        random_predictions = []

        for _, row in random_rows.iterrows():

            pred = get_predictions(row["signature"])

            assert pred.index.equals(
                get_predictions(osg["signature"]).index
            )

            random_predictions.append(pred)

        # Average over sampled random trials.
        # Repeated signatures retain their trial frequency.
        random_stack = pd.concat(
            random_predictions,
            keys=range(len(random_predictions)),
            names=["random_trial"],
        )

        grouped = random_stack.groupby(level=KEYS)

        random_mean = grouped.mean()

        # Require every random trial to have a valid
        # observation for each metric.
        random_mean = random_mean.where(
            grouped.count() == len(random_predictions)
        )

        compare(
            get_predictions(osg["signature"]),
            random_mean,
            budget,
            "OSG-MPQ vs Random-MPQ mean",
            {
                "osg_bits": osg["average_bits"],
                "baseline_bits": (
                    random_rows["average_bits"].mean()
                ),
                "storage_matched": bool(
                    (
                        random_rows["total_bits"]
                        == osg["total_bits"]
                    ).all()
                ),
                "random_trials": len(random_rows),
                "random_unique_signatures": (
                    random_rows["signature"].nunique()
                ),
            },
        )


def holm_adjust(p_values):

    p = np.asarray(p_values, dtype=float)

    order = np.argsort(p)

    adjusted_sorted = np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(p)))
    )

    adjusted = np.empty_like(p)

    adjusted[order] = np.minimum(
        adjusted_sorted, 1.0
    )

    return adjusted


stats = pd.DataFrame(records)

stats["p_holm"] = holm_adjust(
    stats["p_value"].to_numpy()
)

stats["significant"] = stats["p_holm"] < 0.05

stats["interpretation"] = np.select(
    [
        stats["significant"]
        & (stats["mean_improvement"] > 0),

        stats["significant"]
        & (stats["mean_improvement"] < 0),
    ],
    [
        "OSG better",
        "OSG worse",
    ],
    default="Not significant",
)

stats.to_csv(
    RESULTS / "mpq_statistics.csv",
    index=False,
)

pd.DataFrame(skipped).to_csv(
    RESULTS / "mpq_statistics_skipped.csv",
    index=False,
)

primary = stats[
    (stats["comparison"] == "OSG-MPQ vs PSNR-MPQ")
    & stats["storage_matched"]
].copy()

primary.to_csv(
    RESULTS / "mpq_statistics_primary.csv",
    index=False,
)

print("\n" + "=" * 80)
print("STORAGE-MATCHED OSG VS PSNR")
print("=" * 80)

columns = [
    "target_budget",
    "metric",
    "n_clusters",
    "mean_improvement",
    "ci95_low",
    "ci95_high",
    "p_value",
    "p_holm",
    "cohen_dz",
    "interpretation",
]

print(
    primary[columns]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 80)
print("STATISTICAL VALIDATION COMPLETE")
print("=" * 80)

print("Total statistical tests:", len(stats))
print("Skipped identical comparisons:", len(skipped))

print("\nSaved files:")
print("results/mpq_statistics.csv")
print("results/mpq_statistics_skipped.csv")
print("results/mpq_statistics_primary.csv")
