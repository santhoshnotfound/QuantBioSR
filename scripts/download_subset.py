from pathlib import Path
import random
import subprocess

ROOT = Path("data/biosr").resolve()
MANIFEST = Path("data/dataset_manifest.txt")

PREFIX = "BioSR/Microtubules"

rng = random.Random(42)

files = set(
    MANIFEST.read_text().splitlines()
)


def get_pairs(split):

    gt_prefix = f"{PREFIX}/{split}_gt/"
    wf_prefix = f"{PREFIX}/{split}_wf/"

    pairs = []

    for gt in sorted(files):

        if not gt.startswith(gt_prefix):
            continue

        if not gt.endswith(".tif"):
            continue

        name = gt[len(gt_prefix):]
        wf = wf_prefix + name

        if wf in files:
            pairs.append((wf, gt))

    return pairs


training = get_pairs("training")
validation = get_pairs("validate")

print("Available training pairs:", len(training))
print("Available validation pairs:", len(validation))

assert len(training) >= 6256
assert len(validation) >= 500

selected = rng.sample(training, 6256)

train_pairs = selected[:6000]
calibration_pairs = selected[6000:]

val_pairs = rng.sample(validation, 500)

paths = [
    f"/{PREFIX}/test_gt/",
    f"/{PREFIX}/test_wf/"
]

for wf, gt in (
    train_pairs + calibration_pairs + val_pairs
):
    paths.extend([f"/{wf}", f"/{gt}"])

# Save the exact experimental splits.
for name, pairs in [
    ("train", train_pairs),
    ("calibration", calibration_pairs),
    ("validation", val_pairs)
]:
    output = Path(f"data/{name}_pairs.csv")

    output.write_text(
        "wf,gt\n" +
        "\n".join(
            f"{wf},{gt}" for wf, gt in pairs
        )
    )

print("Downloading selected files...")

subprocess.run(
    [
        "git", "sparse-checkout", "set",
        "--no-cone", "--stdin"
    ],
    input="\n".join(paths) + "\n",
    text=True,
    cwd=ROOT,
    check=True
)

print("Download complete.")