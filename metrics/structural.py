
import numpy as np

from scipy.ndimage import (
    convolve,
    distance_transform_edt,
    label
)

from skimage.filters import threshold_otsu
from skimage.morphology import (
    skeletonize,
    remove_small_objects
)


EPS = 1e-12

TOLERANCE = 2.0
MIN_OBJECT_SIZE = 5


def get_threshold(image):

    image = np.asarray(image, dtype=np.float32)

    if image.max() == image.min():
        return float(image.max())

    return float(threshold_otsu(image))


def create_mask(image, threshold):

    mask = image > threshold

    mask = remove_small_objects(
        mask,
        min_size=MIN_OBJECT_SIZE,
        connectivity=2
    )

    return mask


def count_endpoints(skeleton):

    kernel = np.ones((3, 3), dtype=np.int32)

    kernel[1, 1] = 0

    neighbours = convolve(
        skeleton.astype(np.int32),
        kernel,
        mode="constant",
        cval=0
    )

    endpoints = skeleton & (neighbours == 1)

    return int(endpoints.sum())


def count_components(skeleton):

    _, count = label(
        skeleton,
        structure=np.ones((3, 3))
    )

    return int(count)


def safe_ratio(numerator, denominator):

    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


def structural_metrics(
    reference,
    prediction,
    tolerance=TOLERANCE
):

    reference = np.asarray(
        reference,
        dtype=np.float32
    )

    prediction = np.asarray(
        prediction,
        dtype=np.float32
    )

    assert reference.shape == prediction.shape

    # Use the same reference-derived threshold
    # for both images.

    threshold = get_threshold(reference)

    ref_mask = create_mask(
        reference,
        threshold
    )

    pred_mask = create_mask(
        prediction,
        threshold
    )

    ref_skeleton = skeletonize(ref_mask)
    pred_skeleton = skeletonize(pred_mask)

    ref_length = int(ref_skeleton.sum())
    pred_length = int(pred_skeleton.sum())

    # --------------------------------------
    # 1. DICE SCORE
    # --------------------------------------

    intersection = np.logical_and(
        ref_mask,
        pred_mask
    ).sum()

    dice = safe_ratio(
        2 * intersection,
        ref_mask.sum() + pred_mask.sum()
    )

    # --------------------------------------
    # 2. TOLERANT SKELETON MATCHING
    # --------------------------------------

    if ref_length > 0 and pred_length > 0:

        distance_to_reference = (
            distance_transform_edt(
                ~ref_skeleton
            )
        )

        distance_to_prediction = (
            distance_transform_edt(
                ~pred_skeleton
            )
        )

        precision = float(
            np.mean(
                distance_to_reference[
                    pred_skeleton
                ] <= tolerance
            )
        )

        recall = float(
            np.mean(
                distance_to_prediction[
                    ref_skeleton
                ] <= tolerance
            )
        )

        skeleton_f1 = (
            2 * precision * recall
            / (precision + recall + EPS)
        )

    elif ref_length > 0:

        precision = 0.0
        recall = 0.0
        skeleton_f1 = 0.0

    elif pred_length > 0:

        precision = 0.0
        recall = 0.0
        skeleton_f1 = 0.0

    else:

        precision = np.nan
        recall = np.nan
        skeleton_f1 = np.nan

    # --------------------------------------
    # 3. SKELETON LENGTH
    # --------------------------------------

    length_ratio = safe_ratio(
        pred_length,
        ref_length
    )

    # --------------------------------------
    # 4. ENDPOINTS AND CONNECTIVITY
    # --------------------------------------

    ref_endpoints = count_endpoints(
        ref_skeleton
    )

    pred_endpoints = count_endpoints(
        pred_skeleton
    )

    ref_components = count_components(
        ref_skeleton
    )

    pred_components = count_components(
        pred_skeleton
    )

    # --------------------------------------
    # 5. CLDICE
    # --------------------------------------

    if ref_length > 0 and pred_length > 0:

        topology_precision = (
            np.logical_and(
                pred_skeleton,
                ref_mask
            ).sum() / pred_length
        )

        topology_sensitivity = (
            np.logical_and(
                ref_skeleton,
                pred_mask
            ).sum() / ref_length
        )

        cldice = (
            2
            * topology_precision
            * topology_sensitivity
            / (
                topology_precision
                + topology_sensitivity
                + EPS
            )
        )

    elif ref_length > 0 or pred_length > 0:

        cldice = 0.0

    else:

        cldice = np.nan

    return {

        "dice": float(dice),

        "skeleton_precision": precision,

        "skeleton_recall": recall,

        "skeleton_f1": float(skeleton_f1),

        "cldice": float(cldice),

        "length_ratio": length_ratio,

        "reference_length": ref_length,

        "predicted_length": pred_length,

        "endpoint_error": abs(
            pred_endpoints - ref_endpoints
        ),

        "component_error": abs(
            pred_components - ref_components
        ),

        "reference_endpoints": ref_endpoints,

        "predicted_endpoints": pred_endpoints,

        "reference_components": ref_components,

        "predicted_components": pred_components
    }


# ==========================================
# SANITY TEST
# ==========================================

if __name__ == "__main__":

    image = np.zeros(
        (128, 128),
        dtype=np.float32
    )

    image[10:110, 30:33] = 1.0
    image[20:100, 70:73] = 1.0

    print("IDENTICAL IMAGE TEST\n")

    results = structural_metrics(
        image,
        image
    )

    for name, value in results.items():
        print(f"{name}: {value:.6f}")

    broken = image.copy()

    broken[45:65, 30:33] = 0.0

    print("\nBROKEN FILAMENT TEST\n")

    results = structural_metrics(
        image,
        broken
    )

    for name, value in results.items():
        print(f"{name}: {value:.6f}")
