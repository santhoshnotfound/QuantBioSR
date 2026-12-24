
import numpy as np


EPS = 1e-12


def fourier_transform(image):

    image = np.asarray(image, dtype=np.float64)

    # Reduce spectral leakage at image boundaries.
    h, w = image.shape

    window = np.outer(
        np.hanning(h),
        np.hanning(w)
    )

    # Remove the DC component.
    image = image - image.mean()

    image = image * window

    spectrum = np.fft.fftshift(
        np.fft.fft2(image)
    )

    return spectrum


def frequency_radius(shape):

    h, w = shape

    fy = np.fft.fftshift(
        np.fft.fftfreq(h)
    )

    fx = np.fft.fftshift(
        np.fft.fftfreq(w)
    )

    xx, yy = np.meshgrid(fx, fy)

    radius = np.sqrt(xx ** 2 + yy ** 2)

    # Normalize relative to axial Nyquist frequency.
    return radius / 0.5


def frequency_masks(shape):

    radius = frequency_radius(shape)

    return {
        "low": (radius > 0) & (radius < 0.25),

        "mid": (
            (radius >= 0.25)
            & (radius < 0.50)
        ),

        "high": (
            (radius >= 0.50)
            & (radius <= 1.0)
        )
    }


def fourier_metrics(reference, prediction):

    ref_fft = fourier_transform(reference)
    pred_fft = fourier_transform(prediction)

    masks = frequency_masks(reference.shape)

    results = {}

    for band, mask in masks.items():

        ref_band = ref_fft[mask]
        pred_band = pred_fft[mask]

        ref_energy = np.sum(
            np.abs(ref_band) ** 2
        )

        pred_energy = np.sum(
            np.abs(pred_band) ** 2
        )

        error_energy = np.sum(
            np.abs(ref_band - pred_band) ** 2
        )

        # Relative complex spectral error.
        results[f"{band}_spectral_error"] = (
            np.sqrt(
                error_energy / (ref_energy + EPS)
            )
        )

        # Frequency-band energy retention.
        results[f"{band}_energy_ratio"] = (
            pred_energy / (ref_energy + EPS)
        )

    return results


if __name__ == "__main__":

    rng = np.random.default_rng(42)

    image = rng.random((128, 128))

    result = fourier_metrics(image, image)

    for name, value in result.items():

        print(f"{name}: {value:.8f}")
