import copy

import torch
import torch.nn as nn


def quantize_tensor(tensor, bits):

    qmax = 2 ** (bits - 1) - 1

    max_abs = tensor.abs().max()

    scale = (max_abs / qmax).clamp_min(1e-12)

    quantized = torch.round(tensor / scale)

    quantized = torch.clamp(
        quantized,
        -qmax,
        qmax
    )

    dequantized = quantized * scale

    return dequantized


def quantize_model(model, bits):

    quantized_model = copy.deepcopy(model)

    with torch.no_grad():

        for module in quantized_model.modules():

            if isinstance(
                module,
                (nn.Conv2d, nn.ConvTranspose2d)
            ):

                module.weight.copy_(
                    quantize_tensor(
                        module.weight,
                        bits
                    )
                )

    return quantized_model


if __name__ == "__main__":

    weights = torch.tensor([
        -0.91, -0.37, -0.12,
        0.08, 0.34, 0.87
    ])

    print("Original:", weights)
    print("INT8:", quantize_tensor(weights, 8))
    print("INT4:", quantize_tensor(weights, 4))