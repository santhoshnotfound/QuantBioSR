
import copy

import torch
import torch.nn as nn

from models.quantization import quantize_tensor


LAYER_TYPES = (
    nn.Conv2d,
    nn.ConvTranspose2d
)


def apply_mixed_precision(model, allocation):

    mixed_model = copy.deepcopy(model)

    layers = {
        name: module
        for name, module in mixed_model.named_modules()
        if isinstance(module, LAYER_TYPES)
    }

    if set(allocation) != set(layers):
        raise ValueError("Allocation does not match model layers.")

    with torch.no_grad():

        for name, module in layers.items():

            bits = int(allocation[name])

            if bits == 32:
                continue

            if bits not in (4, 8):
                raise ValueError(f"Unsupported precision: {bits}")

            module.weight.copy_(
                quantize_tensor(module.weight, bits)
            )

    return mixed_model.eval()


def calculate_weight_cost(model, allocation):

    total_weights = 0
    total_bits = 0

    for name, module in model.named_modules():

        if isinstance(module, LAYER_TYPES):

            count = module.weight.numel()
            bits = int(allocation[name])

            total_weights += count
            total_bits += count * bits

    return {
        "total_weights": total_weights,
        "total_bits": total_bits,
        "average_bits": total_bits / total_weights,
        "weight_kib": total_bits / 8192,
        "compression_ratio": (
            32 * total_weights / total_bits
        )
    }
