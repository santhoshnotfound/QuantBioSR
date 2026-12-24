import copy

import torch
import torch.nn as nn

from tqdm import tqdm


LAYER_TYPES = (
    nn.Conv2d,
    nn.ConvTranspose2d
)


def calibrate_activations(model, loader, device="cuda"):

    ranges = {}
    handles = []

    def make_hook(name):

        def hook(module, inputs, output):

            maximum = output.detach().abs().max().item()

            ranges[name] = max(
                ranges.get(name, 0.0),
                maximum
            )

        return hook

    for name, module in model.named_modules():

        if isinstance(module, LAYER_TYPES):

            handles.append(
                module.register_forward_hook(
                    make_hook(name)
                )
            )

    model.eval()

    with torch.inference_mode():

        for wf, _ in tqdm(
            loader,
            desc="Calibrating activations"
        ):

            model(wf.to(device))

    for handle in handles:
        handle.remove()

    return ranges


def fake_quantize_activation(tensor, maximum, bits):

    qmax = 2 ** (bits - 1) - 1

    scale = max(maximum / qmax, 1e-12)

    quantized = torch.round(tensor / scale)

    quantized = torch.clamp(
        quantized,
        -qmax,
        qmax
    )

    return quantized * scale


def apply_activation_quantization(model, ranges, bits=8):

    model = copy.deepcopy(model)

    def make_hook(name):

        def hook(module, inputs, output):

            return fake_quantize_activation(
                output,
                ranges[name],
                bits
            )

        return hook

    for name, module in model.named_modules():

        if isinstance(module, LAYER_TYPES):

            module.register_forward_hook(
                make_hook(name)
            )

    return model