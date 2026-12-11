"""Dynamic INT8 quantization of the VLM linear layers with TorchAO.

Weights get one scale per output channel and activations one scale per row,
computed at run time, so there is no calibration step. Embeddings, lm_head, the
vision patch convolutions and the continuous action heads are not quantized.

GREAT_LAKES_INT8_IMPL picks the matmul: "eager" is plain TorchAO and
"a40_triton" is the fused kernel in a40_w8a8.py. Both use the same INT8 weights.
"""
import gc
import os
from functools import partial

import torch
from torch import nn

EXCLUDED = {
    'lm_head', 'action_head', 'policy_head', 'embed_tokens', 'wte',
    'embeddings', 'embed_positions', 'tok_embeddings',
}


def is_excluded(name):
    return any(part in EXCLUDED or part.startswith('embed_') for part in name.split('.'))


def leaf_tensors(tensor):
    """Unwrap TorchAO tensor subclasses down to the tensors actually stored."""
    if isinstance(tensor, nn.Parameter):
        tensor = tensor.data
    if type(tensor) is not torch.Tensor and hasattr(tensor, '__tensor_flatten__'):
        for attr in tensor.__tensor_flatten__()[0]:
            yield from leaf_tensors(getattr(tensor, attr))
    else:
        yield tensor


def is_quantized(module):
    return isinstance(module, nn.Linear) and any(
        t.dtype == torch.int8 for t in leaf_tensors(module.weight))


def int8_layout(weight):
    """TorchAO's stored int8 data and scales, or None for a float weight."""
    original = getattr(weight, 'original_weight_tensor', None)
    return getattr(original, 'layout_tensor', None)


def a40_forward(module, project, x):
    # The kernel is written for BF16 inputs on Ampere (SM 8.6). Anything else
    # falls back to TorchAO.
    if (x.is_cuda and x.dtype == torch.bfloat16 and x.numel()
            and not torch.is_grad_enabled()
            and torch.cuda.get_device_capability(x.device) == (8, 6)):
        layout = int8_layout(module.weight)
        module.used_a40_kernel = True
        return project(x, layout.int_data, layout.scale, module.bias)
    return nn.Linear.forward(module, x)


def quantize_vlm(root):
    from torchao.quantization import int8_dynamic_activation_int8_weight, quantize_

    impl = os.environ.get('GREAT_LAKES_INT8_IMPL', 'eager')
    if impl not in ('eager', 'a40_triton'):
        raise ValueError(f'Unknown GREAT_LAKES_INT8_IMPL: {impl}')

    quantize_(root, int8_dynamic_activation_int8_weight(),
              filter_fn=lambda m, name: isinstance(m, nn.Linear) and not is_excluded(name))
    layers = [m for m in root.modules() if is_quantized(m)]
    if not layers:
        raise RuntimeError('No linear layers were quantized')
    if impl == 'a40_triton':
        from a40_w8a8 import project
        for layer in layers:
            layer.forward = partial(a40_forward, layer, project)
            layer.used_a40_kernel = False

    # Drop the original float weights before memory is measured.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def count_bytes(root):
    """Returns (total bytes, int8 elements, total elements) of the stored weights."""
    total = int8 = elements = 0
    for tensors in (root.named_parameters(), root.named_buffers()):
        for _, tensor in tensors:
            for leaf in leaf_tensors(tensor):
                if leaf.dtype != torch.int8 and not leaf.is_floating_point():
                    continue
                total += leaf.numel() * leaf.element_size()
                elements += leaf.numel()
                if leaf.dtype == torch.int8:
                    int8 += leaf.numel()
    return total, int8, elements


def weight_report(vlm, model=None):
    """Storage summary for the VLM and, if given, the full model around it."""
    vlm_bytes, _, _ = count_bytes(vlm)
    total_bytes, int8, elements = count_bytes(model if model is not None else vlm)
    layers = [m for m in vlm.modules() if is_quantized(m)]
    return {
        'vlm_bytes': vlm_bytes,
        'planner_bytes': total_bytes - vlm_bytes,
        'int8_parameter_fraction': int8 / elements,
        'quantized_linear_layers': len(layers),
        'a40_triton_executed_layers': sum(getattr(m, 'used_a40_kernel', False) for m in layers),
    }
