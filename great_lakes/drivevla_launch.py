"""Run DriveVLA-W0's own inference script with INT8 and timing hooks.

The upstream script owns the inference loop, so instead of editing it we patch
from_pretrained (to get hold of the model) and DataLoader (to time each
iteration). Each DataLoader step is one planning cycle.

Usage: torchrun drivevla_launch.py UPSTREAM_SCRIPT [args...]
"""
import json
import os
import runpy
import sys
import time
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader

import quantize

captured = {}
cycles = []


def capture_model(checkpoint):
    original = transformers.PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        returned = original(cls, pretrained_model_name_or_path, *args, **kwargs)
        if Path(str(pretrained_model_name_or_path)).resolve() == checkpoint:
            # upstream loads the planner with output_loading_info=True
            captured['model'] = returned[0] if isinstance(returned, tuple) else returned
        return returned

    transformers.PreTrainedModel.from_pretrained = classmethod(from_pretrained)


def patch_dataloader(precision):
    original_iter = DataLoader.__iter__

    def timed_iter(self):
        # By now the fine-tuned weights are loaded and on the GPU. Quantizing any
        # earlier gets overwritten when the outer checkpoint is restored.
        if precision == 'int8' and not captured.get('quantized'):
            quantize.quantize_vlm(captured['model'].vlm)
            captured['quantized'] = True
        batches = original_iter(self)
        while True:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                batch = next(batches)
            except StopIteration:
                return
            yield batch
            # Runs when the upstream loop asks for the next batch.
            torch.cuda.synchronize()
            cycles.append({
                'latency_s': time.perf_counter() - start,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            })

    DataLoader.__iter__ = timed_iter


def main():
    checkpoint = Path(os.environ['GREAT_LAKES_DRIVE_CHECKPOINT']).resolve()
    output = Path(os.environ['GREAT_LAKES_CYCLES'])
    capture_model(checkpoint)
    patch_dataloader(os.environ['GREAT_LAKES_PRECISION'])

    script = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name='__main__')

    model = captured['model']
    output.write_text(json.dumps({
        'weights': quantize.weight_report(model.vlm, model),
        'cycles': cycles,
    }) + '\n')


if __name__ == '__main__':
    main()
