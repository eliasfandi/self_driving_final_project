import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'great_lakes'))

import quantize


class TinyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 64)
        self.proj = nn.Linear(64, 64)
        self.lm_head = nn.Linear(64, 32, bias=False)

    def forward(self, ids):
        return self.lm_head(torch.relu(self.proj(self.embed_tokens(ids))))


class QuantizeTest(unittest.TestCase):
    def test_only_vlm_linears_are_quantized(self):
        torch.manual_seed(0)
        model = TinyVLM().eval()
        ids = torch.arange(32)
        with torch.no_grad():
            expected = model(ids)
            before = quantize.weight_report(model)
            quantize.quantize_vlm(model)
            after = quantize.weight_report(model)
            error = (model(ids) - expected).abs().max()
        self.assertTrue(quantize.is_quantized(model.proj))
        self.assertFalse(quantize.is_quantized(model.lm_head))
        self.assertEqual(after['quantized_linear_layers'], 1)
        self.assertLess(after['vlm_bytes'], before['vlm_bytes'])
        self.assertLess(error, 0.1 * expected.abs().max())

    def test_nothing_to_quantize_is_an_error(self):
        with self.assertRaises(RuntimeError):
            quantize.quantize_vlm(nn.Sequential(nn.ReLU()))


if __name__ == '__main__':
    unittest.main()
