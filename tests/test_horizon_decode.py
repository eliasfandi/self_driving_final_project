import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'autovla/scripts'))

from horizon_decode import ActionHorizon, install_horizon_decode

FIRST, BINS = 151665, 2048
TEXT = 42


class FakeVLM:
    """Emits a fixed list of tokens until the stopping criteria trigger."""

    def generate(self, input_ids, stopping_criteria, **kwargs):
        for token in self.script:
            input_ids = torch.cat([input_ids, torch.tensor([[token]])], dim=1)
            if stopping_criteria(input_ids, None).all():
                break
        return input_ids


def make_agent(script):
    vlm = FakeVLM()
    vlm.script = script
    prompt = torch.tensor([[TEXT, FIRST, FIRST + 1]])  # action tokens here must not count
    model = SimpleNamespace(
        vlm=vlm, device='cpu', action_start_id=FIRST,
        gen_conf={'max_length': 2048, 'temperature': 0.01, 'top_k': 0, 'top_p': 1.0},
        get_prompt=lambda scene: {'input_ids': prompt},
        processor=SimpleNamespace(decode=lambda ids: ids.tolist()),
        action_tokenizer=SimpleNamespace(
            vocab_size=BINS,
            # the real one prepends the current pose
            decode_token_ids_to_trajectory=lambda ids: torch.cat([torch.zeros(1), ids - FIRST])[None]))
    agent = SimpleNamespace(autovla=model, _trajectory_sampling=SimpleNamespace(num_poses=10))
    install_horizon_decode(agent)
    return model


class HorizonDecodeTest(unittest.TestCase):
    def test_counts_only_generated_action_tokens(self):
        stop = ActionHorizon(1, 2, FIRST, BINS)
        ids = torch.tensor([[FIRST, FIRST, TEXT, FIRST + BINS],
                            [FIRST, FIRST, TEXT, FIRST + BINS - 1]])
        self.assertEqual(stop(ids).tolist(), [False, True])

    def test_stops_at_tenth_action(self):
        actions = [FIRST + i for i in range(10)]
        model = make_agent([TEXT] * 5 + actions + [FIRST + 99] * 500)
        poses, generated = model.predict(None)
        self.assertEqual(poses.tolist(), list(range(10)))
        self.assertEqual(generated, [TEXT] * 5 + actions)

    def test_short_output_is_an_error(self):
        with self.assertRaisesRegex(ValueError, '9 of 10'):
            make_agent([FIRST] * 9 + [TEXT]).predict(None)


if __name__ == '__main__':
    unittest.main()
