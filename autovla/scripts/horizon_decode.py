"""Stop AutoVLA's generation once the trajectory is complete.

The INT8 model often never emits an end token and keeps generating until the
2048 token limit. The planner only needs one action token per pose, so we count
them and stop at the tenth.
"""
from types import MethodType

import torch
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList


class ActionHorizon(StoppingCriteria):
    """Stop after `horizon` action tokens, ignoring any in the prompt."""

    def __init__(self, prompt_width, horizon, first_id, num_actions):
        self.prompt_width = prompt_width
        self.horizon = horizon
        self.first_id = first_id
        self.end_id = first_id + num_actions

    def action_mask(self, ids):
        return (ids >= self.first_id) & (ids < self.end_id)

    def __call__(self, input_ids, scores=None, **kwargs):
        generated = input_ids[:, self.prompt_width:]
        return self.action_mask(generated).sum(dim=1) >= self.horizon


def predict(self, input_features):
    """Same as AutoVLA.predict upstream, plus the stopping rule."""
    inputs = self.get_prompt(input_features)
    inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    width = inputs['input_ids'].shape[1]
    stop = ActionHorizon(width, self.horizon, self.action_start_id, self.action_tokenizer.vocab_size)
    output = self.vlm.generate(
        **inputs,
        max_length=self.gen_conf['max_length'],
        do_sample=True,
        temperature=self.gen_conf['temperature'],
        top_k=self.gen_conf['top_k'],
        top_p=self.gen_conf['top_p'],
        stopping_criteria=StoppingCriteriaList([stop]),
    )
    generated = output[0, width:].cpu()
    actions = generated[stop.action_mask(generated)][:self.horizon]
    if len(actions) < self.horizon:
        raise ValueError(f'Only {len(actions)} of {self.horizon} action tokens were generated')
    poses = self.action_tokenizer.decode_token_ids_to_trajectory(actions)[0, 1:]
    return poses, self.processor.decode(generated)


def install_horizon_decode(agent):
    model = agent.autovla
    model.horizon = agent._trajectory_sampling.num_poses
    model.predict = MethodType(predict, model)
