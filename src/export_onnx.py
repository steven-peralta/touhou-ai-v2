"""Export a checkpoint's policy to ONNX for the web player (web/).

    python src/export_onnx.py <checkpoint>.zip web/models/<name>.onnx [--name "..."] [--action-repeat 2]

Writes the .onnx and a .json beside it (what the page lists the model as and how to drive it), and
index.json, the list of every model in that directory, which is what the page reads. The
graph takes one agent step: the observation's entity tables with only their used rows (at least
one), the five flat rows concatenated in sorted key order, and the LSTM states; it returns the
action logits (direction 9, shoot 2, focus 2, bomb 2), the value estimate and the new states. After
exporting, the graph is run with onnxruntime against the checkpoint on random observations, and the
export fails if they disagree.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PIFE_KEYS = ('pife_game_bullets', 'pife_game_enemies', 'pife_game_items', 'pife_game_lasers')
FLAT_KEYS = ('game_boss', 'game_closest_bullet', 'game_closest_enemy', 'game_closest_item', 'game_player')
INPUTS = ('bullets', 'enemies', 'items', 'lasers', 'flat', 'h_pi', 'c_pi', 'h_vf', 'c_vf')
OUTPUTS = ('logits', 'value', 'h_pi_out', 'c_pi_out', 'h_vf_out', 'c_vf_out')
TOLERANCE = 1e-4


class PolicyStep(nn.Module):
    """One step of a RecurrentPPO policy with the CombinedPIFEFeatureExtractor, as plain tensor math.

    PIFE.forward cuts the entity table to its used rows with a Python int, which a traced graph would
    freeze. Here the caller passes only the used rows (any number, at least one) and absent rows are
    masked instead: the pooled maximum is the same, since the MLP ends in a ReLU and absent rows
    contribute zeros either way.
    """

    def __init__(self, policy):
        super().__init__()
        extractor = policy.features_extractor
        if tuple(extractor.pife_keys) != PIFE_KEYS or tuple(extractor.flat_keys) != FLAT_KEYS:
            raise ValueError(f'unexpected observation keys: {extractor.pife_keys} {extractor.flat_keys}')
        if not policy.share_features_extractor:
            raise ValueError('policies with separate feature extractors are not supported')
        self.mlps = nn.ModuleList(pife.mlp for pife in extractor.pife_extractor.multi_pife.pifes)
        self.lstm_actor = policy.lstm_actor
        self.lstm_critic = policy.lstm_critic
        self.shared_lstm = policy.shared_lstm
        self.critic = policy.critic
        self.mlp_extractor = policy.mlp_extractor
        self.action_net = policy.action_net
        self.value_net = policy.value_net

    def forward(self, bullets, enemies, items, lasers, flat, h_pi, c_pi, h_vf, c_vf):
        pooled = []
        for mlp, rows in zip(self.mlps, (bullets, enemies, items, lasers)):
            present = (rows[:, :, 0:1] > 0.5).to(rows.dtype)
            pooled.append(torch.max(mlp(rows) * present, dim=1)[0])
        features = torch.cat(pooled + [flat], dim=1)

        latent_pi, (h_pi, c_pi) = self.lstm_actor(features.unsqueeze(0), (h_pi, c_pi))
        latent_pi = latent_pi.squeeze(0)
        if self.lstm_critic is not None:
            latent_vf, (h_vf, c_vf) = self.lstm_critic(features.unsqueeze(0), (h_vf, c_vf))
            latent_vf = latent_vf.squeeze(0)
        elif self.shared_lstm:
            latent_vf = latent_pi
        else:
            latent_vf = self.critic(features)
        logits = self.action_net(self.mlp_extractor.forward_actor(latent_pi))
        value = self.value_net(self.mlp_extractor.forward_critic(latent_vf))
        # states without an LSTM of their own pass through, so the graph's interface is always the same
        return logits, value, h_pi, c_pi, h_vf + 0, c_vf + 0


def random_observation(rng, spaces):
    """A random observation as the gym gives it: the used rows first, with their present flag set."""
    obs = {}
    for key, space in spaces.items():
        value = rng.uniform(-1, 1, size=space.shape).astype(np.float32)
        if key in PIFE_KEYS:
            n = int(rng.integers(0, space.shape[0] + 1)) if rng.random() < 0.8 else 0
            value[:n, 0] = 1.0
            value[n:] = 0.0
        obs[key] = value
    return obs


def graph_inputs(obs, states):
    feeds = {}
    for name, key in zip(INPUTS, PIFE_KEYS):
        used = int((obs[key][:, 0] > 0.5).sum())
        feeds[name] = obs[key][None, :max(used, 1)]
    feeds['flat'] = np.concatenate([obs[key] for key in FLAT_KEYS])[None]
    feeds.update(zip(INPUTS[5:], states))
    return feeds


def check(model, onnx_path, steps=24):
    """Run the checkpoint and the exported graph side by side over a random episode; returns the largest
    difference in the normalized logits and the value."""
    import onnxruntime
    from sb3_contrib.common.recurrent.type_aliases import RNNStates

    policy = model.policy
    session = onnxruntime.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(0)
    hidden = policy.lstm_actor.hidden_size
    states = [np.zeros((1, 1, hidden), dtype=np.float32) for _ in range(4)]
    worst = 0.0
    dims = [int(n) for n in policy.action_space.nvec]
    with torch.no_grad():
        for _ in range(steps):
            obs = random_observation(rng, policy.observation_space.spaces)
            obs_t = {k: torch.as_tensor(v[None]) for k, v in obs.items()}
            t = [torch.as_tensor(s) for s in states]
            starts = torch.zeros(1)
            distribution, _ = policy.get_distribution(obs_t, (t[0], t[1]), starts)
            expected = np.concatenate([d.logits.numpy()[0] for d in distribution.distribution])
            expected_value = policy.predict_values(
                obs_t, (t[2], t[3]) if policy.lstm_critic is not None else (t[0], t[1]), starts).numpy()

            logits, value, *states = session.run(list(OUTPUTS), graph_inputs(obs, states))
            got, i = [], 0
            for n in dims:
                branch = logits[0, i:i + n]
                got.append(branch - np.log(np.exp(branch - branch.max()).sum()) - branch.max())
                i += n
            worst = max(worst, float(np.abs(np.concatenate(got) - expected).max()),
                        float(np.abs(value - expected_value).max()))
    return worst


def export(checkpoint, onnx_path, name=None, action_repeat=2):
    import onnxruntime  # noqa: F401  (check() needs it: fail here, before anything is written)
    from sb3_contrib import RecurrentPPO

    model = RecurrentPPO.load(checkpoint, device='cpu')
    policy = model.policy
    policy.set_training_mode(False)
    spaces = policy.observation_space.spaces
    step = PolicyStep(policy).eval()

    hidden = policy.lstm_actor.hidden_size
    if policy.lstm_actor.num_layers != 1:
        raise ValueError('only single-layer LSTMs are supported')
    example = tuple(torch.zeros(1, 3, spaces[key].shape[-1]) for key in PIFE_KEYS) + (
        torch.zeros(1, sum(spaces[key].shape[0] for key in FLAT_KEYS)),) + tuple(
        torch.zeros(1, 1, hidden) for _ in range(4))
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    torch.onnx.export(step, example, onnx_path, input_names=list(INPUTS), output_names=list(OUTPUTS),
                      dynamic_axes={name_: {1: f'n_{name_}'} for name_ in INPUTS[:4]}, opset_version=17, dynamo=False)

    difference = check(model, onnx_path)
    if not difference < TOLERANCE:
        os.remove(onnx_path)
        raise RuntimeError(f'the exported graph differs from the checkpoint by {difference:g}')

    meta = {
        'name': name or os.path.splitext(os.path.basename(checkpoint))[0],
        'file': os.path.basename(onnx_path),
        'steps': int(model.num_timesteps),
        'action_repeat': int(action_repeat),
        'lstm_size': int(hidden),
        'action_dims': [int(n) for n in policy.action_space.nvec],
        'entity_features': {name_: int(spaces[key].shape[-1]) for name_, key in zip(INPUTS, PIFE_KEYS)},
        'flat_keys': list(FLAT_KEYS),
        'flat_sizes': [int(spaces[key].shape[0]) for key in FLAT_KEYS],
    }
    with open(os.path.splitext(onnx_path)[0] + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    write_index(os.path.dirname(os.path.abspath(onnx_path)))
    return meta, difference


def write_index(directory):
    """index.json, the list the page offers: every model in the directory, the most trained first."""
    models = []
    for file in sorted(os.listdir(directory)):
        if file.endswith('.json') and file != 'index.json':
            with open(os.path.join(directory, file)) as f:
                meta = json.load(f)
            if os.path.exists(os.path.join(directory, meta.get('file', ''))):
                models.append(meta)
    models.sort(key=lambda meta: -meta['steps'])
    with open(os.path.join(directory, 'index.json'), 'w') as f:
        json.dump(models, f, indent=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('checkpoint')
    parser.add_argument('output', help='path of the .onnx to write')
    parser.add_argument('--name', help='what the page lists the model as (default: the checkpoint\'s file name)')
    parser.add_argument('--action-repeat', type=int, default=2, help='game frames per agent step the model was trained with')
    args = parser.parse_args()
    meta, difference = export(args.checkpoint, args.output, args.name, args.action_repeat)
    print(f"wrote {args.output} ({meta['steps']:,} steps); largest difference from the checkpoint {difference:.2g}")
