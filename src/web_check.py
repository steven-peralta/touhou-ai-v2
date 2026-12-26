"""Check the web player's parts against the gym, and record a trace for its own test.

    python src/web_check.py --load <checkpoint>.zip [--stages 1,4,6] [--steps 3000] [--trace web/test/trace.json]

Plays each stage with the checkpoint's most likely actions on the native engine and, at every agent
step, compares the library's observation (th06_obs in lib/th06/src/headless/th06_obs.cpp, which the web
player feeds its policy) with the gym's (_get_obs). They must be equal to within float rounding.

With --trace, every step's action, logits, value and a digest of the observation are written to a
file. web/test/parity.mjs replays those actions on the WebAssembly engine with the exported policy
and expects the same game, observations and logits.
"""
import argparse
import ctypes
import json
import sys

import numpy as np
import torch

import touhou_gym
from touhou_gym import TouhouGym

# numpy's float32 cos and sin differ from libm's in the last bit, and a laser's nearest point is a
# position of a few hundred pixels divided by 48: two units in its last place are 1.3e-6.
OBS_TOLERANCE = 1e-5

_f32, _i32 = ctypes.c_float, ctypes.c_int32
TABLES = (('bullets', 640, 17), ('lasers', 64, 11), ('enemies', 64, 5), ('items', 64, 4))


class Observation(ctypes.Structure):
    """th06_observation (th06_headless.h)."""
    _fields_ = ([(f'n_{name}', _i32) for name, _, _ in TABLES]
                + [('player', _f32 * 9), ('boss', _f32 * 6), ('closest_bullet', _f32 * 17),
                   ('closest_item', _f32 * 4), ('closest_enemy', _f32 * 5)]
                + [(name, _f32 * (rows * width)) for name, rows, width in TABLES])


def library_observation(env, buffer):
    """th06_obs as a dict with the gym's keys and shapes."""
    env.engine.lib.th06_obs(ctypes.c_float(env._lives_fraction()), ctypes.byref(buffer))
    obs = {f'game_{name}': np.array(getattr(buffer, name), dtype=np.float32)
           for name in ('player', 'boss', 'closest_bullet', 'closest_item', 'closest_enemy')}
    for name, rows, width in TABLES:
        obs[f'pife_game_{name}'] = np.array(getattr(buffer, name), dtype=np.float32).reshape(rows, width)
    return obs


def digest(obs):
    """What parity.mjs compares of an observation: the flat rows, and each table's row count and sums."""
    out = {key[5:]: [float(v) for v in obs[key]] for key in obs if key.startswith('game_')}
    for name, _, _ in TABLES:
        table = obs[f'pife_game_{name}'].astype(np.float64)
        out[name] = {'rows': int((table[:, 0] > 0.5).sum()), 'sum': float(table.sum()),
                     'weighted': float((table * (1 + np.arange(table.shape[1]))).sum())}
    return out


def play(model, env, stage, seed, max_steps, trace):
    from sb3_contrib.common.recurrent.type_aliases import RNNStates

    policy = model.policy
    env.stage_num = stage
    obs, _ = env.reset(seed=seed)
    buffer = Observation()
    hidden = policy.lstm_actor.hidden_size
    zeros = lambda: (torch.zeros(1, 1, hidden), torch.zeros(1, 1, hidden))
    states = RNNStates(zeros(), zeros())
    starts = torch.zeros(1)
    worst, steps = 0.0, []
    info = {}
    for _ in range(max_steps):
        library = library_observation(env, buffer)
        for key in obs:
            difference = float(np.abs(obs[key] - library[key]).max())
            if difference > OBS_TOLERANCE:
                raise SystemExit(f'stage {stage} step {len(steps)}: {key} differs by {difference:g} between '
                                 f'th06_obs and the gym\'s _get_obs')
            worst = max(worst, difference)

        obs_t = {k: torch.as_tensor(v[None]) for k, v in obs.items()}
        with torch.no_grad():
            distribution, _ = policy.get_distribution(obs_t, states.pi, starts)
            logits = np.concatenate([d.logits.numpy()[0] for d in distribution.distribution])
            actions, values, _, states = policy.forward(obs_t, states, starts, deterministic=True)
        action = actions[0].numpy()
        if trace is not None:
            steps.append({'action': [int(a) for a in action], 'logits': [float(v) for v in logits],
                          'value': float(values[0, 0]), 'obs': digest(obs)})
        obs, _, terminated, _, info = env.step(action)
        if trace is not None:
            state = env.engine.state()
            steps[-1].update(score=int(state.score), x=float(state.player_x), y=float(state.player_y),
                             terminated=bool(terminated))
        if terminated:
            break
    if trace is not None:
        trace.append({'stage': stage, 'seed': seed, 'lives': env.lives, 'shottype': env.shottype, 'action_repeat': env.action_repeat,
                      'steps': steps})
    return worst, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--load', required=True, help='checkpoint (.zip)')
    parser.add_argument('--stages', default='1,2,3,4,5,6')
    parser.add_argument('--steps', type=int, default=100000, help='agent steps per stage at most')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--lives', type=int, default=0, help='hits an episode survives (0 = invincible)')
    parser.add_argument('--shottype', type=int, default=0, help='0 Reimu A, 1 Reimu B, 2 Marisa A, 3 Marisa B')
    parser.add_argument('--action-repeat', type=int, default=2)
    parser.add_argument('--game-res-path', default='./res/game/')
    parser.add_argument('--trace', help='write the steps to this file for web/test/parity.mjs')
    args = parser.parse_args()

    from sb3_contrib import RecurrentPPO
    model = RecurrentPPO.load(args.load, device='cpu')
    model.policy.set_training_mode(False)
    env = TouhouGym(game_path=args.game_res_path, disable_render=True, lives=args.lives, shottype=args.shottype,
                    action_repeat=args.action_repeat)
    env.engine.lib.th06_obs.argtypes = [ctypes.c_float, ctypes.POINTER(Observation)]
    env.engine.lib.th06_obs.restype = None

    trace = [] if args.trace else None
    for stage in (int(s) for s in args.stages.split(',')):
        worst, info = play(model, env, stage, args.seed, args.steps, trace)
        print(f"stage {stage}: {info.get('frames', 0)} frames, {info.get('hits', 0)} hits, score {info.get('score', 0)}; "
              f"th06_obs matches the gym (largest difference {worst:.2g})")
        sys.stdout.flush()
    if args.trace:
        with open(args.trace, 'w') as f:
            json.dump({'checkpoint_steps': int(model.num_timesteps), 'episodes': trace}, f)
        print(f'wrote {args.trace}')
