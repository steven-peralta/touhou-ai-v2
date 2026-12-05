"""Turn original EoSD replays into demonstrations for --pretrain-demos.

Each replay is played back by the engine (lib/th06) with the game's own replay playback, and every stage
becomes one demo episode in the format record.py writes: the gym's observation at each agent step, the
action the player's keys amount to, and the gym's reward. Only stages that end exactly as the replay
recorded (see replay_check.py) are kept, so the actions always belong to the situation they are saved with.

How a replay maps onto agent steps:
  - An agent step is --action-repeat game frames. The observation is taken before the first of them
    and the action is the keys the player held on that first frame; the game itself follows the
    replay's keys on every frame.
  - As in the gym, the empty stretch before the first enemy and all dialogue frames are left out.
  - The episode is treated as invincible (lives fraction 1.0, every death costs --hit-penalty), since
    the replay, not the env, owns the lives.

The gym plays Lunatic with Reimu A; by default only Lunatic replays are converted (all four shot types).

Usage: python src/replay_demos.py --out demos/replays [--difficulties Lunatic] [--shots ReimuA,ReimuB]
                                  [--stages 1,2,3,4,5] [-j 8] [replay ids...]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib', 'touhou'))
from pytouhou.formats.t6rp import T6RP  # noqa: E402  (pure-Python replay parser)

from replay_check import DIFFICULTIES, SHOTS, stage_expectations, stage_mismatches  # noqa: E402
from th06_engine import IN_GAME, ReplayError  # noqa: E402

MAX_FRAMES = 400_000  # safety stop per replay (a full game is ~110k frames)
MIN_STEPS = 60


def convert_replay(path, game_dir, out_dir, stages, action_repeat, reward_kwargs):
    import touhou_gym
    from touhou_gym import TouhouGym, keys_to_action

    path, game_dir = os.path.abspath(path), os.path.abspath(game_dir)
    with open(path, 'rb') as f:
        replay = T6RP.read(f)
    replay_stages = [i for i, level in enumerate(replay.levels) if level]
    first = replay.levels[replay_stages[0]]

    env = TouhouGym(game_path=game_dir, disable_render=True, lives=0, action_repeat=action_repeat, **reward_kwargs)
    env.control_lives = False
    touhou_gym._engine_owner = env
    engine = env.engine
    engine.start_replay(path, replay_stages[0] + 1, replay.rank, replay.character, first.lives, first.bombs)

    episodes = {}  # stage -> dict of lists
    state = {'status': engine.step(0), 'frames': 1}

    def advance():
        state['status'] = engine.step(0)
        state['frames'] += 1
        return state['status'] == IN_GAME and state['frames'] < MAX_FRAMES

    running = state['status'] == IN_GAME
    while running:
        stage = engine.state().stage
        env.stage_num = stage
        episode = {'obs': [], 'actions': [], 'rewards': [], 'hits': []}
        in_stage = lambda: engine.state().stage == stage

        # the empty stretch before the first enemy
        while running and in_stage() and not (len(engine.enemies()) or len(engine.bullets())):
            running = advance()
        env._reset_counters(engine.state())

        while running and in_stage():
            if engine.state().msg_active:  # dialogue between agent steps
                running = advance()
                continue
            obs = env._get_obs()
            action, reward, hits_before = None, 0.0, env.episode_hits
            for _ in range(action_repeat):
                running = advance()
                if action is None:
                    action = keys_to_action(engine.state().input)
                # dialogue that starts inside the step is played through, as the gym does
                while running and in_stage() and engine.state().msg_active:
                    running = advance()
                if not (running and in_stage()):
                    break
                reward += env._frame_reward()[0]
            episode['obs'].append(obs)
            episode['actions'].append(action)
            episode['rewards'].append(reward)
            episode['hits'].append(env.episode_hits > hits_before)
        episodes[stage] = episode

    name = os.path.splitext(os.path.basename(path))[0]
    difficulty, shot = DIFFICULTIES[replay.rank], SHOTS[replay.character]
    result = {'replay': os.path.basename(path), 'difficulty': difficulty, 'shot': shot, 'stages': []}
    for i, expected in stage_expectations(replay).items():
        stage = i + 1
        mismatches = stage_mismatches(expected, engine.stage_end(stage))
        episode = episodes.get(stage)
        entry = {'stage': stage, 'synced': not mismatches, 'steps': len(episode['actions']) if episode else 0,
                 'saved': False}
        if stage in stages and episode and not mismatches and entry['steps'] >= MIN_STEPS:
            data = {f'obs/{key}': np.stack([obs[key] for obs in episode['obs']]) for key in episode['obs'][0]}
            data['actions'] = np.stack(episode['actions'])
            data['rewards'] = np.array(episode['rewards'], dtype=np.float32)
            data['hits'] = np.array(episode['hits'], dtype=bool)
            data['terminated'] = np.array(True)
            data['stage'] = np.array(stage)
            data['action_repeat'] = np.array(action_repeat)
            data['source'] = np.array(f'{name} {difficulty} {shot}')
            np.savez_compressed(os.path.join(out_dir, f'replay-{name}-{difficulty}-{shot}-stage{stage}.npz'), **data)
            entry.update(saved=True, hits=int(data['hits'].sum()), bombs=int((np.diff(data['actions'][:, 3], prepend=0) > 0).sum()),
                         episode_return=float(data['rewards'].sum()))
        result['stages'].append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ids', nargs='*', help='replay ids or file names to convert (default: all that pass the filters)')
    parser.add_argument('--replays', default='res/replays/th06')
    parser.add_argument('--game-res-path', default=os.getenv('GAME_RES_PATH', 'res/game'))
    parser.add_argument('--out', default='demos/replays')
    parser.add_argument('--difficulties', default='Lunatic', help='comma-separated, or "all"')
    parser.add_argument('--shots', default='all', help='comma-separated (ReimuA,ReimuB,MarisaA,MarisaB), or "all"')
    parser.add_argument('--stages', default='1,2,3,4,5', help='stages to save (stage 6 is the held-out eval stage)')
    parser.add_argument('--action-repeat', type=int, default=int(os.getenv('ACTION_REPEAT', '2')))
    parser.add_argument('--hit-penalty', type=float, default=float(os.getenv('HIT_PENALTY', '2.0')))
    parser.add_argument('--bomb-penalty', type=float, default=float(os.getenv('BOMB_PENALTY', '1.0')))
    parser.add_argument('--score-reward-scale', type=float, default=float(os.getenv('SCORE_REWARD_SCALE', '0.1')))
    parser.add_argument('-j', '--jobs', type=int, default=max(os.cpu_count() // 2, 1))
    parser.add_argument('--timeout', type=int, default=900, help='seconds per replay')
    parser.add_argument('--worker', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    stages = [int(s) for s in args.stages.split(',')]
    reward_kwargs = dict(hit_penalty=args.hit_penalty, bomb_penalty=args.bomb_penalty,
                         score_reward_scale=args.score_reward_scale)
    out_dir = os.path.abspath(args.out)

    if args.worker:
        try:
            result = convert_replay(args.worker, args.game_res_path, out_dir, stages, args.action_repeat, reward_kwargs)
        except ReplayError as e:
            result = {'replay': os.path.basename(args.worker), 'skipped': e.reason}
        print('RESULT ' + json.dumps(result), flush=True)
        return

    wanted_difficulties = None if args.difficulties == 'all' else set(args.difficulties.split(','))
    wanted_shots = None if args.shots == 'all' else set(args.shots.split(','))
    paths = []
    for path in sorted(glob.glob(os.path.join(args.replays, '*.rpy'))):
        if args.ids and not any(i in os.path.basename(path) for i in args.ids):
            continue
        with open(path, 'rb') as f:
            replay = T6RP.read(f)
        if wanted_difficulties and DIFFICULTIES[replay.rank] not in wanted_difficulties:
            continue
        if wanted_shots and SHOTS[replay.character] not in wanted_shots:
            continue
        paths.append(path)
    if not paths:
        sys.exit('no replays match')
    os.makedirs(out_dir, exist_ok=True)

    # One subprocess per replay: the engine keeps its state in globals.
    def run(path):
        command = [sys.executable, __file__, '--worker', path, '--game-res-path', args.game_res_path, '--out', out_dir,
                   '--stages', args.stages, '--action-repeat', str(args.action_repeat),
                   '--hit-penalty', str(args.hit_penalty), '--bomb-penalty', str(args.bomb_penalty),
                   '--score-reward-scale', str(args.score_reward_scale)]
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            return {'replay': os.path.basename(path), 'error': f'timeout after {args.timeout}s'}
        lines = [l for l in out.stdout.splitlines() if l.startswith('RESULT ')]
        if out.returncode != 0 or not lines:
            return {'replay': os.path.basename(path), 'error': f'exit {out.returncode}: {out.stderr.strip()[-300:]}'}
        return json.loads(lines[-1][len('RESULT '):])

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, paths))

    episodes = steps = errors = 0
    for r in results:
        if 'error' in r:
            errors += 1
            print(f"{r['replay']:16} ERROR {r['error']}")
            continue
        if 'skipped' in r:
            print(f"{r['replay']:16} SKIPPED {r['skipped']}")
            continue
        cells = []
        for s in r['stages']:
            if s['saved']:
                episodes += 1
                steps += s['steps']
                cells.append(f"{s['stage']}:{s['steps']} steps, {s['hits']} hits, {s['bombs']} bombs")
            elif s['stage'] in stages:
                cells.append(f"{s['stage']}:" + ('skipped (out of sync)' if not s['synced'] else 'skipped'))
        print(f"{r['replay']:16} {r['difficulty']:8} {r['shot']:8} " + ' | '.join(cells))
    print(f"\nSaved {episodes} episodes, {steps} agent steps ({steps * args.action_repeat / 3600:.0f} minutes of play) "
          f"to {out_dir}")
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()
