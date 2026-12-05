"""Replay sync checker: play original EoSD replays through the headless engine (lib/th06) and
compare each stage's end state with what the replay recorded.

A replay stores, per stage, the state at stage start (seed, lives, bombs, power, rank, point items),
the score at stage end, and every input change ending with a marker on the stage's last frame. The
engine plays it with the game's own replay playback (which reloads each stage's recorded start state)
and snapshots the state when each stage ends, so every stage is checked independently:

  frames   the stage must end on the frame the original did
  score    the stage's recorded end score
  lives, bombs, power, rank, point_items
           the next stage's recorded start values

Usage: python src/replay_check.py [--replays res/replays/th06] [--game-res-path res/game] [-j 8] [ids...]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib', 'touhou'))
from pytouhou.formats.t6rp import T6RP  # noqa: E402  (pure-Python replay parser)

from th06_engine import Engine, IN_GAME, ReplayError  # noqa: E402

DIFFICULTIES = ['Easy', 'Normal', 'Hard', 'Lunatic', 'Extra']
SHOTS = ['ReimuA', 'ReimuB', 'MarisaA', 'MarisaB']
MAX_FRAMES = 400_000  # safety stop per replay (a full game is ~110k frames)


def stage_expectations(replay):
    """{stage index: what the replay recorded about that stage's end} for every stage in the replay."""
    stages = [i for i, level in enumerate(replay.levels) if level]
    expectations = {}
    for n, i in enumerate(stages):
        level = replay.levels[i]
        nxt = replay.levels[stages[n + 1]] if n + 1 < len(stages) else None
        expected = {'frames': level.last_frame, 'score': level.score}
        if nxt is not None:
            expected.update(lives=nxt.lives, bombs=nxt.bombs, power=nxt.power, rank=nxt.difficulty,
                            point_items=nxt.point_items)
        expectations[i] = expected
    return expectations


def stage_mismatches(expected, got):
    """Fields where the engine's stage end (None if the stage never ended) differs from the replay's."""
    if got is None:
        return {'reached': (True, False)}
    return {k: (v, got[k]) for k, v in expected.items() if got[k] != v}


def check_replay(args):
    path, game_dir = args
    # the engine changes into the game directory, so resolve paths first
    path, game_dir = os.path.abspath(path), os.path.abspath(game_dir)
    with open(path, 'rb') as f:
        replay = T6RP.read(f)
    stages = [i for i, level in enumerate(replay.levels) if level]
    first = replay.levels[stages[0]]

    engine = Engine(game_dir)
    engine.start_replay(path, stages[0] + 1, replay.rank, replay.character, first.lives, first.bombs)
    status = IN_GAME
    frames = 0
    while frames < MAX_FRAMES:
        status = engine.step(0)
        frames += 1
        if status != IN_GAME and frames > 10:
            break

    result = {
        'replay': os.path.basename(path),
        'difficulty': DIFFICULTIES[replay.rank],
        'shot': SHOTS[replay.character],
        'data_version': hex(engine.data_version),
        'stages': [],
    }
    for i, expected in stage_expectations(replay).items():
        got = engine.stage_end(i + 1)
        mismatches = stage_mismatches(expected, got)
        result['stages'].append({'stage': i + 1, 'expected': expected, 'got': got,
                                 'mismatches': mismatches, 'synced': not mismatches})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ids', nargs='*', help='replay ids or file names to check (default: all)')
    parser.add_argument('--replays', default='res/replays/th06')
    parser.add_argument('--game-res-path', default='res/game')
    parser.add_argument('-j', '--jobs', type=int, default=os.cpu_count())
    parser.add_argument('--json', default=None, help='write the full results here')
    parser.add_argument('--timeout', type=int, default=300, help='seconds per replay')
    parser.add_argument('--worker', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        try:
            result = check_replay((args.worker, args.game_res_path))
        except ReplayError as e:
            result = {'replay': os.path.basename(args.worker), 'skipped': e.reason}
        print('RESULT ' + json.dumps(result), flush=True)
        return

    paths = sorted(glob.glob(os.path.join(args.replays, '*.rpy')))
    if args.ids:
        paths = [p for p in paths if any(i in os.path.basename(p) for i in args.ids)]

    # One subprocess per replay: the engine keeps its state in globals, and a crash or hang in
    # one replay must not take the sweep down with it.
    def run(path):
        try:
            out = subprocess.run([sys.executable, __file__, '--worker', path, '--game-res-path', args.game_res_path],
                                 capture_output=True, text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            return {'replay': os.path.basename(path), 'error': f'timeout after {args.timeout}s'}
        if out.returncode != 0:
            return {'replay': os.path.basename(path), 'error': f'exit {out.returncode}: {out.stderr.strip()[-300:]}'}
        lines = [l for l in out.stdout.splitlines() if l.startswith('RESULT ')]
        if not lines:
            return {'replay': os.path.basename(path), 'error': 'no result: ' + out.stdout.strip()[-300:]}
        return json.loads(lines[-1][len('RESULT '):])

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, paths))

    total = synced = 0
    versions = set()
    for r in results:
        if 'error' in r:
            print(f"{r['replay']:16} ERROR {r['error']}")
            continue
        if 'skipped' in r:
            print(f"{r['replay']:16} SKIPPED {r['skipped']}")
            continue
        versions.add(r['data_version'])
        cells = []
        for s in r['stages']:
            total += 1
            synced += s['synced']
            cells.append(f"{s['stage']}:ok" if s['synced'] else f"{s['stage']}:" + ','.join(sorted(s['mismatches'])))
        print(f"{r['replay']:16} {r['difficulty']:8} {r['shot']:8} " + ' | '.join(cells))
    skipped = sum('skipped' in r for r in results)
    print(f"\n{synced}/{total} stages in sync (game data version {', '.join(sorted(versions))})"
          + (f", {skipped} replays skipped (the engine cannot play them)" if skipped else ''))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(results, f, indent=1)
    errors = sum('error' in r for r in results)
    if not paths:
        print(f'no replays found in {args.replays}')
    if not paths or errors or synced != total:
        sys.exit(1)


if __name__ == '__main__':
    main()
