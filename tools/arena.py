"""Local arena: plays wrestling games between controllers with Webots R2023b, the way the official runner does
(fast mode, no rendering, CI=true), and prints who won.

Usage:
  python tools/arena.py                         # our participant vs every demo controller, both sides
  python tools/arena.py --opponents eve fatima --repeat 3
  python tools/arena.py --red bob --blue charlie
  python tools/arena.py --opponents fatima --record   # also saves HTML animations in .arena/animations

The demo controllers (github.com/cyberbotics/wrestling-<name>) are cloned into .arena/demos on first use.
Games are run from a copy of the project in .arena/project, so the repository itself is never modified.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARENA = REPO / '.arena'
PROJECT = ARENA / 'project'
DEMOS = ['alice', 'bob', 'charlie', 'david', 'eve', 'fatima']
WEBOTS_HOME = Path(os.environ.get('WEBOTS_HOME', Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'Webots'))
WEBOTS = WEBOTS_HOME / 'msys64' / 'mingw64' / 'bin' / 'webots.exe'


def fetch_demos():
    for name in DEMOS:
        target = ARENA / 'demos' / name
        if not target.exists():
            subprocess.run(['git', 'clone', '--quiet', '--depth', '1',
                            f'https://github.com/cyberbotics/wrestling-{name}.git', str(target)], check=True)


def build_project():
    """Copies the repository and the demo controllers into .arena/project."""
    if PROJECT.exists():
        shutil.rmtree(PROJECT)
    for folder in ['worlds', 'protos', 'plugins', 'controllers']:
        shutil.copytree(REPO / folder, PROJECT / folder)
    for name in DEMOS:
        source = ARENA / 'demos' / name / 'controllers' / 'participant'
        target = PROJECT / 'controllers' / name
        shutil.copytree(source, target, ignore=shutil.ignore_patterns('participant.json'))
        (target / 'participant.py').rename(target / f'{name}.py')
    # The official referee pauses the simulation at the end of a CI game: make it quit instead so that Webots
    # exits and flushes its output, and optionally record an HTML animation of the game.
    referee = PROJECT / 'controllers' / 'referee' / 'referee.py'
    code = referee.read_text(encoding='utf-8')
    patches = [
        ('referee.simulationSetMode(referee.SIMULATION_MODE_PAUSE)', 'referee.simulationQuit(0)'),
        ("        coverage_labels = [''] * 2\n",
         "        coverage_labels = [''] * 2\n"
         "        if os.environ.get('ARENA_RECORD'):\n"
         "            self.animationStartRecording(os.environ['ARENA_RECORD'])\n"),
    ]
    for old, new in patches:
        assert old in code, f'referee.py changed, cannot patch: {old!r}'
        code = code.replace(old, new)
    referee.write_text(code, encoding='utf-8')


def run_game(index, red, blue, record=None, timeout=900):
    world = (PROJECT / 'worlds' / 'wrestling.wbt').read_text(encoding='utf-8')
    world = world.replace('controller "participant"', f'controller "{red}"')
    world = world.replace('controller "opponent"', f'controller "{blue}"')
    world_file = PROJECT / 'worlds' / f'arena_{index:02d}.wbt'
    world_file.write_text(world, encoding='utf-8')
    env = dict(os.environ, CI='true', PARTICIPANT_NAME=red, OPPONENT_NAME=blue)
    if record:
        env['ARENA_RECORD'] = str(record)
    command = [str(WEBOTS), '--mode=fast', '--no-rendering', '--batch', '--minimize', '--stdout', '--stderr',
               str(world_file)]
    start = time.time()
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(process.pid)], capture_output=True)
        output, _ = process.communicate()
    output = output.decode('utf-8', errors='replace')
    if record and record.exists():  # Webots writes absolute paths in the HTML file, make them relative
        html = record.read_text(encoding='utf-8')
        record.write_text(html.replace(str(record.parent) + os.sep, ''), encoding='utf-8')
    result = {'red': red, 'blue': blue, 'seconds': round(time.time() - start)}
    coverage = re.search(r'(Red|Blue) wins coverage: ([\d.]+) >=? ([\d.]+)', output)
    if 'Red is KO' in output:
        result.update(winner=blue, reason='KO of red')
    elif 'Blue is KO' in output:
        result.update(winner=red, reason='KO of blue')
    elif coverage:
        winner = red if coverage.group(1) == 'Red' else blue
        result.update(winner=winner, reason=f'coverage {float(coverage.group(2)):.2f} vs {float(coverage.group(3)):.2f}')
    else:
        result.update(winner=None, reason='no result (timeout or crash, see .arena/logs)')
    log_dir = ARENA / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f'{index:02d}_{red}_vs_{blue}.txt').write_text(output, encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--red', help='controller playing red (with --blue: play a single pairing)')
    parser.add_argument('--blue', help='controller playing blue')
    parser.add_argument('--ours', default='participant', help='our controller (default: participant)')
    parser.add_argument('--opponents', nargs='+', default=DEMOS, help='opponents (default: all demos)')
    parser.add_argument('--repeat', type=int, default=1, help='games per pairing and side')
    parser.add_argument('--record', action='store_true', help='save HTML animations in .arena/animations')
    parser.add_argument('--jobs', type=int, default=3, help='games played in parallel (default: 3)')
    args = parser.parse_args()
    if not WEBOTS.exists():
        sys.exit(f'Webots not found: {WEBOTS} (set WEBOTS_HOME)')
    fetch_demos()
    build_project()
    if args.red and args.blue:
        games = [(args.red, args.blue)] * args.repeat
    else:
        games = [pair for opponent in args.opponents for pair in [(args.ours, opponent), (opponent, args.ours)]]
        games = [game for game in games for _ in range(args.repeat)]
    if args.record:
        (ARENA / 'animations').mkdir(parents=True, exist_ok=True)

    def play(index):
        red, blue = games[index - 1]
        record = ARENA / 'animations' / f'{index:02d}_{red}_vs_{blue}.html' if args.record else None
        result = run_game(index, red, blue, record)
        print(f"[{index}/{len(games)}] red={red:12} blue={blue:12} winner={str(result['winner']):12} "
              f"({result['reason']}, {result['seconds']} s)", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        results = list(executor.map(play, range(1, len(games) + 1)))
    (ARENA / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    if not (args.red and args.blue):
        wins = sum(1 for r in results if r['winner'] == args.ours)
        print(f'{args.ours} won {wins}/{len(results)} games')


if __name__ == '__main__':
    main()
