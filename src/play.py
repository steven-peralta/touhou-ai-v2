"""Play EoSD: launch the full game (title menu, sound, saves) built from lib/th06.

Usage: python src/play.py [--game-res-path res/game] [--fullscreen]

The game keeps its own files in the game directory, as the original does: the config file, score.dat,
log.txt and a replay/ folder. Before launching, this script
  - builds lib/th06/th06 if it is missing,
  - links a Japanese system font into the game directory as msgothic.ttc if the game has no font there
    (the game needs one for menu and dialogue text),
  - sets the config file's windowed flag (or clears it with --fullscreen).
"""
import argparse
import glob
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ENGINE_DIR = os.path.join(ROOT, 'lib', 'th06')
BINARY = os.path.join(ENGINE_DIR, 'th06')
CONFIG_NAME = '東方紅魔郷.cfg'
CONFIG_SIZE = 0x38
COLOR_MODE_OFFSET = 26  # GameConfiguration.colorMode16bit
WINDOWED_OFFSET = 30  # GameConfiguration.windowed
FONT_NAMES = ('msgothic.ttc', 'NotoSansJP-Regular.ttf')
# Japanese-capable system fonts to stand in for MS Gothic, best match first.
SYSTEM_FONTS = (
    '/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc',
    '/System/Library/Fonts/Hiragino Sans GB.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/fonts-japanese-gothic.ttf',
)


def build():
    if not os.path.isdir(os.path.join(ENGINE_DIR, 'build')):
        subprocess.run(['premake5', 'gmake'], cwd=ENGINE_DIR, check=True)
    subprocess.run(['make', '-C', 'build', 'config=release', 'th06', f'-j{os.cpu_count()}'], cwd=ENGINE_DIR,
                   check=True)


def ensure_font(game_dir):
    if any(os.path.exists(os.path.join(game_dir, name)) for name in FONT_NAMES):
        return
    for font in SYSTEM_FONTS:
        if os.path.exists(font):
            os.symlink(font, os.path.join(game_dir, FONT_NAMES[0]))
            print(f'Linked {font} into the game directory as {FONT_NAMES[0]}')
            return
    sys.exit(f'The game needs a Japanese font: put msgothic.ttc or NotoSansJP-Regular.ttf in {game_dir}')


def set_windowed(game_dir, windowed):
    """Flip the windowed byte of an existing config; a missing or foreign one is left for the game to recreate."""
    path = os.path.join(game_dir, CONFIG_NAME)
    if not os.path.exists(path) or os.path.getsize(path) != CONFIG_SIZE:
        if windowed:
            print('No config file yet: the game starts fullscreen the first time. Quit, then run this again '
                  'for a window.')
        return
    with open(path, 'r+b') as f:
        # 0xff is the "pick a colour depth on first launch" marker. The game only replaces it when it
        # exits normally, and rejects a config that still has it, which would undo the windowed flag.
        f.seek(COLOR_MODE_OFFSET)
        if f.read(1) == b'\xff':
            f.seek(COLOR_MODE_OFFSET)
            f.write(b'\x00')  # 32-bit colour, what the game picks itself
        f.seek(WINDOWED_OFFSET)
        f.write(bytes([1 if windowed else 0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--game-res-path', default=os.getenv('GAME_RES_PATH', os.path.join(ROOT, 'res', 'game')))
    parser.add_argument('--fullscreen', action='store_true', help='run fullscreen instead of in a window')
    args = parser.parse_args()

    game_dir = os.path.abspath(args.game_res_path)
    if not glob.glob(os.path.join(game_dir, '紅魔郷*.DAT')):
        sys.exit(f'No game data (紅魔郷CM.DAT, ...) in {game_dir}. The full game needs the original file names.')
    if not os.path.exists(BINARY):
        build()
    ensure_font(game_dir)
    set_windowed(game_dir, not args.fullscreen)

    print('Controls: arrows move, Z shoot/confirm, X bomb/cancel, Shift focus, Ctrl skip dialogue, Esc pause')
    sys.stdout.flush()
    os.chdir(game_dir)  # the game reads and writes its files relative to the working directory
    os.execv(BINARY, [BINARY])


if __name__ == '__main__':
    main()
