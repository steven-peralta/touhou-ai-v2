"""ctypes binding for the EoSD engine in lib/th06 (built from the EoSD decompilation).

The engine is a process-wide singleton (the game keeps its state in globals), so use one process per
env or replay. Build it with:  cd lib/th06 && premake5 gmake && make -C build config=release th06headless
"""
import ctypes
import os
import sys

import numpy as np

LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib', 'th06')
LIB_NAME = 'libth06headless.dylib' if sys.platform == 'darwin' else 'libth06headless.so'

# th06_step results
IN_GAME, OUT_OF_GAME, EXITED, ERROR = range(4)
MAX_STAGES = 7

# Game button bits (Controller.hpp)
KEY_SHOOT, KEY_BOMB, KEY_FOCUS, KEY_MENU = 1, 2, 4, 8
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_SKIP = 16, 32, 64, 128, 256
INPUT_QUIT = 1 << 16

# Player states
PLAYER_ALIVE, PLAYER_SPAWNING, PLAYER_DEAD, PLAYER_INVULNERABLE = range(4)

# Table sizes in the engine and row layouts of the th06_get_* functions
MAX_BULLETS, MAX_LASERS, MAX_ENEMIES, MAX_ITEMS = 640, 64, 257, 513
BULLET_FIELDS, LASER_FIELDS, ENEMY_FIELDS, ITEM_FIELDS = 13, 8, 6, 3
FRAME_WIDTH, FRAME_HEIGHT = 640, 480


REPLAY_VERSION = 0x102  # the engine is EoSD 1.02h and plays only replays recorded by it


class ReplayError(ValueError):
    """A replay file the engine cannot play; .reason says why."""

    def __init__(self, path, reason):
        super().__init__(f'{os.path.basename(path)}: {reason}')
        self.reason = reason


def replay_problem(path):
    """Why the engine refuses a replay file (it checks the magic, the version and the checksum)."""
    try:
        with open(path, 'rb') as f:
            header = f.read(6)
    except OSError as e:
        return f'cannot read it ({e.strerror})'
    if len(header) < 6 or header[:4] != b'T6RP':
        return 'not an EoSD replay'
    version = int.from_bytes(header[4:6], 'little')
    if version != REPLAY_VERSION:
        return f'recorded by game version {version:#x}, the engine plays {REPLAY_VERSION:#x}'
    return 'damaged (too short or wrong checksum)'


def _struct(fields):
    class Struct(ctypes.Structure):
        _fields_ = fields

        def as_dict(self):
            return {name: getattr(self, name) for name, _ in self._fields_}
    return Struct


_i32, _u32, _f32 = ctypes.c_int32, ctypes.c_uint32, ctypes.c_float

StageEnd = _struct(
    [(name, _i32) for name in ('valid', 'stage', 'frames')]
    + [('score', _u32), ('gui_score', _u32)]
    + [(name, _i32) for name in ('lives', 'bombs', 'power', 'rank', 'sub_rank', 'point_items', 'power_item_count',
                                 'deaths', 'bombs_used', 'graze_in_stage', 'point_items_in_stage')])

State = _struct(
    [('supervisor_state', _i32), ('stage', _i32), ('score', _u32)]
    + [(name, _i32) for name in ('lives', 'bombs', 'power', 'rank', 'deaths', 'bombs_used')]
    + [('player_x', _f32), ('player_y', _f32), ('player_state', _i32), ('replay_frame', _i32)]
    + [(name, _i32) for name in ('misses', 'respawn_timer', 'invulnerable_frames', 'bomb_active', 'graze',
                                 'items_collected', 'point_items', 'msg_active', 'in_retry_menu', 'boss_present')]
    + [('boss_x', _f32), ('boss_y', _f32), ('player_hitbox', _f32), ('frame', _i32), ('input', _i32)]
    + [('boss_life', _f32), ('boss_time_left', _i32), ('spellcard_active', _i32)])


class Engine:
    def __init__(self, game_dir, render=False, lib_path=None):
        lib = self.lib = ctypes.CDLL(lib_path or os.path.join(LIB_DIR, LIB_NAME))
        float_p = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        lib.th06_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.th06_start_replay.argtypes = [ctypes.c_char_p] + [ctypes.c_int] * 5
        lib.th06_start_game.argtypes = [ctypes.c_int] * 6
        lib.th06_step.argtypes = [ctypes.c_ushort]
        lib.th06_stage_end_info.argtypes = [ctypes.c_int, ctypes.POINTER(StageEnd)]
        lib.th06_get_state.argtypes = [ctypes.POINTER(State)]
        lib.th06_set_lives.argtypes = [ctypes.c_int]
        lib.th06_set_bomb_refill.argtypes = [ctypes.c_int]
        for name in ('th06_get_bullets', 'th06_get_lasers', 'th06_get_enemies', 'th06_get_items'):
            getattr(lib, name).argtypes = [float_p, ctypes.c_int]
        lib.th06_read_frame.argtypes = [np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')]
        lib.th06_set_file_override.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.th06_read_game_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.render = render
        result = lib.th06_init(os.path.abspath(game_dir).encode(), int(render))
        if result != 0:
            raise RuntimeError(f'th06_init failed ({result}); see log.txt in {game_dir}')
        self._state = State()
        self._bullets = np.zeros((MAX_BULLETS, BULLET_FIELDS), dtype=np.float32)
        self._lasers = np.zeros((MAX_LASERS, LASER_FIELDS), dtype=np.float32)
        self._enemies = np.zeros((MAX_ENEMIES, ENEMY_FIELDS), dtype=np.float32)
        self._items = np.zeros((MAX_ITEMS, ITEM_FIELDS), dtype=np.float32)

    @property
    def data_version(self):
        return self.lib.th06_data_version()

    def start_replay(self, path, stage, difficulty, shottype, lives, bombs):
        """Play a replay from the given stage. Raises ReplayError for a file the engine cannot play."""
        path = os.path.abspath(path)
        if self.lib.th06_start_replay(path.encode(), stage, difficulty, shottype, lives, bombs) != 0:
            raise ReplayError(path, replay_problem(path))

    def start_game(self, stage, difficulty, shottype, lives=2, bombs=3, seed=-1):
        """Start one stage (1-7) like stage practice. lives = spare lives. The game begins on the next step."""
        self.lib.th06_start_game(stage, difficulty, shottype, lives, bombs, -1 if seed is None else seed & 0xffff)

    def step(self, keys=0):
        return self.lib.th06_step(keys)

    def state(self):
        """The engine's state struct (reused between calls; read the fields you need before stepping)."""
        self.lib.th06_get_state(ctypes.byref(self._state))
        return self._state

    def set_lives(self, lives):
        self.lib.th06_set_lives(lives)

    def set_bomb_refill(self, on):
        """False: a respawn keeps the bomb stock instead of refilling it to 3. start_replay turns it on again."""
        self.lib.th06_set_bomb_refill(int(bool(on)))

    # Entity tables. Each returns a view of a buffer that the next call overwrites.
    def bullets(self):
        return self._bullets[:self.lib.th06_get_bullets(self._bullets, MAX_BULLETS)]

    def lasers(self):
        return self._lasers[:self.lib.th06_get_lasers(self._lasers, MAX_LASERS)]

    def enemies(self):
        return self._enemies[:self.lib.th06_get_enemies(self._enemies, MAX_ENEMIES)]

    def items(self):
        return self._items[:self.lib.th06_get_items(self._items, MAX_ITEMS)]

    def read_input(self):
        """Keyboard state as key bits, plus INPUT_QUIT when the window was closed (rendered mode)."""
        return self.lib.th06_read_input()

    def frame(self):
        """The last drawn frame as (480, 640, 4) RGBA, or None before the first rendered step."""
        pixels = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 4), dtype=np.uint8)
        return pixels if self.lib.th06_read_frame(pixels) == 0 else None

    def set_file_override(self, name, data):
        """Load data in place of the game file name (an archive entry such as 'ecldata1.ecl') from the next
        time the game loads it; None removes the replacement."""
        if data is None:
            self.lib.th06_set_file_override(name.encode(), None, -1)
        else:
            self.lib.th06_set_file_override(name.encode(), bytes(data), len(data))

    def clear_file_overrides(self):
        self.lib.th06_clear_file_overrides()

    def read_game_file(self, name):
        """The contents of a game file (an archive entry name such as 'ecldata1.ecl'), or None."""
        size = self.lib.th06_read_game_file(name.encode(), None, 0)
        if size < 0:
            return None
        buf = ctypes.create_string_buffer(size)
        self.lib.th06_read_game_file(name.encode(), buf, size)
        return buf.raw

    def stage_end(self, stage):
        end = StageEnd()
        self.lib.th06_stage_end_info(stage, ctypes.byref(end))
        return end.as_dict() if end.valid else None
