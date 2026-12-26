"""Gymnasium env for EoSD on the engine in lib/th06 (see th06_engine.py).

One episode is one stage, started like the game's stage practice (Lunatic, Reimu A). Stage 7 is the
Extra stage, at the game's Extra difficulty and started the same way (full power, the env's lives and
bombs). Stage 0 is a generated stage (stage_gen.py): every episode a new one, drawn from the env's
seeded generator. The
engine keeps its state in globals, so there is one engine per process: every TouhouGym in a process
shares it, and only the env that reset last may step.
"""
import math
import random
import time

import gymnasium
from gymnasium import spaces
import numpy as np

import stage_gen
import th06_engine
from th06_engine import Engine, IN_GAME, PLAYER_DEAD
from gym_utils import closest_entity, bullet_intersects_hitbox, GAME_WIDTH, GAME_HEIGHT

UP = th06_engine.KEY_UP
DOWN = th06_engine.KEY_DOWN
LEFT = th06_engine.KEY_LEFT
RIGHT = th06_engine.KEY_RIGHT
SHOOT = th06_engine.KEY_SHOOT
BOMB = th06_engine.KEY_BOMB
FOCUS = th06_engine.KEY_FOCUS
SKIP = th06_engine.KEY_SKIP
MENU = th06_engine.KEY_MENU

DIRECTIONS = [0, UP, DOWN, LEFT, RIGHT, UP | LEFT, UP | RIGHT, DOWN | LEFT, DOWN | RIGHT]

DIFFICULTY = 3  # Lunatic
EXTRA_STAGE = 7
EXTRA_DIFFICULTY = 4  # the only difficulty the Extra stage has
SHOTTYPE = 0    # Reimu A; 1 = Reimu B, 2 = Marisa A, 3 = Marisa B
START_BOMBS = 3

MAX_BULLETS = 640
MAX_LASERS = 64   # the engine's laser table
MAX_ENEMIES = 64  # the nearest ones, when the engine has more
MAX_ITEMS = 64    # likewise

# hitbox extents (4), remaining lives fraction, bomb stock, invulnerability left, power, deathbomb window left
PLAYER_FEATURES = 9
# present, rel xy, near xy, velocity, hitbox, launching flag, then what the bullet's script will do:
# acceleration (2), has a scheduled direction change, time until it, velocity after it (2), bounces off walls
BULLET_FEATURES = 17
LASER_FEATURES = 11   # present, rel xy, near xy, direction, half width, started, starting, start progress
ENEMY_FEATURES = 5    # present, rel xy, hitbox half sizes
ITEM_FEATURES = 4     # present, rel xy, type
BOSS_FEATURES = 6     # present, rel xy, health bar, spell card active, time left in the phase

VELOCITY_SCALE = 8.0
ACCEL_SCALE = 0.5            # px/frame^2; the launch burst (5/16) is the strongest in the game's scripts
DIR_CHANGE_FRAMES = 120.0    # a scheduled direction change further away than this reads as 1.0
BOSS_TIME_FRAMES = 3600.0    # likewise for a boss phase timer
MAX_POWER = 128.0
DEATHBOMB_FRAMES = 8.0       # the window is 8 frames on the first life of a stage and 6 after a death
NEAR_SCALE = 48.0
HITBOX_SCALE = 32.0

SCORE_REWARD_SCALE = 0.1
HIT_PENALTY = 2.0          # per hit that leaves lives to spare (invincible envs: every hit)
FATAL_HIT_PENALTY = 5.0    # for the hit that ends the episode in envs with finite lives
BOMB_PENALTY = 1.0         # per bomb used
MAX_BOMBS = 8              # the engine caps the stock at 8
INVULNERABLE_FRAMES = 360  # longest invulnerability (ReimuA/MarisaB bombs; respawns grant 240)
INVINCIBLE_LIVES = 8       # engine lives pinned in invincible envs (the engine's own cap, so the HUD can draw it)
# Frames after a bomb ends during which score still pays nothing: its last star items fly in at
# 8 px/frame from anywhere on the 384x448 field.
BOMB_SCORE_GRACE_FRAMES = 75
DANGER_PENALTY_SCALE = 0.1
DANGER_PENALTY_CAP = 5.0

# Reward terms, each summed per episode and reported in the step info dict as reward_<term>.
REWARD_TERMS = ('score', 'hits', 'bomb', 'danger')

LASER_STARTING = 0
LASER_STARTED = 1

# Frame limits for the parts of a stage the env plays through on its own.
PRESPAWN_MAX_FRAMES = 2000   # the empty stretch before the first enemy
DIALOGUE_MAX_FRAMES = 3600   # one dialogue or stage-result script, with skip held

_engine = None
_engine_owner = None
_original_volleys = None  # signatures of the original stages' volleys, which generated stages avoid


def _get_engine(game_path, render):
    global _engine
    if _engine is None:
        _engine = Engine(game_path, render=render)
        if _engine.data_version != 0x102:
            print(f'warning: the game data in {game_path} is version {_engine.data_version:#x}, not 1.02h (0x102); '
                  'stages will differ from the original game. Apply the official 1.02h patch.')
    elif _engine.render != render:
        raise RuntimeError('the engine in this process was already started '
                           + ('with' if _engine.render else 'without') + ' a window; use one process per env')
    return _engine


def keys_to_action(keystate):
    """The action for a set of held keys. Opposite directions resolve as in the game: up beats down, right beats left."""
    direction = 0
    if keystate & UP:
        direction |= UP
    elif keystate & DOWN:
        direction |= DOWN
    if keystate & RIGHT:
        direction |= RIGHT
    elif keystate & LEFT:
        direction |= LEFT
    return np.array([DIRECTIONS.index(direction), int(bool(keystate & SHOOT)), int(bool(keystate & FOCUS)),
                     int(bool(keystate & BOMB))], dtype=np.int64)


def _nearest(rows, max_entities):
    """rows (present, dx, dy, ...) cut down to the max_entities closest to the player."""
    if len(rows) <= max_entities:
        return rows
    return rows[np.argsort(rows[:, 1] ** 2 + rows[:, 2] ** 2, kind='stable')[:max_entities]]


def _entity_rows(rows, max_entities, n_features):
    arr = np.zeros((max_entities, n_features), dtype=np.float32)
    n = min(len(rows), max_entities)
    if n:
        np.clip(rows[:n], -1, 1, out=arr[:n])
    return arr


class TouhouGym(gymnasium.Env):

    def __init__(
            self,
            game_path='./res/game/',
            stage_num=1,
            shottype=SHOTTYPE,
            random_stage=False,
            stages=None,
            fps_limit=-1,
            unlock_fps=True,
            disable_render=False,
            lives=0,
            action_repeat=2,
            hit_penalty=HIT_PENALTY,
            fatal_hit_penalty=FATAL_HIT_PENALTY,
            score_reward_scale=SCORE_REWARD_SCALE,
            score_reward_cap=None,
            danger_weighted_score=False,
            bomb_penalty=BOMB_PENALTY,
            bomb_refill=False,
            generated_hosts=None,
            generated_seed=None,
            generated_difficulty=1.0,
    ):
        """
        shottype: the character and shot the env plays: 0 Reimu A (what the models are trained with),
        1 Reimu B, 2 Marisa A, 3 Marisa B. The characters differ in speed and shot, not in the hitbox.

        lives: hits the episode survives before it ends. 0 = invincible (the episode never ends on a
        hit), 1 = mortal (the first hit ends it), N = the N-th hit ends it. Each hit that leaves
        lives to spare costs hit_penalty; the hit that ends the episode costs fatal_hit_penalty.

        bomb_refill: False = an episode has one bomb stock, the 3 it starts with plus the bomb items it
        picks up, whatever the lives budget: a hit does not bring bombs back. That is what a one-life
        episode (the eval) has, so invincible envs train on the same budget. True = the game's rule, the
        stock is set to 3 at every respawn; an invincible env then has 3 more bombs after each hit.

        disable_render: run without a window. With a window, fps_limit paces the game unless unlock_fps.

        stage_num / stages: 1-6 are the game's stages, 0 (stage_gen.GENERATED_STAGE) a generated stage, a
        new one every episode, on a host stage drawn from generated_hosts (default 1-6); generated_seed
        fixes which one (the stage_seed of an episode's info).
        generated_difficulty: how hard generated stages are (stage_gen.difficulty_scales; 1.0 = the easiest
        setting they were first made with). A (low, high) pair draws each episode's from that range.
        """
        self.disable_render = disable_render
        self.shottype = int(shottype)
        if not 0 <= self.shottype <= 3:
            raise ValueError(f'shottype {shottype}: 0 Reimu A, 1 Reimu B, 2 Marisa A, 3 Marisa B')
        self.lives = int(lives)
        self.render_mode = 'rgb_array'
        self.frame_time = 1.0 / fps_limit if fps_limit and fps_limit > 0 and not unlock_fps else 0.0
        self.next_frame_time = 0.0

        self.action_repeat = action_repeat
        self.hit_penalty = hit_penalty
        self.fatal_hit_penalty = fatal_hit_penalty
        self.score_reward_scale = score_reward_scale
        self.score_reward_cap = score_reward_cap
        self.danger_weighted_score = danger_weighted_score
        self.bomb_penalty = bomb_penalty
        self.bomb_refill = bool(bomb_refill)
        self.expected_lives = self._initial_lives()

        def box(*shape):
            return spaces.Box(low=-1, high=1, shape=shape, dtype=np.float32)

        self.observation_space = spaces.Dict({
            'game_player': box(PLAYER_FEATURES),
            'game_boss': box(BOSS_FEATURES),
            'game_closest_bullet': box(BULLET_FEATURES),
            'game_closest_item': box(ITEM_FEATURES),
            'game_closest_enemy': box(ENEMY_FEATURES),
            'pife_game_bullets': box(MAX_BULLETS, BULLET_FEATURES),
            'pife_game_lasers': box(MAX_LASERS, LASER_FEATURES),
            'pife_game_enemies': box(MAX_ENEMIES, ENEMY_FEATURES),
            'pife_game_items': box(MAX_ITEMS, ITEM_FEATURES),
        })

        # [direction(9: neutral/up/down/left/right/diagonals), shoot(2), focus(2), bomb(2)]
        self.action_space = spaces.MultiDiscrete([len(DIRECTIONS), 2, 2, 2])

        self.random_stage = random_stage
        self.stages = stages
        if stages:
            self.stage_num = random.choice(stages)
        elif random_stage:
            self.stage_num = random.randint(1, 6)
        else:
            self.stage_num = stage_num

        self.generated_hosts = tuple(generated_hosts) if generated_hosts else stage_gen.HOST_STAGES
        self.generated_seed = generated_seed
        if isinstance(generated_difficulty, (int, float)):
            generated_difficulty = (generated_difficulty, generated_difficulty)
        self.generated_difficulty = (float(generated_difficulty[0]), float(generated_difficulty[1]))
        self.generated = None  # the GeneratedStage being played, if any
        self.quit_requested = False
        # False while something else owns the game's lives (replay playback, see replay_demos.py)
        self.control_lives = True
        self.engine = _get_engine(game_path, render=not disable_render)
        self._reset_counters(None)

    # --- engine driving ---

    def _reset_counters(self, state):
        self.current_score = state.score if state else 0
        self.last_graze = state.graze if state else 0
        self.last_items = state.items_collected if state else 0
        self.last_bombs_used = state.bombs_used if state else 0
        self.last_miss = state.misses if state else 0
        self.episode_hits = 0
        self.episode_bombs = 0
        self.bomb_score_grace = 0
        self.episode_frames = 0
        self.episode_items = 0
        self.episode_reward = self._zero_terms()
        self.step_reward = self._zero_terms()

    def _run_frame(self, keys, pace=True):
        """Advance one game frame. Returns True while the stage is still running."""
        if _engine_owner is not self:
            raise RuntimeError('another TouhouGym in this process has reset the engine; use one process per env')
        if not self.disable_render:
            # keep the window responsive; ESC or closing it asks whoever drives the env to stop
            if self.engine.read_input() & (th06_engine.INPUT_QUIT | MENU):
                self.quit_requested = True
            if pace and self.frame_time:
                now = time.perf_counter()
                if now < self.next_frame_time:
                    time.sleep(self.next_frame_time - now)
                self.next_frame_time = max(self.next_frame_time, now - self.frame_time) + self.frame_time
        return self.engine.step(keys) == IN_GAME

    def _skip_dialogue(self):
        """Play through a dialogue or stage-result script with skip held. Returns False if the stage ended."""
        for _ in range(DIALOGUE_MAX_FRAMES):
            if not self.engine.state().msg_active:
                break
            if not self._run_frame(SKIP, pace=False):
                return False
        return True

    def _reset(self, seed=None):
        global _engine_owner
        _engine_owner = self
        if self.stages:
            self.stage_num = random.choice(self.stages)
        elif self.random_stage:
            self.stage_num = random.randint(1, 6)

        # A budget of N hits is N - 1 spare lives. The engine shows them on the HUD and takes one at
        # each respawn; the env ends the episode on the hit that finds none left (see _frame_reward).
        self.expected_lives = self._initial_lives()
        if seed is None:
            seed = int(self.np_random.integers(0, 1 << 16))
        game_stage = self._load_stage()
        self.engine.set_bomb_refill(self.bomb_refill)
        difficulty = EXTRA_DIFFICULTY if game_stage == EXTRA_STAGE else DIFFICULTY
        self.engine.start_game(game_stage, difficulty, self.shottype, lives=self.expected_lives, bombs=START_BOMBS,
                               seed=seed)

        # Fast-forward past the empty stretch before the first enemy
        for _ in range(PRESPAWN_MAX_FRAMES):
            if not self._run_frame(0, pace=False):
                raise RuntimeError(f'stage {self.stage_num} ended before it started; check the game data in the '
                                   'game directory (log.txt there has the engine\'s error)')
            if len(self.engine.enemies()) or len(self.engine.bullets()):
                break

        self._reset_counters(self.engine.state())
        self.next_frame_time = time.perf_counter()

    def _load_stage(self):
        """Put a generated stage in place of its host's scripts (or remove the last one); returns the stage
        number to start."""
        global _original_volleys
        if self.stage_num != stage_gen.GENERATED_STAGE:
            if self.generated is not None:
                self.engine.clear_file_overrides()
                self.generated = None
            return self.stage_num
        if _original_volleys is None:
            _original_volleys = stage_gen.original_volley_signatures(
                self.engine.read_game_file(f'ecldata{s}.ecl') for s in range(1, 8))
        stage_seed = int(self.np_random.integers(0, 1 << 31)) if self.generated_seed is None else self.generated_seed
        low, high = self.generated_difficulty
        # drawn after the stage seed, so a fixed difficulty leaves the env's sequence of stages as it was
        difficulty = low if high <= low else round(float(self.np_random.uniform(low, high)), 2)
        self.generated = stage_gen.generate_stage(stage_seed, self.generated_hosts, _original_volleys, difficulty)
        self.engine.clear_file_overrides()
        self.engine.set_file_override(self.generated.ecl_name, self.generated.ecl)
        self.engine.set_file_override(self.generated.msg_name, self.generated.msg)
        return self.generated.host

    @staticmethod
    def _zero_terms():
        return {term: 0.0 for term in REWARD_TERMS}

    def _initial_lives(self):
        return INVINCIBLE_LIVES if self.lives <= 0 else self.lives - 1

    def _lives_fraction(self):
        """Remaining hits the episode survives, as a fraction of the budget (1.0 when invincible)."""
        if self.lives <= 0:
            return 1.0
        return max(self.expected_lives + 1, 0) / self.lives

    # --- observation ---

    def _get_obs(self):
        state = self.engine.state()
        px, py, h = state.player_x, state.player_y, state.player_hitbox
        player_np = np.array(
            [(px + h) / GAME_WIDTH, (px - h) / GAME_WIDTH,
             (py + h) / GAME_HEIGHT, (py - h) / GAME_HEIGHT,
             self._lives_fraction(),
             state.bombs / MAX_BOMBS,
             min(state.invulnerable_frames / INVULNERABLE_FRAMES, 1.0),
             min(state.power / MAX_POWER, 1.0),
             # just hit: a bomb in the next few frames cancels the death
             min(state.respawn_timer / DEATHBOMB_FRAMES, 1.0) if state.player_state == PLAYER_DEAD else 0.0],
            dtype=np.float32)

        def rel_near(x, y):
            dx, dy = x - px, y - py
            return dx / GAME_WIDTH, dy / GAME_HEIGHT, dx / NEAR_SCALE, dy / NEAR_SCALE

        ones = lambda rows: np.ones(len(rows), dtype=np.float32)

        # bullets: x, y, vx, vy, half width, half height, spawning, ax, ay, frames to the next direction
        # change (-1 = none), vx and vy after it, bounces
        b = self.engine.bullets()
        turns = b[:, 9] >= 0
        bullets_np = _entity_rows(np.column_stack((
            ones(b), *rel_near(b[:, 0], b[:, 1]), b[:, 2] / VELOCITY_SCALE, b[:, 3] / VELOCITY_SCALE,
            b[:, 4] / HITBOX_SCALE, b[:, 5] / HITBOX_SCALE, b[:, 6],
            b[:, 7] / ACCEL_SCALE, b[:, 8] / ACCEL_SCALE, turns, np.where(turns, b[:, 9] / DIR_CHANGE_FRAMES, 0.0),
            b[:, 10] / VELOCITY_SCALE, b[:, 11] / VELOCITY_SCALE, b[:, 12])), MAX_BULLETS, BULLET_FEATURES)

        # lasers: origin x, origin y, angle, start offset, end offset, half width, state, start progress.
        # The row describes the point of the beam closest to the player.
        l = self.engine.lasers()
        cos, sin = np.cos(l[:, 2]), np.sin(l[:, 2])
        along = np.clip((px - l[:, 0]) * cos + (py - l[:, 1]) * sin, l[:, 3], np.maximum(l[:, 3], l[:, 4]))
        lasers_np = _entity_rows(np.column_stack((
            ones(l), *rel_near(l[:, 0] + along * cos, l[:, 1] + along * sin), cos, sin, l[:, 5] / HITBOX_SCALE,
            l[:, 6] == LASER_STARTED, l[:, 6] == LASER_STARTING, l[:, 7])), MAX_LASERS, LASER_FEATURES)

        # enemies: x, y, half width, half height, is boss, life
        e = self.engine.enemies()
        enemies_np = _entity_rows(_nearest(np.column_stack((
            ones(e), *rel_near(e[:, 0], e[:, 1])[:2], e[:, 2] / HITBOX_SCALE, e[:, 3] / HITBOX_SCALE)),
            MAX_ENEMIES), MAX_ENEMIES, ENEMY_FEATURES)

        # items: x, y, type
        i = self.engine.items()
        items_np = _entity_rows(_nearest(np.column_stack((
            ones(i), *rel_near(i[:, 0], i[:, 1])[:2], i[:, 2] / 6.0)), MAX_ITEMS), MAX_ITEMS, ITEM_FEATURES)

        if state.boss_present:
            time_left = state.boss_time_left / BOSS_TIME_FRAMES if state.boss_time_left >= 0 else 1.0
            boss_np = np.clip(np.array(
                (1.0, *rel_near(state.boss_x, state.boss_y)[:2], state.boss_life, state.spellcard_active, time_left),
                dtype=np.float32), -1, 1)
        else:
            boss_np = np.zeros(BOSS_FEATURES, dtype=np.float32)

        return {
            'game_player': player_np,
            'game_boss': boss_np,
            'game_closest_bullet': closest_entity(bullets_np),
            'game_closest_item': closest_entity(items_np),
            'game_closest_enemy': closest_entity(enemies_np),
            'pife_game_bullets': bullets_np,
            'pife_game_lasers': lasers_np,
            'pife_game_enemies': enemies_np,
            'pife_game_items': items_np
        }

    def render(self):
        """The last drawn frame as (480, 640, 4) RGBA, or None without a window."""
        if self.disable_render:
            return None
        return self.engine.frame()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset(seed)
        return self._get_obs(), {}

    # --- reward ---

    def _frame_reward(self):
        """Compute this frame's reward and return (reward, terminated).

        Each term is also accumulated into self.step_reward (reset every agent step) and
        self.episode_reward (reset every episode), keyed by REWARD_TERMS.
        """
        terminated = False
        state = self.engine.state()
        terms = self._zero_terms()

        # A hit counts once the death is committed, i.e. when the deathbomb window passed without a
        # bomb. The env tracks the budget in expected_lives (spare lives; -1 after the fatal hit, so
        # the lives fraction reads 0).
        was_hit = state.misses > self.last_miss
        self.last_miss = state.misses
        fatal = was_hit and self.lives > 0 and self.expected_lives <= 0
        if was_hit and self.lives > 0:
            self.expected_lives -= 1
        if not self.control_lives:
            pass
        elif self.lives <= 0:
            self.engine.set_lives(INVINCIBLE_LIVES)
        else:
            # Extends and 1ups never add to the budget. The engine takes the life at the respawn,
            # 30 frames after the hit, so until then it holds one more than the env's count. The
            # episode ends on the fatal hit, before the engine would find no life to respawn with.
            pending = 1 if state.player_state == PLAYER_DEAD and not fatal else 0
            self.engine.set_lives(min(state.lives, max(self.expected_lives, 0) + pending))

        # Normalized score delta as base reward, with graze contribution removed
        score_delta = state.score - self.current_score
        graze_delta = state.graze - self.last_graze
        self.current_score = state.score
        self.last_graze = state.graze

        # Gradient bullet danger
        px, py = state.player_x, state.player_y
        bullets = self.engine.bullets()
        danger_score = 0.0
        if len(bullets):
            valid_hits, dists = bullet_intersects_hitbox(px, py, state.player_hitbox, bullets)
            if np.any(valid_hits):
                danger_score = float(np.sum(1.0 / (dists[valid_hits] + 1.0)))
                terms['danger'] = -DANGER_PENALTY_SCALE * min(danger_score, DANGER_PENALTY_CAP)

        real_score_delta = score_delta - (graze_delta * 500)
        score_term = self.score_reward_scale * math.log1p(max(real_score_delta, 0) / 1000.0)
        if self.score_reward_cap is not None:
            score_term = min(score_term, self.score_reward_cap)
        if self.danger_weighted_score:
            # pay less for pickups made under fire
            score_term *= 1.0 - min(danger_score, 1.0)
        # A bomb's star items and kills would otherwise pay back its penalty; the last stars
        # arrive after the bomb has ended.
        if state.bomb_active:
            self.bomb_score_grace = BOMB_SCORE_GRACE_FRAMES
        elif self.bomb_score_grace > 0:
            self.bomb_score_grace -= 1
        if state.bomb_active or self.bomb_score_grace > 0:
            score_term = 0.0
        terms['score'] = score_term

        # Item pickups
        self.episode_items += state.items_collected - self.last_items
        self.last_items = state.items_collected

        # Hit handling: the hit that uses up the last life ends the episode
        if was_hit:
            self.episode_hits += 1
            if fatal:
                terms['hits'] = -self.fatal_hit_penalty
                terminated = True
            else:
                terms['hits'] = -self.hit_penalty

        # Bomb cost, on top of the stock being limited (see bomb_refill)
        bombs = state.bombs_used - self.last_bombs_used
        self.last_bombs_used = state.bombs_used
        if bombs > 0:
            self.episode_bombs += bombs
            terms['bomb'] = -self.bomb_penalty * bombs

        reward = 0.0
        for term, value in terms.items():
            value = float(value)
            reward += value
            self.step_reward[term] += value
            self.episode_reward[term] += value

        return reward, terminated

    def step(self, action):
        direction, shoot, focus, bomb = action
        keystate = DIRECTIONS[direction]
        if shoot: keystate |= SHOOT
        if focus: keystate |= FOCUS
        if bomb: keystate |= BOMB

        reward = 0.0
        terminated = False
        cleared = False
        self.step_reward = self._zero_terms()

        for _ in range(self.action_repeat):
            # The stage runs until its end-of-stage script hands control back to the game; dialogue
            # and the stage results are played through with skip held and are not agent frames.
            running = self._run_frame(keystate) and self._skip_dialogue()

            self.episode_frames += 1
            frame_reward, died = self._frame_reward()
            reward += frame_reward
            if not running and not died:
                cleared = True
            terminated = died or not running
            if terminated or self.quit_requested:
                break

        score = self.engine.state().score
        info = {
            'quit': self.quit_requested,
            'hits': self.episode_hits,
            'bombs': self.episode_bombs,
            'score': score,
            'cleared': int(cleared),
            'frames': self.episode_frames,
            'items': self.episode_items,
            'score_per_life': score / (self.episode_hits + 1),
            # episode tags for per-stage / per-env-type aggregation
            'stage': self.stage_num,
            'lives': self.lives,
            # generated stages (stage 0): the stage's seed (stage_gen.generate_stage) and its host stage
            'stage_seed': self.generated.seed if self.generated else -1,
            'host_stage': self.generated.host if self.generated else self.stage_num,
            'stage_difficulty': self.generated.description['difficulty'] if self.generated else 0.0,
            # this step's reward broken down by term
            'step_reward': dict(self.step_reward),
        }
        # per-episode sums of each reward term (sum over terms == episode return)
        for term in REWARD_TERMS:
            info[f'reward_{term}'] = self.episode_reward[term]

        return self._get_obs(), reward, terminated, False, info

    def human_action(self):
        """The action the keyboard is asking for (window only). ESC or closing the window sets quit."""
        keystate = self.engine.read_input()
        if keystate & (MENU | th06_engine.INPUT_QUIT):
            self.quit_requested = True
        return keys_to_action(keystate)

    def close(self):
        pass
