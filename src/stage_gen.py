"""Randomly generated stages: enemies and bosses of the original game firing new patterns.

A generated stage is an ECL file (see ecl.py) that the engine loads in place of a host stage's own (the
th06_set_file_override hook), plus a MSG file whose only script ends the stage. The host stage (1-6)
supplies the background, the enemy and boss sprites and the starting power; everything that moves or
shoots is new:

- fairy waves: an enemy kind from the host stage's pool, a formation, a flight path and a pattern;
- an optional midboss and a boss from the host stage's pool, each with phases (non-spells and spell
  cards) of layered patterns, life bars and timers like the game's.

Patterns are built from the game's own bullet instructions (rings, fans, random sprays, lasers and the
bullet effects: acceleration, curving, delayed turns, bouncing) with random parameters, so the bullets
behave like the game's and the observation describes them the same way, but no volley is copied:
generate_stage() re-rolls any volley whose shape matches one in the original scripts when it is given
their signatures (original_volley_signatures()).

A difficulty (difficulty_scales) above 1 makes all of this denser, faster and longer, and brings in the
heavy families (HEAVY_FAMILIES), more boss phases and stages that are mostly their boss: what the game's
last stages do and its first five hardly show.

Everything follows from the seed: generate_stage(seed) always gives the same stage, and the env seeds
the game's own generator separately, as for the real stages.

    python src/stage_gen.py --seed 3                 # describe the stage
    python src/stage_gen.py --seed 3 --simulate      # run it headless without input, report what happened
    python src/stage_gen.py --seed 3 --watch         # play it in the game window (arrows, Z, X, shift)
    python src/stage_gen.py --check 20               # self-test on seeds 0-19
    python src/stage_gen.py --profile 32             # the real stages' bullets against generated ones'
"""
import argparse
import math
import random
from dataclasses import dataclass, field

import ecl
from ecl import (Sub, Timeline, VAR_F0, VAR_F1, VAR_F2, VAR_F3, VAR_SELF_X, VAR_I0, VAR_PLAYER_ANGLE,
                 BULLET_ACCEL, BULLET_CURVE, BULLET_TURN_RELATIVE, BULLET_TURN_AIMED, BULLET_TURN_ABSOLUTE,
                 BULLET_BOUNCE, BULLET_BOUNCE_NO_BOTTOM, BULLET_SPAWN_FAST, BULLET_SPAWN_NORMAL)

PI = math.pi
FIELD_W, FIELD_H = 384.0, 448.0
CENTER_X = FIELD_W / 2

GENERATED_STAGE = 0  # the stage number envs and logs use for generated stages
HOST_STAGES = (1, 2, 3, 4, 5, 6)

POWER_PER_DIFFICULTY = 0.25
COUNT_PER_DIFFICULTY = 0.25
TEMPO_PER_DIFFICULTY = 0.4
LIFE_PER_DIFFICULTY = 1.0
TIMER_PER_DIFFICULTY = 0.5
LENGTH_PER_DIFFICULTY = 0.4
GAP_PER_DIFFICULTY = 0.4
HEAVY_PER_DIFFICULTY = 0.5    # the heavy families' weight: 0 at difficulty 1, full from difficulty 3
HEAVY_SHARE = 0.6             # at full weight, this share of the patterns is drawn from the heavy families
PHASES_PER_DIFFICULTY = 1.5   # extra boss phases: 0 at difficulty 1, 3 at difficulty 3, at most 4
BOSS_STAGE_SHARE = 0.4        # at full heavy weight, this share of the stages has only a short fairy part


def difficulty_scales(difficulty):
    """What a difficulty stretches, each as a factor that is 1.0 at difficulty 1.0 (the stage of a seed is
    then exactly what it was before there was a difficulty). Above 1 the patterns get faster bullets and
    wider ranges (power), more bullets in every volley (count) and shorter rests between their cycles
    (tempo), the bosses more life and more time per phase, the fairy part gets longer and its waves closer
    together; below 1 the reverse. Above 1 the stage also draws from the heavy pattern families (heavy is the
    chance weight, see HEAVY_FAMILIES) and the boss fights more phases of less life each (phases)."""
    x = float(difficulty) - 1.0
    return dict(heavy=min(max(HEAVY_PER_DIFFICULTY * x, 0.0), 1.0),
                phases=min(max(int(round(PHASES_PER_DIFFICULTY * x)), 0), 4),
                power=min(max(1.0 + POWER_PER_DIFFICULTY * x, 0.4), 2.2),
                count=min(max(1.0 + COUNT_PER_DIFFICULTY * x, 0.5), 2.0),
                tempo=min(max(1.0 + TEMPO_PER_DIFFICULTY * x, 0.5), 3.0),
                life=max(1.0 + LIFE_PER_DIFFICULTY * x, 0.4),
                timer=max(1.0 + TIMER_PER_DIFFICULTY * x, 0.6),
                length=max(1.0 + LENGTH_PER_DIFFICULTY * x, 0.5),
                gap=max(1.0 + GAP_PER_DIFFICULTY * x, 0.5))

ITEM_RANDOM, ITEM_NONE, ITEM_POWER, ITEM_POINT, ITEM_POWER_BIG = -1, -2, 0, 1, 2
# A spell card's aura is three effects, and an enemy holds 12 for its whole life (Enemy::effectArray; one more
# crashes the engine): the first four cards of a boss get the aura.
MAX_CARD_AURAS = 4


# --- the pool: what each host stage can draw (anm script indices and hitboxes from its own scripts) ---

@dataclass(frozen=True)
class EnemyKind:
    anm: int            # anmsetmain script (stage enemy ANM)
    size: float         # hitbox side
    death: tuple = (1, 3, 0)
    big: bool = False   # a big fairy: more life, a heavier pattern


@dataclass(frozen=True)
class BossKind:
    name: str
    poses: tuple = None   # anmsetposes (default, far left, far right, left, right), or
    anm: int = None       # a single anmsetmain script
    hitbox: tuple = (48.0, 56.0)
    card_sprite: int = None  # spell card portrait; None = no spell cards (the midboss-only characters)


_FAIRY = (1, 3, 0)
_BIG = (0, 3, 0)
POOL = {
    1: ([EnemyKind(0, 28, _FAIRY), EnemyKind(3, 28, _BIG, big=True)],
        [BossKind('Rumia', poses=(128, 131, 132, 129, 130), card_sprite=2)]),
    2: ([EnemyKind(12, 16, _FAIRY), EnemyKind(0, 28, _FAIRY), EnemyKind(8, 22, _FAIRY), EnemyKind(9, 22, _FAIRY),
         EnemyKind(10, 22, _FAIRY), EnemyKind(11, 22, _FAIRY), EnemyKind(13, 28, _BIG, big=True),
         EnemyKind(14, 28, _BIG, big=True), EnemyKind(3, 28, _BIG, big=True)],
        [BossKind('Daiyousei', anm=64, hitbox=(45.0, 56.0)),
         BossKind('Cirno', poses=(128, 129, 130, 129, 130), card_sprite=0)]),
    3: ([EnemyKind(13, 28), EnemyKind(15, 28), EnemyKind(0, 28), EnemyKind(16, 28, big=True),
         EnemyKind(14, 28, big=True)],
        [BossKind('Meiling', anm=64, hitbox=(56.0, 56.0), card_sprite=0)]),
    4: ([EnemyKind(8, 28), EnemyKind(12, 28), EnemyKind(13, 28, big=True), EnemyKind(10, 28),
         EnemyKind(14, 28, big=True)],
        [BossKind('Koakuma', anm=64, hitbox=(40.0, 56.0)),
         BossKind('Patchouli', poses=(65, 69, 70, 67, 68), card_sprite=1)]),
    5: ([EnemyKind(10, 28), EnemyKind(12, 28), EnemyKind(11, 28, big=True)],
        [BossKind('Sakuya', poses=(128, 131, 132, 129, 130), hitbox=(56.0, 56.0), card_sprite=2)]),
    6: ([EnemyKind(8, 28), EnemyKind(9, 28), EnemyKind(11, 28, big=True)],
        [BossKind('Sakuya', poses=(128, 131, 132, 129, 130), hitbox=(56.0, 56.0), card_sprite=1),
         BossKind('Remilia', poses=(160, 163, 164, 161, 162), hitbox=(56.0, 56.0), card_sprite=2)]),
}

# Bullet sprites (etama, BulletManager templates 0-9) and the colours each has
SMALL_SPRITES = (0, 1, 2, 3, 4, 5)   # <= 16 px: 16 colours
LARGE_SPRITES = (6, 7, 8)            # 32 px: 7 colours
HUGE_SPRITE = 9                      # 4 colours


def sprite_colors(sprite):
    return 16 if sprite < 6 else 7 if sprite < 9 else 4


# --- patterns ---

@dataclass
class Event:
    t: int
    name: str
    args: tuple


@dataclass
class Pattern:
    """One cycle of a pattern: events at times in [0, cycle). angle 'F' arguments are offsets from the
    enemy's drift angle (VAR_F0); emit() turns them into instructions."""
    family: str
    cycle: int
    events: list = field(default_factory=list)
    bullets: int = 0        # bullets per cycle (for the density budget)
    params: dict = field(default_factory=dict)

    def rate(self):
        return self.bullets * 60.0 / self.cycle


BULLET_OPS = ('bulletfanaimed', 'bulletfan', 'bulletcircleaimed', 'bulletcircle', 'bulletoffsetcircleaimed',
              'bulletoffsetcircle', 'bulletrandomangle', 'bulletrandomspeed', 'bulletrandom')
_REL_ANGLE = 'rel'   # marks a bullet whose angle1 is relative to the drift angle


class PatternMaker:
    """Pattern families. power ~ 1 for a fairy, 2-3 for boss layers; it scales counts and speeds."""

    def __init__(self, rng, forbidden=frozenset(), count=1.0, tempo=1.0, heavy=0.0):
        self.rng = rng
        self.forbidden = forbidden
        self.rerolls = 0
        self.count = count   # multiplies the bullets of every volley
        self.tempo = tempo   # divides the rest between two cycles of a pattern
        self.heavy = heavy   # 0..1: how often a pattern comes from the heavy families

    # helpers
    def _sprite(self, large_ok=True):
        r = self.rng
        sprite = r.choice(SMALL_SPRITES + (LARGE_SPRITES if large_ok and r.random() < 0.25 else ()))
        return sprite, r.randrange(sprite_colors(sprite))

    def _spawn_flag(self):
        return self.rng.choice((BULLET_SPAWN_FAST, BULLET_SPAWN_NORMAL))

    def _bullet(self, op, sprite, color, c1, c2, s1, s2, a1, a2, flags, rel=False):
        """A bullet event, re-rolled (counts nudged) while its shape matches an original volley."""
        if self.count != 1.0:
            c1 = max(1, round(c1 * self.count))
        for _ in range(8):
            if bullet_signature(op, sprite, c1, c2, s1, s2, a2, flags) not in self.forbidden:
                break
            self.rerolls += 1
            c1 = c1 + 1 if c1 < 60 else c1 - 1
            s1 = round(s1 + 0.15, 3)
        args = (sprite, color, int(c1), int(c2), float(s1), float(s2), float(a1), float(a2), int(flags))
        return Event(0, op, args + ((_REL_ANGLE,) if rel else ()))

    @staticmethod
    def _at(t, ev):
        ev.t = int(t)
        return ev

    def make(self, power, families=None, boss=False, big=False):
        r = self.rng
        # No draw at heavy 0, so that a difficulty 1 stage is what it was before there were heavy families
        if families is None and self.heavy > 0 and r.random() < HEAVY_SHARE * self.heavy:
            families = HEAVY_BOSS_FAMILIES if boss else HEAVY_BIG_FAIRY_FAMILIES if big else HEAVY_FAIRY_FAMILIES
        families = families or (BOSS_FAMILIES if boss else FAIRY_FAMILIES)
        family = r.choice(families)
        pattern = getattr(self, 'p_' + family)(power, boss)
        if self.tempo != 1.0 and family not in LASER_FAMILIES:   # a laser is still there long after its event
            active = max((ev.t for ev in pattern.events), default=0)
            pattern.cycle = active + max(int((pattern.cycle - active) / self.tempo), 1)
        return pattern

    # families -----------------------------------------------------------------
    def p_spiral(self, power, boss):
        r = self.rng
        arms = r.randint(2, 3 + int(2 * power))
        interval = r.randint(3, 8)
        n = r.randint(6, 16)
        turn = r.choice((-1, 1)) * r.uniform(0.04, 0.32)
        speed = r.uniform(1.4, 2.6) + 0.3 * power
        sprite, color = self._sprite(large_ok=False)
        flags = self._spawn_flag()
        effects = None
        if r.random() < 0.35:   # starts slow, speeds up along its heading
            flags |= BULLET_ACCEL
            effects = (r.randint(40, 90), -1, -1, -1, r.uniform(0.02, 0.06), -999.0, -1.0, -1.0)
            speed *= 0.5
        counter = boss and r.random() < 0.5
        events = []
        for k in range(n):
            t = k * interval
            if effects:
                events.append(Event(t, 'bulleteffects', effects))
            events.append(self._at(t, self._bullet('bulletcircle', sprite, color, arms, 1, speed, speed,
                                                   k * turn, 0.0, flags, rel=True)))
            if counter:
                events.append(self._at(t, self._bullet('bulletcircle', sprite, (color + 3) % sprite_colors(sprite),
                                                       arms, 1, speed * 0.8, speed * 0.8, -k * turn, 0.0, flags,
                                                       rel=True)))
        pause = r.randint(0, 40)
        bullets = n * arms * (2 if counter else 1)
        return Pattern('spiral', n * interval + pause, events, bullets,
                       dict(arms=arms, interval=interval, turn=round(turn, 3), counter=counter))

    def p_aimed_fan(self, power, boss):
        r = self.rng
        ways = r.randint(3, 5 + int(2 * power))
        spread = r.uniform(0.07, 0.32)
        layers = r.randint(1, 1 + int(power))
        s1 = r.uniform(2.2, 3.4) + 0.4 * power
        s2 = s1 * r.uniform(0.45, 0.85)
        bursts = r.randint(1, 3 + int(power))
        gap = r.randint(4, 12)
        sweep = r.choice((0.0, 0.0, r.uniform(0.05, 0.2)))
        sprite, color = self._sprite()
        flags = self._spawn_flag()
        events = [self._at(k * gap, self._bullet('bulletfanaimed', sprite, color, ways, layers, s1, s2,
                                                 (k - (bursts - 1) / 2) * sweep, spread, flags))
                  for k in range(bursts)]
        cycle = bursts * gap + r.randint(30, 90)
        return Pattern('aimed_fan', cycle, events, ways * layers * bursts,
                       dict(ways=ways, layers=layers, bursts=bursts, spread=round(spread, 3)))

    def p_ring(self, power, boss):
        r = self.rng
        count = r.randint(8, 14 + int(8 * power))
        layers = r.randint(1, 1 + int(power))
        s1 = r.uniform(1.6, 2.8) + 0.3 * power
        s2 = s1 * r.uniform(0.5, 0.9)
        twist = r.uniform(-0.12, 0.12) if layers > 1 else 0.0
        aimed = r.random() < 0.5
        offset = r.random() < 0.5
        rings = r.randint(1, 3)
        gap = r.randint(10, 24)
        sprite, color = self._sprite()
        flags = self._spawn_flag()
        events = []
        for k in range(rings):
            if aimed:
                op = 'bulletoffsetcircleaimed' if offset and k % 2 else 'bulletcircleaimed'
                ev = self._bullet(op, sprite, color, count, layers, s1, s2, 0.0, twist, flags)
            else:
                ev = self._bullet('bulletcircle', sprite, color, count, layers, s1, s2,
                                  k * PI / count, twist, flags, rel=True)
            events.append(self._at(k * gap, ev))
        cycle = rings * gap + r.randint(30, 80)
        return Pattern('ring', cycle, events, count * layers * rings, dict(count=count, layers=layers, aimed=aimed))

    def p_turn_ring(self, power, boss):
        """Rings that slow to a stop, then turn: by a fixed angle, towards the player, or to a heading."""
        r = self.rng
        count = r.randint(8, 12 + int(8 * power))
        speed = r.uniform(2.0, 3.4)
        mode = r.choice(('relative', 'aimed', 'absolute'))
        interval = r.randint(25, 60)
        if mode == 'relative':
            flags, turn = BULLET_TURN_RELATIVE, r.choice((-1, 1)) * r.uniform(0.5, 2.2)
        elif mode == 'aimed':
            flags, turn = BULLET_TURN_AIMED, r.uniform(-0.25, 0.25)
        else:
            flags, turn = BULLET_TURN_ABSOLUTE, r.uniform(0.25 * PI, 0.75 * PI)  # downwards
        after = r.uniform(1.5, 3.2)
        effects = (interval, 1, -1, -1, turn, after, -1.0, -1.0)
        sprite, color = self._sprite()
        rings = r.randint(1, 2)
        gap = r.randint(12, 30)
        events = []
        for k in range(rings):
            events.append(Event(k * gap, 'bulleteffects', effects))
            events.append(self._at(k * gap, self._bullet('bulletcircle', sprite, color, count, 1, speed, speed,
                                                         k * PI / count, 0.0, flags | self._spawn_flag(), rel=True)))
        cycle = rings * gap + interval + r.randint(10, 50)
        return Pattern('turn_ring', cycle, events, count * rings, dict(count=count, mode=mode, turn=round(turn, 3)))

    def p_rain(self, power, boss):
        """Random spray in a cone, optionally pulled down like gravity."""
        r = self.rng
        per = r.randint(2, 3 + int(2 * power))
        interval = r.randint(3, 9)
        n = r.randint(8, 20)
        width = r.uniform(0.3, 1.2) * (1.4 if boss else 1.0)
        centre = r.uniform(0.35 * PI, 0.65 * PI)
        lo_s, hi_s = r.uniform(0.8, 1.6), r.uniform(2.0, 3.6)
        gravity = r.random() < 0.45
        sprite, color = self._sprite()
        flags = self._spawn_flag()
        effects = None
        if gravity:
            flags |= BULLET_ACCEL
            effects = (r.randint(80, 200), -1, -1, -1, r.uniform(0.015, 0.04), PI / 2, -1.0, -1.0)
            centre = r.uniform(-0.75 * PI, -0.25 * PI)  # thrown upwards, falls back
            width *= 1.5
        events = []
        for k in range(n):
            if effects:
                events.append(Event(k * interval, 'bulleteffects', effects))
            events.append(self._at(k * interval, self._bullet('bulletrandom', sprite, color, per, 1, hi_s, lo_s,
                                                              centre + width / 2, centre - width / 2, flags)))
        cycle = n * interval + r.randint(20, 70)
        return Pattern('rain', cycle, events, per * n, dict(per=per, gravity=gravity, width=round(width, 3)))

    def p_bouncer(self, power, boss):
        r = self.rng
        count = r.randint(5, 8 + int(6 * power))
        speed = r.uniform(1.6, 2.8)
        bounces = r.randint(1, 2)
        flags = r.choice((BULLET_BOUNCE, BULLET_BOUNCE_NO_BOTTOM)) | self._spawn_flag()
        aimed = r.random() < 0.5
        effects = (bounces, -1, -1, -1, r.choice((-1.0, r.uniform(1.5, 3.0))), -1.0, -1.0, -1.0)
        sprite, color = self._sprite()
        shots = r.randint(1, 3)
        gap = r.randint(15, 40)
        events = []
        for k in range(shots):
            events.append(Event(k * gap, 'bulleteffects', effects))
            if aimed:
                ev = self._bullet('bulletfanaimed', sprite, color, count, 1, speed, speed, 0.0, r.uniform(0.15, 0.4),
                                  flags)
            else:
                ev = self._bullet('bulletcircle', sprite, color, count, 1, speed, speed, k * 0.4, 0.0, flags, rel=True)
            events.append(self._at(k * gap, ev))
        cycle = shots * gap + r.randint(40, 100)
        return Pattern('bouncer', cycle, events, count * shots, dict(count=count, bounces=bounces, aimed=aimed))

    def p_curve_flower(self, power, boss):
        """Two rings that curve in opposite directions while speeding up or slowing down."""
        r = self.rng
        count = r.randint(5, 8 + int(5 * power))
        speed = r.uniform(1.4, 2.6)
        turn = r.uniform(0.008, 0.03)
        dv = r.uniform(-0.012, 0.025)
        frames = r.randint(50, 150)
        sprite, color = self._sprite(large_ok=False)
        shots = r.randint(1, 4)
        gap = r.randint(8, 30)
        events = []
        for k in range(shots):
            for sign in (1, -1):
                events.append(Event(k * gap, 'bulleteffects', (frames, -1, -1, -1, dv, sign * turn, -1.0, -1.0)))
                events.append(self._at(k * gap, self._bullet('bulletcircle', sprite,
                                                             color if sign > 0 else (color + 4) % 16, count, 1,
                                                             speed, speed, k * 0.3, 0.0,
                                                             BULLET_CURVE | self._spawn_flag(), rel=True)))
        cycle = shots * gap + r.randint(20, 70)
        return Pattern('curve_flower', cycle, events, 2 * count * shots, dict(count=count, turn=round(turn, 4)))

    def p_snake(self, power, boss):
        """An aimed stream whose aim wobbles from side to side."""
        r = self.rng
        ways = r.choice((1, 1, 2, 3))
        interval = r.randint(3, 6)
        n = r.randint(8, 24)
        amp = r.uniform(0.1, 0.5)
        freq = r.uniform(0.15, 0.6)
        speed = r.uniform(2.5, 4.0) + 0.3 * power
        sprite, color = self._sprite(large_ok=False)
        flags = self._spawn_flag()
        events = [self._at(k * interval, self._bullet('bulletfanaimed', sprite, color, ways, 1, speed, speed,
                                                      amp * math.sin(k * freq), 0.12, flags))
                  for k in range(n)]
        cycle = n * interval + r.randint(30, 80)
        return Pattern('snake', cycle, events, ways * n, dict(ways=ways, amp=round(amp, 3)))

    def p_cloud(self, power, boss):
        """A ring of bullets with random speeds, so it spreads into a cloud."""
        r = self.rng
        count = r.randint(10, 16 + int(10 * power))
        layers = r.randint(1, 2)
        hi, lo = r.uniform(2.2, 3.6), r.uniform(0.7, 1.5)
        sprite, color = self._sprite()
        shots = r.randint(1, 3)
        gap = r.randint(6, 20)
        events = [self._at(k * gap, self._bullet('bulletrandomspeed', sprite, color, count, layers, hi, lo,
                                                 k * 0.21, 0.0, self._spawn_flag(), rel=True))
                  for k in range(shots)]
        cycle = shots * gap + r.randint(40, 90)
        return Pattern('cloud', cycle, events, count * layers * shots, dict(count=count, layers=layers))

    def p_converge(self, power, boss):
        """A slow spray in all directions that stops and re-aims at the player."""
        r = self.rng
        per = r.randint(4, 6 + int(4 * power))
        n = r.randint(3, 8)
        interval = r.randint(4, 10)
        wait = r.randint(40, 80)
        after = r.uniform(2.2, 3.6)
        sprite, color = self._sprite()
        effects = (wait, 1, -1, -1, r.uniform(-0.1, 0.1), after, -1.0, -1.0)
        events = []
        for k in range(n):
            events.append(Event(k * interval, 'bulleteffects', effects))
            events.append(self._at(k * interval, self._bullet('bulletrandom', sprite, color, per, 1,
                                                              r.uniform(1.5, 2.2), 0.6, PI, -PI,
                                                              BULLET_TURN_AIMED | self._spawn_flag())))
        cycle = n * interval + wait + r.randint(20, 60)
        return Pattern('converge', cycle, events, per * n, dict(per=per, wait=wait))

    def p_laser_fence(self, power, boss):
        """Fixed or sweeping lasers from the boss, warned before they fire."""
        r = self.rng
        n = r.randint(2, 3 + int(power))
        sweep = r.random() < 0.6
        warn = r.randint(40, 70)
        duration = r.randint(60, 150)
        width = r.choice((16.0, 24.0, 32.0))
        base = r.uniform(0.15 * PI, 0.85 * PI)
        spread = r.uniform(0.2, 0.6)
        color = r.randrange(16)
        omega = r.choice((-1, 1)) * r.uniform(0.004, 0.012) if sweep else 0.0
        events = []
        for i in range(n):
            angle = base + (i - (n - 1) / 2) * spread
            events.append(Event(0, 'laserindex', (i,)))
            events.append(Event(0, 'lasercreate', (0, color, angle, 0.0, 0.0, 500.0, 500.0, width, warn, duration,
                                                   16, 30, 14, 0)))
        if sweep:
            for t in range(warn, warn + duration, 2):
                for i in range(n):
                    events.append(Event(t, 'laserrotate', (i, 2 * omega * (1 if i % 2 == 0 else -1))))
        cycle = warn + duration + 16 + r.randint(20, 60)
        return Pattern('laser_fence', cycle, events, 0, dict(lasers=n, sweep=sweep))

    # heavy families: the kinds of pattern the late game leans on (large and fast bullets, aimed bursts with
    # a tail, bullets that speed up, rings too dense to pass without reading them, fields of slow bullets,
    # lattices of lasers). Their parameters are drawn like the others', and the same check keeps a volley
    # from matching an original one.
    def _aim_cone(self, t, half_width, offset=0.0):
        """F2 and F3 = the angle to the player (plus offset) minus and plus half_width."""
        return [Event(t, 'mathfloatadd', (VAR_F2, float(VAR_PLAYER_ANGLE), offset - half_width)),
                Event(t, 'mathfloatadd', (VAR_F3, float(VAR_PLAYER_ANGLE), offset + half_width))]

    def p_comet(self, power, boss):
        """Aimed bursts: a large fast bullet with sprays fanning out behind it, each slower and wider."""
        r = self.rng
        bursts = r.randint(2, 3 + int(power))
        gap = r.randint(8, 18)
        lead = HUGE_SPRITE if r.random() < 0.55 else r.choice(LARGE_SPRITES)
        lead_color = r.randrange(sprite_colors(lead))
        lead_speed = min(r.uniform(4.4, 6.2) + 0.2 * power, 7.5)
        tails = r.randint(2, 4)
        tail_sprites = [r.choice(LARGE_SPRITES) if j == 0 and r.random() < 0.7 else r.choice(SMALL_SPRITES)
                        for j in range(tails)]
        tail_colors = [r.randrange(sprite_colors(sp)) for sp in tail_sprites]
        per = r.randint(3, 5 + int(power / 2))
        width0 = r.uniform(0.07, 0.15)
        growth = r.uniform(1.6, 2.2)
        drop = r.uniform(0.12, 0.2)
        wobble = r.uniform(0.0, 0.14)
        with_lead = r.random() < 0.85
        flags = self._spawn_flag()
        events = []
        for k in range(bursts):
            t = k * gap
            offset = r.uniform(-wobble, wobble)
            if with_lead:
                events.append(self._at(t, self._bullet('bulletfanaimed', lead, lead_color, 1, 1, lead_speed,
                                                       lead_speed, offset, 0.0, flags)))
            for j in range(tails):
                hi = lead_speed * (1.0 - drop * j)
                lo = max(hi - r.uniform(0.7, 1.4), 0.8)
                events += self._aim_cone(t, width0 * growth ** j, offset)
                events.append(self._at(t, self._bullet('bulletrandom', tail_sprites[j], tail_colors[j], per, 1, hi, lo,
                                                       float(VAR_F2), float(VAR_F3), flags)))
        cycle = bursts * gap + r.randint(40, 90)
        return Pattern('comet', cycle, events, bursts * (int(with_lead) + tails * per),
                       dict(bursts=bursts, tails=tails, speed=round(lead_speed, 2), lead=with_lead))

    def p_pinwheel(self, power, boss):
        """Arms that turn step by step, each a small fan, with larger bullets on a second, slower wheel."""
        r = self.rng
        arms = r.randint(3, 6)
        steps = r.randint(14, 30)
        interval = r.randint(5, 10)
        turn = r.choice((-1, 1)) * r.uniform(0.07, 0.2)
        ways = r.randint(1, 2 + int(power / 2))
        spread = r.uniform(0.08, 0.2)
        speed = r.uniform(1.7, 2.6) + 0.2 * power
        sprite, color = self._sprite(large_ok=False)
        big = r.choice(LARGE_SPRITES + (HUGE_SPRITE,))
        big_color = r.randrange(sprite_colors(big))
        big_arms = r.randint(3, 5)
        big_every = r.randint(2, 4)
        big_speed = r.uniform(2.4, 3.6) + 0.2 * power
        big_turn = -turn * r.uniform(0.5, 1.4)
        flags = self._spawn_flag()
        events = []
        bullets = 0
        for k in range(steps):
            t = k * interval
            for w in range(ways):
                events.append(self._at(t, self._bullet('bulletcircle', sprite, color, arms, 1, speed, speed,
                                                       k * turn + (w - (ways - 1) / 2) * spread, 0.0, flags, rel=True)))
            bullets += arms * ways
            if k % big_every == 0:
                events.append(self._at(t, self._bullet('bulletcircle', big, big_color, big_arms, 1, big_speed, big_speed,
                                                       k * big_turn, 0.0, flags, rel=True)))
                bullets += big_arms
        cycle = steps * interval + r.randint(20, 60)
        return Pattern('pinwheel', cycle, events, bullets, dict(arms=arms, ways=ways, steps=steps, turn=round(turn, 3)))

    def p_dense_ring(self, power, boss):
        """Aimed rings with so many bullets that the gaps have to be found."""
        r = self.rng
        large = r.random() < 0.4
        count = min(int(r.randint(18, 30) * (0.7 + 0.25 * power)), 40) if large else \
            min(int(r.randint(26, 40) * (0.7 + 0.25 * power)), 60)
        layers = r.randint(1, 2)
        s1 = r.uniform(2.2, 3.2) + 0.2 * power
        s2 = s1 * r.uniform(0.55, 0.8)
        sprite = r.choice(LARGE_SPRITES) if large else r.choice(SMALL_SPRITES)
        color = r.randrange(sprite_colors(sprite))
        rings = r.randint(1, 3) if boss else 1
        gap = r.randint(18, 40)
        flags = self._spawn_flag()
        events = []
        for k in range(rings):
            op = 'bulletoffsetcircleaimed' if k % 2 else 'bulletcircleaimed'
            events.append(self._at(k * gap, self._bullet(op, sprite, color, count, layers, s1, s2, 0.0, 0.0, flags)))
        cycle = rings * gap + r.randint(50, 110)
        return Pattern('dense_ring', cycle, events, count * layers * rings, dict(count=count, layers=layers, large=large))

    def p_lance(self, power, boss):
        """Large bullets that start at a readable speed and accelerate along their heading to a very fast one."""
        r = self.rng
        shape = r.choice(('fan', 'fan', 'ring', 'spray'))
        sprite = HUGE_SPRITE if r.random() < 0.5 else r.choice(LARGE_SPRITES)
        color = r.randrange(sprite_colors(sprite))
        start = r.uniform(2.2, 3.8)
        final = r.uniform(6.0, 8.5) + 0.2 * power if shape == 'fan' else r.uniform(4.8, 6.5)
        frames = r.randint(50, 100)
        effects = (frames, -1, -1, -1, (final - start) / frames, -999.0, -1.0, -1.0)
        shots = r.randint(2, 3 + int(power))
        gap = r.randint(12, 26)
        flags = BULLET_ACCEL | self._spawn_flag()
        events = []
        bullets = 0
        for k in range(shots):
            t = k * gap
            events.append(Event(t, 'bulleteffects', effects))
            if shape == 'fan':
                ways = r.randint(5, 8 + int(power))
                ev = self._bullet('bulletfanaimed', sprite, color, ways, 1, start, start, 0.0, r.uniform(0.14, 0.36), flags)
                bullets += ways
            elif shape == 'ring':
                count = r.randint(10, 14 + int(2 * power))
                ev = self._bullet('bulletcircleaimed', sprite, color, count, 1, start, start, 0.0, 0.0, flags)
                bullets += count
            else:
                count = r.randint(8, 12 + int(2 * power))
                ev = self._bullet('bulletrandom', sprite, color, count, 1, start, start * 0.7, PI, -PI, flags)
                bullets += count
            events.append(self._at(t, ev))
        cycle = shots * gap + r.randint(40, 90)
        return Pattern('lance', cycle, events, bullets, dict(shape=shape, shots=shots, final_speed=round(final, 2)))

    def p_mine_field(self, power, boss):
        """Sprays that slow to a stop, then drift off in a new direction: the field fills with slow bullets."""
        r = self.rng
        sprays = r.randint(4, 8)
        interval = r.randint(6, 14)
        per = r.randint(8, 12 + int(4 * power))
        wait = r.randint(40, 90)
        drift = r.uniform(0.5, 1.3)
        turn = r.choice((-1, 1)) * r.uniform(0.6, 2.6)
        sprite, color = self._sprite()
        effects = (wait, 1, -1, -1, turn, drift, -1.0, -1.0)
        events = []
        for k in range(sprays):
            events.append(Event(k * interval, 'bulleteffects', effects))
            events.append(self._at(k * interval, self._bullet('bulletrandom', sprite, color, per, 1, r.uniform(2.6, 4.2),
                                                              r.uniform(1.0, 1.6), PI, -PI,
                                                              BULLET_TURN_RELATIVE | self._spawn_flag())))
        cycle = sprays * interval + wait + r.randint(30, 80)
        return Pattern('mine_field', cycle, events, per * sprays, dict(per=per, sprays=sprays, drift=round(drift, 2)))

    def p_scatter(self, power, boss):
        """A short burst in every direction, repeated often: what a stream of small fairies fires in passing."""
        r = self.rng
        per = r.randint(4, 6 + int(3 * power))
        hi, lo = r.uniform(1.8, 3.0), r.uniform(1.0, 1.6)
        sprite, color = self._sprite(large_ok=False)
        events = [self._at(0, self._bullet('bulletrandom', sprite, color, per, 1, hi, lo, PI, -PI, self._spawn_flag()))]
        return Pattern('scatter', r.randint(24, 50), events, per, dict(per=per))

    def p_laser_lattice(self, power, boss):
        """Many fixed lasers at once, warned before they fire, that cut the field into lanes or cells; large
        slow bullets drift through them. radial: spokes from the boss; grid: parallel lanes from above the
        field, sometimes crossed by a second set; star: lasers leaving the corners of a polygon around the
        boss along its sides."""
        r = self.rng
        shape = r.choice(('radial', 'grid', 'grid', 'star'))
        warn = r.randint(50, 80)
        duration = r.randint(70, 130)
        width = r.choice((12.0, 16.0, 20.0, 24.0))
        color = r.randrange(16)
        lasers = []   # (delay, offset x, offset y, angle)
        if shape == 'radial':
            n = r.randint(10, 18)
            base = r.uniform(-PI, PI)
            sets = r.randint(1, 2)
            for j in range(sets):
                for i in range(n):
                    lasers.append((j * r.randint(12, 20), 0.0, 0.0, base + (i + 0.5 * j) * 2 * PI / n))
        elif shape == 'grid':
            n = r.randint(5, 9)
            spacing = r.uniform(44, 72)
            tilt = r.uniform(-0.3, 0.3)
            shift = r.uniform(-0.5, 0.5) * spacing
            for i in range(n):
                lasers.append((0, (i - (n - 1) / 2) * spacing + shift, -220.0, PI / 2 + tilt))
            if r.random() < 0.6:   # a second set across the first
                m = r.randint(3, 6)
                tilt2 = tilt + r.choice((-1, 1)) * r.uniform(0.7, 1.2)
                spacing2 = r.uniform(70, 110)
                delay = r.randint(10, 24)
                for i in range(m):
                    lasers.append((delay, (i - (m - 1) / 2) * spacing2 * 1.6, -220.0, PI / 2 + tilt2))
        else:
            corners = r.choice((5, 6, 7, 9, 10))
            radius = r.uniform(26, 64)
            base = r.uniform(-PI, PI)
            skew = r.uniform(0.25, 0.75) * PI
            both = r.random() < 0.6
            for i in range(corners):
                a = base + i * 2 * PI / corners
                lasers.append((0, radius * math.cos(a), radius * math.sin(a), a + skew))
                if both:
                    lasers.append((r.randint(10, 20), radius * math.cos(a), radius * math.sin(a), a - skew))
        events = []
        for delay, ox, oy, angle in lasers:
            events.append(Event(0, 'shootoffset', (float(ox), float(oy), 0.0)))
            events.append(Event(0, 'lasercreate', (0, color, float(angle), 0.0, 0.0, 760.0, 760.0, width, warn + delay,
                                                   duration - delay, 16, 30, 14, 0)))
        events.append(Event(0, 'shootoffset', (0.0, 0.0, 0.0)))
        bullets = 0
        if r.random() < 0.75:   # the bullets that drift through the lattice
            sprite = r.choice(LARGE_SPRITES + (HUGE_SPRITE,))
            sprite_color = r.randrange(sprite_colors(sprite))
            per = r.randint(5, 8 + int(2 * power))
            hi, lo = r.uniform(1.8, 2.8), r.uniform(0.9, 1.5)
            volleys = r.randint(2, 4)
            step = (warn + duration) // volleys
            for k in range(volleys):
                events.append(self._at(k * step, self._bullet('bulletrandom', sprite, sprite_color, per, 1, hi, lo,
                                                              PI, -PI, self._spawn_flag())))
            bullets = per * volleys
        cycle = warn + duration + 16 + r.randint(30, 70)
        return Pattern('laser_lattice', cycle, events, bullets, dict(shape=shape, lasers=len(lasers), width=width))


FAIRY_FAMILIES = ('aimed_fan', 'ring', 'turn_ring', 'rain', 'snake', 'cloud', 'bouncer', 'spiral')
BOSS_FAMILIES = ('spiral', 'aimed_fan', 'ring', 'turn_ring', 'rain', 'bouncer', 'curve_flower', 'snake', 'cloud',
                 'converge', 'laser_fence')
# Drawn instead of the above with a chance that grows with the difficulty (PatternMaker.heavy)
HEAVY_FAIRY_FAMILIES = ('scatter', 'scatter', 'comet')
HEAVY_BIG_FAIRY_FAMILIES = ('dense_ring', 'dense_ring', 'comet', 'lance')
HEAVY_BOSS_FAMILIES = ('comet', 'pinwheel', 'dense_ring', 'lance', 'mine_field', 'laser_lattice')
HEAVY_FAMILIES = tuple(sorted(set(HEAVY_FAIRY_FAMILIES + HEAVY_BIG_FAIRY_FAMILIES + HEAVY_BOSS_FAMILIES)))
LASER_FAMILIES = ('laser_fence', 'laser_lattice')


def bullet_signature(op, sprite, c1, c2, s1, s2, a2, flags):
    """The shape of a volley, coarse enough that a near copy of an original one also matches."""
    def q(v, step):
        return None if v is None or (isinstance(v, (int, float)) and -10100 < v < -10000) else round(v / step)
    return (op, sprite, q(c1, 1), q(c2, 1), q(s1, 0.25), q(s2, 0.25), q(a2, 0.02), flags & 0xdf0)


def original_volley_signatures(ecl_files):
    """Signatures of every bullet volley in the given original ECL files (bytes)."""
    sigs = set()
    for data in ecl_files:
        subs, _ = ecl.read_ecl(data)
        for sub in subs:
            for _, name, args, _, _ in sub:
                if name in BULLET_OPS and len(args) == 9:
                    sprite, _, c1, c2, s1, s2, _, a2, flags = args
                    sigs.add(bullet_signature(name, sprite, c1, c2, s1, s2, a2, flags))
    return frozenset(sigs)


def emit_pattern(sub, pattern, t0, until=None, repeat=1):
    """Write repeat cycles of the pattern into sub from time t0 (stopping before until)."""
    events = []
    for k in range(repeat):
        base = t0 + k * pattern.cycle
        for ev in pattern.events:
            t = base + ev.t
            if until is not None and t >= until:
                continue
            events.append((t, ev))
    return events


def _instructions(timed_events):
    """Sorted (time, name, args) for a sub, with drift-relative angles resolved through VAR_F1."""
    out = []
    for t, ev in sorted(timed_events, key=lambda item: item[0]):
        args = ev.args
        if ev.name in BULLET_OPS and len(args) == 10:   # relative angle: F1 = F0 + angle1
            args = args[:9]
            out.append((t, 'mathfloatadd', (VAR_F1, float(VAR_F0), args[6])))
            args = args[:6] + (float(VAR_F1),) + args[7:]
        out.append((t, ev.name, args))
    return out


# --- stage structure ---

@dataclass
class GeneratedStage:
    seed: int
    host: int
    ecl: bytes
    msg: bytes
    description: dict

    @property
    def ecl_name(self):
        return f'ecldata{self.host}.ecl'

    @property
    def msg_name(self):
        return f'msg{self.host}.dat'


class StageBuilder:
    def __init__(self, rng, host, forbidden, difficulty=1.0):
        self.rng = rng
        self.host = host
        self.scale = difficulty_scales(difficulty)
        self.kinds, self.bosses = POOL[host]
        self.patterns = PatternMaker(rng, forbidden, self.scale['count'], self.scale['tempo'], self.scale['heavy'])
        self.subs = []
        self.timeline = Timeline()
        self.description = {'host_stage': host, 'difficulty': float(difficulty), 'waves': [], 'bosses': []}

    def new_sub(self):
        self.subs.append(None)
        return len(self.subs) - 1

    def set_sub(self, idx, sub):
        self.subs[idx] = sub

    # fairies --------------------------------------------------------------
    def fairy_sub(self, kind, path, pattern, fire_start, fire_end, mirror):
        """A fairy: flies its path and fires the pattern from fire_start until fire_end."""
        r = self.rng
        sign = -1.0 if mirror else 1.0
        items = [(0, 'anmsetmain', (kind.anm,)), (0, 'enemysethitbox', (kind.size, kind.size, 32.0)),
                 (0, 'anmsetdeath', kind.death), (0, 'setfloat', (VAR_F0, r.uniform(-PI, PI)))]

        def mirrored(angle):   # flip left and right
            return angle if not mirror else PI - angle

        kind_name = path['type']
        if kind_name == 'stop':
            items += [(0, 'movepositiontimedecelerate', (path['in_time'], float(VAR_SELF_X), path['stop_y'], 0.0)),
                      (path['leave_at'], 'movevelocity', (mirrored(path['leave_angle']), 0.0)),
                      (path['leave_at'], 'moveacceleration', (path['leave_accel'],))]
        elif kind_name == 'arc':
            items += [(0, 'movevelocity', (mirrored(path['angle']), path['speed'])),
                      (path['turn_at'], 'moveangularvelocity', (sign * path['omega'],)),
                      (path['turn_at'] + path['turn_time'], 'moveangularvelocity', (0.0,))]
        elif kind_name == 'straight':
            items += [(0, 'movevelocity', (mirrored(path['angle']), path['speed']))]
        elif kind_name == 'wander':
            items += [(0, 'movepositiontimedecelerate', (path['in_time'], float(VAR_SELF_X), path['stop_y'], 0.0)),
                      (0, 'moveboundsset', (32.0, 32.0, 352.0, 192.0))]
            for t in range(path['in_time'], path['leave_at'], path['hop']):
                items += [(t, 'moverandinbound', (-PI, PI)), (t, 'movespeed', (path['hop_speed'],)),
                          (t, 'movetimedecelerate', (path['hop'],))]
            items += [(path['leave_at'], 'moveboundsdisable', ()),
                      (path['leave_at'], 'movevelocity', (-PI / 2, 0.0)),
                      (path['leave_at'], 'moveacceleration', (0.06,))]
        repeat = max(1, math.ceil((fire_end - fire_start) / pattern.cycle))
        events = emit_pattern(None, pattern, fire_start, until=fire_end, repeat=repeat)
        items += _instructions(events)
        items.append((fire_end + 1200, 'unimp', (0,)))  # a fairy that never left is removed
        return _make_sub(items)

    def fairy_path(self, entry):
        r = self.rng
        t = r.choice(('stop', 'stop', 'arc', 'straight', 'wander')) if entry == 'top' else r.choice(('arc', 'straight'))
        if t == 'stop':
            in_time = r.randint(40, 90)
            leave_at = in_time + r.randint(60, 240)
            return dict(type=t, in_time=in_time, stop_y=r.uniform(64, 176), leave_at=leave_at,
                        leave_angle=r.choice((-PI / 2, -PI / 3, -2 * PI / 3, 0.0)), leave_accel=r.uniform(0.03, 0.08),
                        fire=(in_time, leave_at + 20))
        if t == 'wander':
            in_time = r.randint(40, 80)
            hop = r.randint(50, 110)
            leave_at = in_time + hop * r.randint(2, 5)
            return dict(type=t, in_time=in_time, stop_y=r.uniform(64, 160), hop=hop, hop_speed=r.uniform(1.0, 2.0),
                        leave_at=leave_at, fire=(in_time, leave_at))
        if t == 'arc':
            if entry == 'top':
                angle = r.uniform(0.35 * PI, 0.5 * PI)
            else:   # from the left edge (mirrored for the right)
                angle = r.uniform(-0.1 * PI, 0.15 * PI)
            speed = r.uniform(1.2, 2.6)
            turn_at = r.randint(30, 90)
            return dict(type=t, angle=angle, speed=speed, turn_at=turn_at, turn_time=r.randint(60, 160),
                        omega=r.choice((-1, 1)) * r.uniform(0.008, 0.025), fire=(r.randint(20, 50), 200 + turn_at))
        angle = r.uniform(0.3 * PI, 0.5 * PI) if entry == 'top' else r.uniform(0.02 * PI, 0.2 * PI)
        return dict(type=t, angle=angle, speed=r.uniform(1.2, 2.4), fire=(r.randint(20, 50), r.randint(150, 260)))

    def add_wave(self, start):
        """A wave of fairies from start; returns the frame after its last spawn."""
        r = self.rng
        kind = r.choice(self.kinds)
        big = kind.big
        n = r.randint(1, 3) if big else r.randint(3, 10)
        if not big and self.scale['heavy'] > 0:   # longer streams of small fairies
            n += r.randint(0, int(6 * self.scale['heavy']))
        entry = r.choice(('top', 'top', 'side'))
        pattern = self.patterns.make(power=(1.6 if big else 0.6) * self.scale['power'], big=big)
        if not big:  # small fairies shoot sparser
            pattern.cycle = int(pattern.cycle * r.uniform(1.2, 2.0) / self.scale['gap'])
        path = self.fairy_path(entry)
        fire_start, fire_end = path['fire']
        both_sides = r.random() < 0.4
        subs = {}
        for mirror in ((False, True) if both_sides or entry == 'side' else (False,)):
            idx = self.new_sub()
            self.set_sub(idx, self.fairy_sub(kind, path, pattern, fire_start, fire_end, mirror))
            subs[mirror] = idx
        life = r.randint(300, 1200) if big else r.randint(10, 60)
        item = r.choice((ITEM_POWER_BIG, ITEM_POINT, ITEM_POWER)) if big else ITEM_RANDOM
        score = 3000 if big else 300
        spacing = r.randint(8, 30) if not big else r.randint(40, 90)
        x0 = r.uniform(32, 352)
        dx = r.choice((-1, 1)) * r.uniform(0, 24)
        t = start
        for i in range(n):
            if entry == 'side':
                mirror = both_sides and i % 2 == 1 or (not both_sides and x0 > CENTER_X)
                x = -24.0 if not mirror else FIELD_W + 24
                y = r.uniform(24, 140) if i == 0 or r.random() < 0.3 else y
                self.timeline.spawn(t, subs[mirror], x, y, life, item, score)
            else:
                x = min(max(x0 + dx * i, 24.0), FIELD_W - 24)
                self.timeline.spawn(t, subs[False], x, -24.0, life, item, score)
                if both_sides:
                    self.timeline.spawn(t, subs[True], FIELD_W - x, -24.0, life, item, score)
            t += spacing
        self.description['waves'].append(dict(at=start, enemy=kind.anm, count=n * (2 if both_sides and entry == 'top' else 1),
                                              path=path['type'], entry=entry,
                                              pattern=dict(family=pattern.family, **pattern.params)))
        return t

    # bosses ---------------------------------------------------------------
    def boss(self, start, kind, phases, midboss, share=1.0):
        """Spawn a boss at start with phases [(spell, layers)]; the timeline waits until it is gone. share
        scales every phase's life and timer (a fight with extra phases has shorter ones)."""
        r = self.rng
        spawn = self.new_sub()
        phase_ids = [self.new_sub() for _ in phases]
        end = self.new_sub()
        bounds = (r.uniform(32, 64), r.uniform(40, 64), r.uniform(320, 352), r.uniform(120, 176))
        info = dict(name=kind.name, at=start, midboss=midboss, phases=[])
        cards = 0
        for i, (spell, n_layers) in enumerate(phases):
            nxt = phase_ids[i + 1] if i + 1 < len(phases) else end
            last = i + 1 == len(phases)
            spell_name = None
            if spell:
                spell_name = f'Random Sign "{_spell_word(r)} {self.rng.randint(1, 99)}"'
            power = (2.0 + 0.6 * spell + 0.3 * (len(phases) > 3)) * self.scale['power']
            layers = [self.patterns.make(power / max(1, n_layers - 0.5), boss=True) for _ in range(n_layers)]
            self.set_sub(phase_ids[i], self.boss_phase(kind, i, len(phases), spell, spell_name, layers, nxt, last,
                                                       bounds, previous_spell=i > 0 and phases[i - 1][0], share=share,
                                                       aura=cards < MAX_CARD_AURAS))
            cards += bool(spell)
            info['phases'].append(dict(spell=spell_name, patterns=[dict(family=p.family, **p.params) for p in layers]))
        anim = [(0, 'anmsetposes', kind.poses)] if kind.poses else [(0, 'anmsetmain', (kind.anm,))]
        self.set_sub(spawn, _make_sub([
            (0, 'enemyflagcantakedamage', (0,)), (0, 'enemyflagcollision', (0,)), (0, 'bossset', (0,)),
            *anim, (0, 'anmsetdeath', (2, 1, 0, )), (0, 'enemysethitbox', (*kind.hitbox, 32.0)),
            (0, 'bosssetlifecount', (len(phases) - 1,)), (0, 'moveposition', (CENTER_X, -32.0, 0.0)),
            (0, 'movepositiontimedecelerate', (60, CENTER_X, 96.0, 0.0)),
            (60, 'enemyflagcollision', (1,)), (60, 'call', (phase_ids[0], 0, 0.0)),
        ]))
        self.set_sub(end, _make_sub([
            (0, 'enemyflagdeath', (0,)), (0, 'deathcallbacksub', (-1,)), (0, 'timercallbackthreshold', (-1,)),
            (0, 'lifecallbackthreshold', (-1,)), (0, 'enemyflagcantakedamage', (0,)), (0, 'enemyflagcollision', (0,)),
            (0, 'shootdisabled', ()), (0, 'spellcardend', ()), (0, 'bulletcancel', ()), (0, 'movespeed', (0.0,)),
            (0, 'effectsound', (7,)), (10, 'effectparticle', (3, 4, 0xffffffff)),
            (20, 'effectparticle', (3, 4, 0xffff8080)), (30, 'effectsound', (18,)), (30, 'enemylifeset', (0,)),
        ]))
        score = 30000 if midboss else 100000
        self.timeline.spawn(start, spawn, CENTER_X, -32.0, 1, ITEM_NONE, score)
        self.timeline.add(start + 1, ecl.TL_WAIT_BOSS, 0)
        self.description['bosses'].append(info)
        return start + 2

    def boss_phase(self, kind, index, n_phases, spell, spell_name, layers, nxt, last, bounds, previous_spell,
                   share=1.0, aura=True):
        r = self.rng
        life = int((r.randint(700, 1300) if spell else r.randint(3500, 6500)) * self.scale['life'] * share)
        timer = int((r.randint(1500, 2400) if spell else r.randint(1500, 2100)) * self.scale['timer'] * share)
        items = []
        if previous_spell:
            items.append((0, 'spellcardend', ()))
        items += [(0, 'enemyflagcantakedamage', (0,)), (0, 'enemyflaginteractable', (1,)),
                  (0, 'enemyflagdeath', (3 if last else 2,)), (0, 'deathcallbacksub', (nxt,)),
                  (0, 'enemylifeset', (life,)), (0, 'bosstimerset', (0,)), (0, 'timercallbackthreshold', (timer,)),
                  (0, 'timercallbacksub', (nxt,)), (0, 'bosssetlifecount', (n_phases - 1 - index,)),
                  (0, 'moveboundsset', bounds), (0, 'setfloat', (VAR_F0, r.uniform(-PI, PI))),
                  (0, 'movepositiontimedecelerate', (60, CENTER_X, r.uniform(80, 128), 0.0))]
        if spell:
            name = spell_name.encode('ascii')[:33].ljust(34, b'\0')
            card_id = r.randrange(64)
            items += [(0, 'spellcardstart', (kind.card_sprite, card_id, name))]
            for c in range(3 if aura else 0):
                items.append((c * 20, 'spellcardeffect', (c, -0.3, -0.7, -0.3, 48.0)))
        items.append((60, 'enemyflagcantakedamage', (1,)))
        cycle = max(p.cycle for p in layers)
        loop_t = 60
        events = []
        for p in layers:
            events += emit_pattern(None, p, loop_t, until=loop_t + cycle, repeat=math.ceil(cycle / p.cycle))
        movement = r.choice(('hover', 'wander', 'wander', 'points'))
        if self.scale['heavy'] > 0 and r.random() < 0.3 * self.scale['heavy']:
            movement = 'dash'   # short fast hops, firing all the while
        if movement == 'dash':
            hop = r.randint(24, 40)
            for t in range(loop_t, loop_t + cycle, hop):
                events += [(t, Event(t, 'moverandinbound', (-PI, PI))), (t, Event(t, 'movespeed', (r.uniform(3.5, 6.5),))),
                           (t, Event(t, 'movetimedecelerate', (hop,)))]
        elif movement == 'wander':
            hop = r.randint(60, 140)
            for t in range(loop_t, loop_t + cycle, hop):
                events += [(t, Event(t, 'moverandinbound', (-PI, PI))), (t, Event(t, 'movespeed', (r.uniform(1.2, 2.4),))),
                           (t, Event(t, 'movetimedecelerate', (hop,)))]
        elif movement == 'points':
            hop = max(60, cycle // 2)
            for t in range(loop_t, loop_t + cycle, hop):
                events.append((t, Event(t, 'movepositiontimedecelerate',
                                        (hop - 10, r.uniform(bounds[0], bounds[2]), r.uniform(bounds[1], bounds[3]), 0.0))))
        body = _instructions(events)
        drift = r.uniform(-0.6, 0.6)
        tail = [(loop_t + cycle, 'mathfloatadd', (VAR_F0, float(VAR_F0), drift)), (loop_t + cycle, 'mathnormangle', (VAR_F0,))]
        return _make_sub(items, loop=(loop_t, body, tail, loop_t + cycle))

    def build(self, midboss_chance=0.7):
        r = self.rng
        t = r.randint(60, 120)
        length = int(r.randint(3000, 5000) * self.scale['length'])
        if self.scale['heavy'] > 0 and r.random() < BOSS_STAGE_SHARE * self.scale['heavy']:
            # a stage that is mostly its boss, as the last stages are: the fight starts after a short fairy part
            length = int(length * r.uniform(0.2, 0.45))
            self.description['boss_stage'] = True
        mid_at = length // 2 if r.random() < midboss_chance else None
        while t < length:
            if mid_at is not None and t >= mid_at:
                kind = r.choice(self.bosses)
                phases = [(False, r.randint(1, 2))]
                if kind.card_sprite is not None and r.random() < 0.5:
                    phases.append((True, r.randint(1, 2)))
                t = self.boss(t + 180, kind, phases, midboss=True) + 60
                mid_at = None
            t = self.add_wave(t) + int(r.randint(60, 200) / self.scale['gap'])
        # the boss: 3-5 phases alternating non-spells and spell cards (characters without spell cards
        # get non-spells only)
        kind = r.choice(self.bosses)
        base = r.randint(3, 5)
        n = base + self.scale['phases']   # more phases at a higher difficulty, each with less of the fight's life
        phases = []
        for i in range(n):
            spell = kind.card_sprite is not None and i % 2 == 1 or (kind.card_sprite is not None and i == n - 1)
            phases.append((spell, r.randint(1, 2)))
        t = self.boss(t + 240, kind, phases, midboss=False, share=base / n)
        self.timeline.add(t + 1, ecl.TL_MSG_READ, 0)   # our only dialogue script ends the stage
        return ecl.assemble_ecl(self.subs, self.timeline)


def _spell_word(r):
    return r.choice(('Spiral', 'Lattice', 'Comet', 'Prism', 'Tide', 'Ember', 'Orbit', 'Bloom', 'Shard', 'Veil',
                     'Cascade', 'Mirage', 'Vortex', 'Thorn', 'Halo', 'Drift'))


def _make_sub(items, loop=None):
    """A Sub from (time, name, args) items; loop = (label time, body items, tail items, jump time) repeats
    the body forever after the items."""
    sub = Sub()
    for t, name, args in sorted(items, key=lambda item: item[0]):
        sub.ins(t, name, *args)
    if loop:
        loop_t, body, tail, jump_t = loop
        sub.label('loop')
        for t, name, args in body + tail:
            sub.ins(t, name, *args)
        sub.jump(jump_t, 'loop', loop_t)
    return sub


def stage_end_msg():
    """A MSG file whose every script ends the stage (index = 10 x character + script)."""
    return ecl.assemble_msg([[(0, ecl.MSG_STAGE_END, b'')] for _ in range(20)])


def generate_stage(seed, hosts=HOST_STAGES, forbidden=frozenset(), difficulty=1.0):
    """The stage for seed (and difficulty, see difficulty_scales): host stage, ECL and MSG bytes and a
    description."""
    rng = random.Random(seed)
    host = rng.choice(tuple(hosts))
    builder = StageBuilder(rng, host, forbidden, difficulty)
    data = builder.build()
    builder.description['rerolled_volleys'] = builder.patterns.rerolls
    return GeneratedStage(seed, host, data, stage_end_msg(), builder.description)


# --- running one ---

def _load_originals(engine):
    return original_volley_signatures(engine.read_game_file(f'ecldata{s}.ecl') for s in range(1, 8))


def simulate(stage, game_dir, max_frames=60 * 60 * 15, seed=0, real_stage=None, shoot=False):
    """Play the stage (or the original stage real_stage) headless, invincible; report its length, the
    bullets on screen and the hits taken by a player who never moves (or, with shoot, who keeps shooting
    from under the nearest enemy)."""
    import numpy as np
    from th06_engine import Engine, IN_GAME
    engine = Engine(game_dir)
    engine.clear_file_overrides()
    if stage is not None:
        engine.set_file_override(stage.ecl_name, stage.ecl)
        engine.set_file_override(stage.msg_name, stage.msg)
    engine.start_game(real_stage or stage.host, 3, 0, lives=8, bombs=0, seed=seed)
    frames, peak, bullet_frames = 0, 0, 0
    boss_frames = 0
    # what the bullets are like, sampled every 6th frame: speeds (a histogram in steps of 0.25 px/frame),
    # sizes and lasers
    speed_hist = np.zeros(64, dtype=np.int64)
    sampled, large, huge, laser_sum, laser_peak, lattice_samples, samples = 0, 0, 0, 0, 0, 0, 0
    result = 'timeout'
    keys = 0
    for frames in range(1, max_frames + 1):
        if shoot:
            st = engine.state()
            enemies = engine.enemies()
            keys = 1
            if len(enemies):
                target = enemies[enemies[:, 1].argmax()][0] if not st.boss_present else st.boss_x
                if target < st.player_x - 4:
                    keys |= 64
                elif target > st.player_x + 4:
                    keys |= 128
        res = engine.step(keys)
        if res != IN_GAME:
            result = 'cleared' if res == 1 and engine.state().in_retry_menu == 0 else f'ended ({res})'
            break
        engine.set_lives(8)
        if engine.state().msg_active and engine.step(256) != IN_GAME:  # skip the original stages' dialogue
            result = 'cleared' if engine.state().in_retry_menu == 0 else 'game over'
            break
        bullets = engine.bullets()
        b = len(bullets)
        peak = max(peak, b)
        bullet_frames += b
        boss_frames += engine.state().boss_present
        if frames % 6 == 0:
            samples += 1
            if b:
                speed = np.hypot(bullets[:, 2], bullets[:, 3])
                speed_hist += np.bincount(np.minimum((speed * 4).astype(np.int64), 63), minlength=64)
                sampled += b
                large += int(np.sum(bullets[:, 4] >= 8))
                huge += int(np.sum(bullets[:, 4] >= 16))
            lasers = len(engine.lasers())
            laser_sum += lasers
            laser_peak = max(laser_peak, lasers)
            lattice_samples += lasers >= 10
    st = engine.state()
    cumulative = np.cumsum(speed_hist) / max(sampled, 1)

    def speed_at(q):
        return round(float(np.searchsorted(cumulative, q) + 1) / 4, 2)

    profile = dict(speed_p50=speed_at(0.5), speed_p90=speed_at(0.9), speed_p99=speed_at(0.99),
                   fast_share=round(float(speed_hist[18:].sum()) / max(sampled, 1), 3),   # 4.5 px/frame and up
                   large_share=round(large / max(sampled, 1), 3), huge_share=round(huge / max(sampled, 1), 3),
                   laser_mean=round(laser_sum / max(samples, 1), 2), laser_peak=laser_peak,
                   lattice_share=round(lattice_samples / max(samples, 1), 3))   # frames with 10 lasers or more
    return dict(result=result, frames=frames, seconds=round(frames / 60, 1), boss_seconds=round(boss_frames / 60, 1),
                mean_bullets=round(bullet_frames / frames, 1), peak_bullets=peak, hits=st.misses,
                hits_per_minute=round(st.misses * 3600 / frames, 2), profile=profile)


def _check_one(job):
    seed, hosts, game_dir, forbidden, difficulty = job
    stage = generate_stage(seed, hosts, forbidden, difficulty)
    copied = len(original_volley_signatures([stage.ecl]) & forbidden)
    return seed, stage.host, copied, simulate(stage, game_dir, seed=seed), simulate(stage, game_dir, seed=seed, shoot=True)


def check(seeds, hosts, game_dir, workers=4, difficulty=1.0):
    """Generate and play the stages for seeds (a still player, then a shooting one); False if one copies
    an original volley's shape or does not end on its own."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from th06_engine import Engine
    forbidden = _load_originals(Engine(game_dir))
    ok = True
    print(f'{"seed":>6} {"host":>4} {"copied":>6}  still player: {"end":<8} {"s":>5} {"hits/min":>8} {"bullets":>7}'
          f'  shooting player: {"end":<8} {"s":>5} {"hits/min":>8}')
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for seed, host, copied, still, shooting in pool.map(_check_one, [(s, hosts, game_dir, forbidden, difficulty) for s in seeds]):
            print(f'{seed:>6} {host:>4} {copied:>6}  {"":14}{still["result"]:<8} {still["seconds"]:>5} '
                  f'{still["hits_per_minute"]:>8} {still["mean_bullets"]:>7}  {"":17}{shooting["result"]:<8} '
                  f'{shooting["seconds"]:>5} {shooting["hits_per_minute"]:>8}', flush=True)
            ok = ok and copied == 0 and still['result'] == 'cleared' and shooting['result'] == 'cleared'
    return ok


def _profile_one(job):
    seed, hosts, game_dir, forbidden, difficulty, real_stage = job
    stage = None if real_stage else generate_stage(seed, hosts, forbidden, difficulty)
    return simulate(stage, game_dir, seed=seed, real_stage=real_stage, shoot=True)


def profile(seeds, hosts, game_dir, difficulties, workers=4):
    """What the bullets are like on the real stages and on generated ones at each difficulty (a shooting,
    invincible player): how many, how fast, how large, how many lasers."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from th06_engine import Engine
    forbidden = _load_originals(Engine(game_dir))
    seeds = list(seeds)
    rows = [(f'stage {s}', [(seeds[0], hosts, game_dir, forbidden, 1.0, s)]) for s in HOST_STAGES]
    rows += [(f'generated, difficulty {d:g}', [(seed, hosts, game_dir, forbidden, d, None) for seed in seeds])
             for d in difficulties]
    keys = ('speed_p50', 'speed_p90', 'speed_p99', 'fast_share', 'large_share', 'huge_share', 'laser_mean',
            'laser_peak', 'lattice_share')
    print(f'{"":28} {"s":>6} {"hits/min":>8} {"bullets":>7} {"peak":>5} ' + ' '.join(f'{k:>13}' for k in keys))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for label, jobs in rows:
            results = list(pool.map(_profile_one, jobs))

            def mean(get):
                return sum(get(r) for r in results) / len(results)
            print(f'{label:28} {mean(lambda r: r["seconds"]):>6.0f} {mean(lambda r: r["hits_per_minute"]):>8.2f} '
                  f'{mean(lambda r: r["mean_bullets"]):>7.1f} {max(r["peak_bullets"] for r in results):>5} '
                  + ' '.join(f'{max(r["profile"][k] for r in results) if k == "laser_peak" else mean(lambda r: r["profile"][k]):>13.3g}'
                             for k in keys), flush=True)


def main():
    import json
    import os
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hosts', default=None, help='host stages to draw from, e.g. 1,2,3 (default 1-6)')
    parser.add_argument('--difficulty', type=float, default=1.0, help='1.0 = as generated before there was a '
                        'setting; higher = denser and faster patterns, longer boss phases, a longer stage')
    parser.add_argument('--game', default=os.path.join(os.path.dirname(__file__), '..', 'res', 'game'))
    parser.add_argument('--simulate', action='store_true', help='run it without input (invincible) and report')
    parser.add_argument('--shoot', action='store_true', help='with --simulate: keep shooting from under the enemies')
    parser.add_argument('--watch', action='store_true', help='play it in the game window')
    parser.add_argument('--disasm', action='store_true', help='print the generated ECL')
    parser.add_argument('--check', type=int, metavar='N', help='self-test: generate and play the stages of seeds '
                        '--seed .. --seed+N-1 (exits non-zero if one copies an original volley or never ends)')
    parser.add_argument('--profile', type=int, metavar='N', help='compare the bullets of the real stages with those '
                        'of N generated stages (seeds --seed .. --seed+N-1) at each --profile-difficulties')
    parser.add_argument('--profile-difficulties', default='1,2,3,4', help='for --profile, e.g. 1,3,4')
    parser.add_argument('--workers', type=int, default=4, help='processes for --check and --profile')
    args = parser.parse_args()
    hosts = tuple(int(s) for s in args.hosts.split(',')) if args.hosts else HOST_STAGES
    if args.profile:
        profile(range(args.seed, args.seed + args.profile), hosts, args.game,
                [float(d) for d in args.profile_difficulties.split(',')], args.workers)
        return
    if args.check:
        raise SystemExit(0 if check(range(args.seed, args.seed + args.check), hosts, args.game, args.workers,
                                    args.difficulty) else 1)
    # The env avoids the original volleys' shapes; so does this, to describe the same stage.
    forbidden = frozenset()
    if os.path.isdir(args.game):
        from th06_engine import Engine
        forbidden = _load_originals(Engine(args.game, render=args.watch))
    else:
        print(f'warning: no game data in {args.game}; volleys are not checked against the original stages')
    stage = generate_stage(args.seed, hosts, forbidden, args.difficulty)
    print(json.dumps(stage.description, indent=1))
    if args.disasm:
        print(ecl.disassemble(stage.ecl))
    if args.simulate:
        print(json.dumps(simulate(stage, args.game, seed=args.seed, shoot=args.shoot)))
    if args.watch:
        from touhou_gym import TouhouGym
        env = TouhouGym(game_path=args.game, stage_num=GENERATED_STAGE, disable_render=False, fps_limit=60,
                        unlock_fps=False, lives=3, generated_hosts=hosts, generated_seed=args.seed,
                        generated_difficulty=args.difficulty)
        env.reset(seed=args.seed)
        while not env.quit_requested:
            _, _, terminated, _, _ = env.step(env.human_action())
            if terminated:
                break
        env.close()


if __name__ == '__main__':
    main()
