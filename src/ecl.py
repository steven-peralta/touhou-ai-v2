"""EoSD ECL (enemy script) and MSG (dialogue script) files: read them and write new ones.

The layouts follow lib/th06/src/EclManager.hpp and Gui.hpp. An ECL file has a header (sub count, three
timeline offsets, then one offset per sub), the subs (each a list of instructions ending in a terminator
that never runs) and the timeline (spawns and stage events, ended by time -1). Instruction times count
frames since the sub started; an instruction runs once the sub's clock reaches its time, so a sub is
written as a list of (time, instruction) in order of time.

stage_gen.py builds stages with Sub and Timeline; disassemble() is for reading the game's own files.
"""
import struct

# Opcodes (EclRawInstrOpcode)
OPCODE_NAMES = [
    'nop', 'unimp', 'jump', 'jumpdec', 'setint', 'setfloat', 'setintrand', 'setintrandmin', 'setfloatrand',
    'setfloatrandmin', 'setvarselfx', 'setvarselfy', 'setvarselfz', 'mathintadd', 'mathintsub', 'mathintmul',
    'mathintdiv', 'mathintmod', 'mathinc', 'mathdec', 'mathfloatadd', 'mathfloatsub', 'mathfloatmul',
    'mathfloatdiv', 'mathfloatmod', 'mathatan2', 'mathnormangle', 'cmpint', 'cmpfloat', 'jumplss', 'jumpleq',
    'jumpequ', 'jumpgre', 'jumpgeq', 'jumpneq', 'call', 'ret', 'calllss', 'callleq', 'callequ', 'callgre',
    'callgeq', 'callneq', 'moveposition', 'moveaxisvelocity', 'movevelocity', 'moveangularvelocity',
    'movespeed', 'moveacceleration', 'moverand', 'moverandinbound', 'moveatplayer', 'movedirtimedecelerate',
    'movedirtimedeceleratefast', 'movedirtimeaccelerate', 'movedirtimeacceleratefast', 'movepositiontimelinear',
    'movepositiontimedecelerate', 'movepositiontimedeceleratefast', 'movepositiontimeaccelerate',
    'movepositiontimeacceleratefast', 'movetimedecelerate', 'movetimedeceleratefast', 'movetimeaccelerate',
    'movetimeacceleratefast', 'moveboundsset', 'moveboundsdisable', 'bulletfanaimed', 'bulletfan',
    'bulletcircleaimed', 'bulletcircle', 'bulletoffsetcircleaimed', 'bulletoffsetcircle', 'bulletrandomangle',
    'bulletrandomspeed', 'bulletrandom', 'shootinterval', 'shootintervaldelayed', 'shootdisabled',
    'shootenabled', 'shootnow', 'shootoffset', 'bulleteffects', 'bulletcancel', 'bulletsound', 'lasercreate',
    'lasercreateaimed', 'laserindex', 'laserrotate', 'laserrotatefromplayer', 'laseroffset', 'lasertest',
    'lasercancel', 'spellcardstart', 'spellcardend', 'enemycreate', 'enemykillall', 'anmsetmain',
    'anmsetposes', 'anmsetslot', 'anmsetdeath', 'bossset', 'spellcardeffect', 'enemysethitbox',
    'enemyflagcollision', 'enemyflagcantakedamage', 'effectsound', 'enemyflagdeath', 'deathcallbacksub',
    'enemyinterruptset', 'enemyinterrupt', 'enemylifeset', 'bosstimerset', 'lifecallbackthreshold',
    'lifecallbacksub', 'timercallbackthreshold', 'timercallbacksub', 'enemyflaginteractable',
    'effectparticle', 'dropitems', 'anmflagrotation', 'exinscall', 'exinsrepeat', 'timeset', 'dropitemid',
    'stdunpause', 'bosssetlifecount', 'debugwatch', 'anminterruptmain', 'anminterruptslot',
    'enemyflagdisablecallstack', 'bulletrankinfluence', 'enemyflaginvisible', 'bosstimerclear',
    'laserclearall', 'spellcardflagtimeout',
]
OP = {name: i for i, name in enumerate(OPCODE_NAMES)}

# Argument layouts (struct format, little endian) of the instructions this module writes or decodes.
_F3 = 'fff'
ARG_FORMATS = {
    'nop': '', 'unimp': 'i', 'ret': '', 'shootdisabled': '', 'shootenabled': '', 'shootnow': '',
    'bulletcancel': '', 'spellcardend': '', 'enemykillall': '', 'moveboundsdisable': '', 'stdunpause': '',
    'bosstimerclear': '', 'laserclearall': '',
    'jump': 'ii', 'jumpdec': 'iii',
    'setint': 'ii', 'setfloat': 'if', 'setintrand': 'ii', 'setintrandmin': 'iii', 'setfloatrand': 'if',
    'setfloatrandmin': 'iff', 'setvarselfx': 'i', 'setvarselfy': 'i', 'setvarselfz': 'i',
    'mathintadd': 'iii', 'mathintsub': 'iii', 'mathintmul': 'iii', 'mathintdiv': 'iii', 'mathintmod': 'iii',
    'mathinc': 'i', 'mathdec': 'i', 'mathfloatadd': 'iff', 'mathfloatsub': 'iff', 'mathfloatmul': 'iff',
    'mathfloatdiv': 'iff', 'mathfloatmod': 'iff', 'mathatan2': 'iffff', 'mathnormangle': 'i',
    'cmpint': 'ii', 'cmpfloat': 'ff',
    'jumplss': 'ii', 'jumpleq': 'ii', 'jumpequ': 'ii', 'jumpgre': 'ii', 'jumpgeq': 'ii', 'jumpneq': 'ii',
    'call': 'iif', 'calllss': 'iifii', 'callleq': 'iifii', 'callequ': 'iifii', 'callgre': 'iifii',
    'callgeq': 'iifii', 'callneq': 'iifii',
    # (the game's files store only the floats each instruction uses)
    'moveposition': _F3, 'moveaxisvelocity': _F3, 'movevelocity': 'ff', 'moveangularvelocity': 'f',
    'movespeed': 'f', 'moveacceleration': 'f', 'moverand': 'ff', 'moverandinbound': 'ff', 'moveatplayer': 'ff',
    # time, angle, speed
    'movedirtimedecelerate': 'iff', 'movedirtimedeceleratefast': 'iff', 'movedirtimeaccelerate': 'iff',
    'movedirtimeacceleratefast': 'iff',
    # time, x, y, z
    'movepositiontimelinear': 'ifff', 'movepositiontimedecelerate': 'ifff',
    'movepositiontimedeceleratefast': 'ifff', 'movepositiontimeaccelerate': 'ifff',
    'movepositiontimeacceleratefast': 'ifff',
    'movetimedecelerate': 'i', 'movetimedeceleratefast': 'i', 'movetimeaccelerate': 'i',
    'movetimeacceleratefast': 'i',
    'moveboundsset': 'ffff',
    # sprite, color, count1, count2, speed1, speed2, angle1, angle2, flags
    **{name: 'hhiiffffi' for name in OPCODE_NAMES[67:76]},
    'shootinterval': 'i', 'shootintervaldelayed': 'i', 'shootoffset': _F3,
    'bulleteffects': 'iiiiffff', 'bulletsound': 'i',
    # sprite, color, angle, speed, start offset, end offset, start length, width, start time, duration,
    # stop time, graze delay, graze distance, flags
    'lasercreate': 'hhffffffiiiiii', 'lasercreateaimed': 'hhffffffiiiiii',
    'laserindex': 'i', 'laserrotate': 'if', 'laserrotatefromplayer': 'if', 'laseroffset': 'ifff',
    'lasertest': 'i', 'lasercancel': 'i', 'spellcardstart': 'hh34s',
    'enemycreate': 'ifffhhi', 'anmsetmain': 'i', 'anmsetposes': 'hhhhhxx', 'anmsetslot': 'ii',
    'anmsetdeath': 'bbbx', 'bossset': 'i', 'spellcardeffect': 'iffff', 'enemysethitbox': _F3,
    'enemyflagcollision': 'i', 'enemyflagcantakedamage': 'i', 'effectsound': 'i', 'enemyflagdeath': 'i',
    'deathcallbacksub': 'i', 'enemyinterruptset': 'ii', 'enemyinterrupt': 'i', 'enemylifeset': 'i',
    'bosstimerset': 'i', 'lifecallbackthreshold': 'i', 'lifecallbacksub': 'i', 'timercallbackthreshold': 'i',
    'timercallbacksub': 'i', 'enemyflaginteractable': 'i', 'effectparticle': 'iiI', 'dropitems': 'i',
    'anmflagrotation': 'i', 'exinscall': 'ii', 'exinsrepeat': 'i', 'timeset': 'i', 'dropitemid': 'i',
    'bosssetlifecount': 'i', 'debugwatch': 'i', 'anminterruptmain': 'i', 'anminterruptslot': 'ii',
    'enemyflagdisablecallstack': 'i', 'bulletrankinfluence': 'ffiiii', 'enemyflaginvisible': 'i',
    'spellcardflagtimeout': 'i',
}

# Variables (EclVarId): an argument equal to one of these reads the variable instead.
VAR_I0, VAR_I1, VAR_I2, VAR_I3 = -10001, -10002, -10003, -10004
VAR_F0, VAR_F1, VAR_F2, VAR_F3 = -10005, -10006, -10007, -10008
VAR_I4, VAR_I5, VAR_I6, VAR_I7 = -10009, -10010, -10011, -10012
VAR_DIFFICULTY, VAR_RANK = -10013, -10014
VAR_SELF_X, VAR_SELF_Y, VAR_SELF_Z = -10015, -10016, -10017
VAR_PLAYER_X, VAR_PLAYER_Y, VAR_PLAYER_Z, VAR_PLAYER_ANGLE = -10018, -10019, -10020, -10021
VAR_TIMER, VAR_PLAYER_DISTANCE, VAR_LIFE, VAR_SHOT = -10022, -10023, -10024, -10025

# Bullet flags (EnemyBulletShooter.flags / Bullet.exFlags)
BULLET_LAUNCH_BURST = 0x1   # starts 5 px/frame faster, easing off over 16 frames
BULLET_SPAWN_FAST, BULLET_SPAWN_NORMAL, BULLET_SPAWN_SLOW = 0x2, 0x4, 0x8
BULLET_ACCEL = 0x10         # exFloats[0] = acceleration, exFloats[1] = its angle (<= -999: the bullet's), exInts[0] = frames
BULLET_CURVE = 0x20         # exFloats[0] = speed change, exFloats[1] = turn per frame, exInts[0] = frames
BULLET_TURN_RELATIVE = 0x40  # slow down over exInts[0] frames, turn by exFloats[0], leave at exFloats[1]; exInts[1] times
BULLET_TURN_AIMED = 0x80    # as above, turning towards the player plus exFloats[0]
BULLET_TURN_ABSOLUTE = 0x100  # as above, heading exFloats[0]
BULLET_SOUND = 0x200
BULLET_BOUNCE = 0x400       # bounces off all four edges, exInts[0] times, leaving at exFloats[0] (< 0: same speed)
BULLET_BOUNCE_NO_BOTTOM = 0x800

ALL_DIFFICULTIES = 0xff  # skipForDifficulty is really a run-on mask: bit d set = runs on difficulty d

HEADER_SIZE = 4 + 12     # subCount, mainCount, three timeline offsets; then one u32 per sub
INSTR_HEADER = struct.Struct('<ihhBBBB')  # time, opcode, size, unk, difficulty mask, unk, unk
TIMELINE_INSTR = struct.Struct('<hhhh20s')  # time, arg0, opcode, size, args
TIMELINE_SIZE = TIMELINE_INSTR.size

# Timeline opcodes (EnemyManager::RunEclTimeline)
TL_SPAWN = 0            # args: x, y, z (f32), life (u16), item (u16), score (u32); not while a boss is up
TL_SPAWN_MIRRORED = 2   # same, the enemy's script runs mirrored (flags.unk4)
TL_MSG_READ = 8         # arg0 = dialogue index (+ 10 per character)
TL_MSG_WAIT = 9
TL_BOSS_INTERRUPT = 10
TL_SET_POWER = 11
TL_WAIT_BOSS = 12       # arg0 = boss slot: the timeline waits while that boss is alive


def _n_args(fmt):
    return len(struct.unpack('<' + fmt, bytes(struct.calcsize('<' + fmt))))


def _to_bytes(fmt, args):
    return struct.pack('<' + fmt, *args)


class Sub:
    """One enemy script. Add instructions in time order; labels mark jump targets.

        sub = Sub()
        sub.ins(0, 'anmsetmain', 2)
        sub.label('loop')
        sub.ins(30, 'bulletcircle', 1, 3, 12, 1, 2.0, 2.0, 0.0, 0.0, 0)
        sub.jump(30, 'loop', 0)   # at time 30, go to 'loop' and set the clock to 0
    """

    def __init__(self):
        self.items = []    # (time, name, args, label to resolve or None)
        self.labels = {}

    def ins(self, time, name, *args, difficulty=ALL_DIFFICULTIES):
        fmt = ARG_FORMATS[name]
        if len(args) != _n_args(fmt):
            raise ValueError(f'{name} takes {_n_args(fmt)} arguments ({fmt}), got {len(args)}')
        if self.items and time < self.items[-1][0]:
            raise ValueError(f'{name} at time {time} comes after time {self.items[-1][0]}')
        self.items.append((int(time), name, tuple(args), None, difficulty))
        return self

    def label(self, name):
        self.labels[name] = len(self.items)
        return self

    def jump(self, time, label, new_time, op='jump', var=None):
        """Go to label and set the sub's clock to new_time (the label's instructions run from that time).
        op may be a conditional jump (jumplss, ..., read after cmpint/cmpfloat) or jumpdec (decrements var
        and jumps while it stays above 0)."""
        args = (new_time, label) if op != 'jumpdec' else (new_time, label, var)
        self.items.append((int(time), op, args, label, ALL_DIFFICULTIES))
        return self

    def assemble(self):
        sizes = [INSTR_HEADER.size + struct.calcsize('<' + ARG_FORMATS[name]) for _, name, _, _, _ in self.items]
        offsets = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
        out = bytearray()
        for i, (time, name, args, label, difficulty) in enumerate(self.items):
            if label is not None:
                if label not in self.labels:
                    raise ValueError(f'unknown label {label!r}')
                args = (args[0], offsets[self.labels[label]] - offsets[i]) + args[2:]
            out += INSTR_HEADER.pack(time, OP[name], sizes[i], 0, difficulty, 0, 0) + _to_bytes(ARG_FORMATS[name], args)
        # Terminator: never reached (time -1), the enemy idles there once its script is done.
        out += INSTR_HEADER.pack(-1, -1, INSTR_HEADER.size, 0, 0, 0, 0)
        return bytes(out)


class Timeline:
    def __init__(self):
        self.items = []

    def add(self, time, opcode, arg0=0, x=0.0, y=0.0, z=0.0, life=0xffff, item=0xffff, score=0xffffffff):
        """life/item/score of 0xffff/0xffff/0xffffffff mean: keep what the script sets (the game's -1)."""
        args = struct.pack('<fffHHI', x, y, z, life & 0xffff, item & 0xffff, score & 0xffffffff)
        self.items.append((int(time), arg0, opcode, args))
        return self

    def spawn(self, time, sub, x, y, life=-1, item=-1, score=-1, mirrored=False):
        return self.add(time, TL_SPAWN_MIRRORED if mirrored else TL_SPAWN, sub, x, y, 0.0, life, item, score)

    def assemble(self):
        out = bytearray()
        for time, arg0, opcode, args in sorted(self.items, key=lambda item: item[0]):
            out += TIMELINE_INSTR.pack(time, arg0, opcode, TIMELINE_SIZE, args)
        out += TIMELINE_INSTR.pack(-1, 0, 0, TIMELINE_SIZE, bytes(20))
        return bytes(out)


def assemble_ecl(subs, timeline):
    """An ECL file from a list of Sub (sub i = subs[i]) and a Timeline."""
    blobs = [sub.assemble() for sub in subs]
    offset = HEADER_SIZE + 4 * len(blobs)
    sub_offsets = []
    for blob in blobs:
        sub_offsets.append(offset)
        offset += len(blob)
    timeline_offset = offset
    header = struct.pack('<hhIII', len(blobs), 1, timeline_offset, 0, 0) + struct.pack(f'<{len(blobs)}I', *sub_offsets)
    return header + b''.join(blobs) + timeline.assemble()


# --- reading ---

def _decode_args(name, raw):
    fmt = ARG_FORMATS.get(name)
    if name == 'spellcardstart':
        sprite, card = struct.unpack_from('<hh', raw)
        text = raw[4:].split(b'\0')[0]
        return (sprite, card, text.decode('shift_jis', errors='replace'))
    if fmt is None or struct.calcsize('<' + fmt) > len(raw):
        return tuple(struct.unpack_from(f'<{len(raw) // 4}i', raw))
    return struct.unpack_from('<' + fmt, raw)


def read_sub(data, offset):
    """[(time, opcode name, args, difficulty mask, byte offset)] of the sub at offset, through its terminator."""
    out = []
    while offset + INSTR_HEADER.size <= len(data):
        time, opcode, size, _, difficulty, _, _ = INSTR_HEADER.unpack_from(data, offset)
        if size < INSTR_HEADER.size:
            break
        name = OPCODE_NAMES[opcode] if 0 <= opcode < len(OPCODE_NAMES) else f'op{opcode}'
        raw = data[offset + INSTR_HEADER.size:offset + size]
        out.append((time, name, _decode_args(name, raw) if opcode >= 0 else (), difficulty, offset))
        if time == -1 or opcode < 0:
            break
        offset += size
    return out


def read_ecl(data):
    """(subs, timeline) of an ECL file: subs as read_sub lists, timeline as [(time, arg0, opcode, args)]."""
    sub_count, _ = struct.unpack_from('<hh', data)
    timeline_offset = struct.unpack_from('<I', data, 4)[0]
    sub_offsets = struct.unpack_from(f'<{sub_count}I', data, HEADER_SIZE)
    subs = [read_sub(data, offset) for offset in sub_offsets]
    timeline = []
    offset = timeline_offset
    while offset + TIMELINE_SIZE <= len(data):
        time, arg0, opcode, size, args = TIMELINE_INSTR.unpack_from(data, offset)
        if time < 0:
            break
        timeline.append((time, arg0, opcode, struct.unpack('<fffHHI', args)))
        offset += size
    return subs, timeline


def disassemble(data):
    subs, timeline = read_ecl(data)
    lines = []
    for i, sub in enumerate(subs):
        lines.append(f'sub {i}:')
        base = sub[0][4] if sub else 0
        for time, name, args, difficulty, offset in sub:
            mask = '' if difficulty == ALL_DIFFICULTIES else f' [diff {difficulty:#04x}]'
            pretty = ', '.join(f'{a:.4g}' if isinstance(a, float) else str(a) for a in args)
            lines.append(f'  {offset - base:5d} @{time:5d} {name}({pretty}){mask}')
    lines.append('timeline:')
    for time, arg0, opcode, args in timeline:
        lines.append(f'  @{time:5d} op{opcode} arg0={arg0} {args}')
    return '\n'.join(lines)


# --- MSG ---

MSG_STAGE_END = 11


def assemble_msg(scripts):
    """A MSG file whose script i is scripts[i], each a list of (time, opcode, args bytes); a terminator
    (opcode 0, delete) is added to each."""
    blobs = []
    for script in scripts:
        blob = bytearray()
        for time, opcode, args in script:
            blob += struct.pack('<HBB', time, opcode, len(args)) + args
        blob += struct.pack('<HBB', 0, 0, 0)
        blobs.append(bytes(blob))
    offset = 4 + 4 * len(blobs)
    offsets = []
    for blob in blobs:
        offsets.append(offset)
        offset += len(blob)
    return struct.pack(f'<i{len(blobs)}I', len(blobs), *offsets) + b''.join(blobs)
