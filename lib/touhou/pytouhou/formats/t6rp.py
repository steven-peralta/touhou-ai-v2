# -*- encoding: utf-8 -*-
##
## Copyright (C) 2011 Emmanuel Gil Peyrot <linkmauve@linkmauve.fr>
##
## This program is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published
## by the Free Software Foundation; version 3 only.
##
## This program is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
## GNU General Public License for more details.
##

"""Touhou 6 Replay (T6RP) files handling.

This module provides classes for handling the Touhou 6 Replay file format.
The T6RP file format is an encrypted format describing different aspects of
a game of EoSD. Since the EoSD engine is entirely deterministic, a small
replay file is sufficient to unfold a full game.
"""

from struct import unpack, pack
from io import BytesIO
from time import strftime

from pytouhou.utils.helpers import read_string, get_logger
from pytouhou.formats import ChecksumError

logger = get_logger(__name__)


class Level:
    """One stage of a replay: the state at stage start and the input changes.

    Layout from ReplayStageData in the EoSD decompilation: score (i32), random seed (u16),
    point items collected (i16), power (u8), lives (i8), bombs (i8), rank (u8, kept as
    `difficulty` for PyTouhou's naming), full-power bonus index (i8), 3 bytes of padding.
    """

    def __init__(self):
        self.score = 0
        self.random_seed = 0
        self.point_items = 0

        self.power = 0
        self.lives = 2
        self.bombs = 3
        self.difficulty = 16
        self.full_power_score_idx = 0
        self.keys = []


    def keystate_at(self, frame):
        """Key held on the given frame: the last input change at or before it (ReplayManager)."""
        keystate = 0
        for change_frame, key, _ in self.keys:
            if change_frame > frame:
                break
            keystate = key
        return keystate


    def iter_keystates(self):
        """Yield the key held on frame 0, 1, 2, ... up to the last input change.

        The original applies an input recorded at frame F on frame F itself.
        """
        if not self.keys:
            return
        index = 0
        keystate = 0
        last_frame = self.keys[-1][0]
        for frame in range(last_frame + 1):
            while index < len(self.keys) and self.keys[index][0] <= frame:
                keystate = self.keys[index][1]
                index += 1
            yield keystate


    @property
    def last_frame(self):
        return self.keys[-1][0] if self.keys else 0



class T6RP:
    def __init__(self):
        self.version = 0x102
        self.character = 0
        self.rank = 0
        self.checksum = 0
        self.unknown1 = 0
        self.unknown2 = 0
        self.key = 0
        self.unknown3 = 0
        self.date = b'01/01/00'
        self.name = b'PyTouhou'
        self.unknown4 = 0
        self.score = 0
        self.unknown5 = 0
        self.slowdown = 0.
        self.unknown6 = 0
        self.levels = [None] * 7


    @staticmethod
    def _crypt(data, key, sign):
        # Bytes from offset 15 are offset by key + 7*i (mod 256).
        return bytes((c + sign * (key + 7 * i)) & 0xff for i, c in enumerate(data))


    @classmethod
    def read(cls, file, decrypt=True, verify=True):
        """Read a T6RP file.

        Raise an exception if the file is invalid.
        Return a T6RP instance otherwise.

        Keyword arguments:
        decrypt -- whether or not to decrypt the file (default True)
        verify -- whether or not to verify the file's checksum (default True)
        """

        raw = file.read()
        if raw[:4] != b'T6RP':
            raise ValueError('not a T6RP replay')

        replay = cls()
        replay.version, replay.character, replay.rank = unpack('<HBB', raw[4:8])
        replay.checksum, replay.unknown1, replay.unknown2, replay.key = unpack('<IBBB', raw[8:15])

        data = raw[:15] + (cls._crypt(raw[15:], replay.key, -1) if decrypt else raw[15:])

        if verify:
            real_sum = (sum(data[15:]) + 0x3f000318 + replay.key) & 0xffffffff
            if replay.checksum != real_sum:
                raise ChecksumError(replay.checksum, real_sum)

        replay.unknown3, = unpack('<B', data[15:16])
        replay.date = data[16:25].rstrip(b'\0')
        replay.name = data[25:34].rstrip(b'\0')
        replay.unknown4, replay.score, replay.unknown5, replay.slowdown, replay.unknown6 = unpack('<HIIfI', data[34:52])

        stages_offsets = unpack('<7I', data[52:80])

        for i, offset in enumerate(stages_offsets):
            if offset == 0:
                continue

            level = Level()
            replay.levels[i] = level

            (level.score, level.random_seed, level.point_items, level.power,
             level.lives, level.bombs, level.difficulty, level.full_power_score_idx) = unpack('<IHhBbbBb', data[offset:offset + 13])

            position = offset + 16
            while True:
                time, keys, unknown = unpack('<IHH', data[position:position + 8])
                position += 8
                if time == 9999999:
                    break
                level.keys.append((time, keys, unknown))

        return replay


    def write(self, file, encrypt=True):
        out = BytesIO()
        out.write(b'T6RP')
        out.write(pack('<HBB', self.version, self.character, self.rank))
        out.write(pack('<IBBB', 0, self.unknown1, self.unknown2, self.key))
        out.write(pack('<B', self.unknown3))
        out.write(self.date[:9].ljust(9, b'\0'))
        out.write(self.name[:9].ljust(9, b'\0'))
        out.write(pack('<HIIfI', self.unknown4, self.score, self.unknown5, self.slowdown, self.unknown6))

        stages_offsets_offset = out.tell()
        out.write(b'\0' * (7 * 4))

        stages_offsets = []
        for level in self.levels:
            if not level:
                stages_offsets.append(0)
                continue
            stages_offsets.append(out.tell())
            out.write(pack('<IHhBbbBb3x', level.score, level.random_seed, level.point_items, level.power,
                           level.lives, level.bombs, level.difficulty, level.full_power_score_idx))
            for time, keys, unknown in level.keys:
                out.write(pack('<IHH', time, keys, unknown))
            out.write(pack('<IHH', 9999999, 0, 0))

        data = bytearray(out.getvalue())
        data[stages_offsets_offset:stages_offsets_offset + 28] = pack('<7I', *stages_offsets)
        checksum = (sum(data[15:]) + 0x3f000318 + self.key) & 0xffffffff
        data[8:12] = pack('<I', checksum)
        if encrypt:
            data[15:] = self._crypt(bytes(data[15:]), self.key, +1)
        file.write(bytes(data))
