# -*- encoding: utf-8 -*-
##
## Copyright (C) 2011 Thibaut Girka <thib@sitedethib.com>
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

from libc.math cimport M_PI as pi

from pytouhou.game.sprite cimport Sprite
from pytouhou.vm import ANMRunner
from pytouhou.game.bullettype cimport BulletType
from pytouhou.game.bullet cimport Bullet
from pytouhou.game.lasertype cimport LaserType
from pytouhou.game.laser cimport PlayerLaser
from pytouhou.game import GameOver

# Player states (PlayerState in the EoSD decompilation).
PLAYER_ALIVE = 0
PLAYER_SPAWNING = 1
PLAYER_DEAD = 2
PLAYER_INVULNERABLE = 3

# Per shot type (ReimuA, ReimuB, MarisaA, MarisaB): bomb duration and the invulnerability it grants.
cdef long BOMB_DURATIONS[4]
BOMB_DURATIONS[:] = [300, 140, 250, 300]
cdef long BOMB_INVULNERABILITY[4]
BOMB_INVULNERABILITY[:] = [360, 200, 300, 360]


cdef class Player(Element):
    def __init__(self, long number, anm, long character=0, long continues=0,
                 long power=0, long lives=2, long bombs=3, long score=0):
        Element.__init__(self, (192, 384))

        self.number = number
        self.character = character # ReimuA/ReimuB/MarisaA/MarisaB/...

        self.score = score
        self.effective_score = score
        self.lives = lives
        self.bombs = bombs
        self.continues = continues
        self.power = power

        self.continues_used = 0
        self.miss = 0
        self.bombs_used = 0

        self.graze = 0
        self.points = 0
        self.rewards = 0

        self.state = PLAYER_SPAWNING
        self.state_timer = 120
        self.respawn_timer = 8
        self.bullet_grace_period = 0
        self.invulnerable_time = 0
        self.bomb_active = False
        self.bomb_time = 0
        self.bomb_duration = 0
        self.last_keystate = 0
        self.touchable = True
        self.focused = False

        self.power_bonus = 0 # Never goes over 30.

        self._game = None
        self.anm = anm

        self.speeds = (self.sht.horizontal_vertical_speed,
                       self.sht.diagonal_speed,
                       self.sht.horizontal_vertical_focused_speed,
                       self.sht.diagonal_focused_speed)

        self.fire_time = 0

        self.direction = 0

        self.set_anim(0)

        self.death_time = 0


    cdef bint set_anim(self, index) except True:
        self.sprite = Sprite()
        self.anmrunner = ANMRunner(self.anm, index, self.sprite)


    cdef bint play_sound(self, str name) except True:
        self._game.sfx_player.play('%s.wav' % name)


    cdef bint collide(self) except True:
        # Player::Die: only an ALIVE player dies; the death is committed respawn_timer frames later.
        if self.state != PLAYER_ALIVE:
            return False
        self.state = PLAYER_DEAD
        self.state_timer = 0
        self.death_time = self._game.frame
        self.touchable = False  # no graze, hits or pickups while DEAD or SPAWNING


    cdef bint update_bomb(self) except True:
        # Timings from the per-shot-type bomb callbacks (BombData.cpp). The bomb's effect on
        # bullets and enemies is still PyTouhou's approximation, not the per-shot-type port.
        if self.bomb_time >= self.bomb_duration:
            self.bomb_active = False
            self._game.unset_player_bomb()
            return False
        if self.bomb_time == 0:
            self.bomb_duration = BOMB_DURATIONS[self.character % 4]
            self.state_timer = BOMB_INVULNERABILITY[self.character % 4]
        self._game.change_bullets_into_star_items()
        self.state = PLAYER_INVULNERABLE
        self.touchable = True
        self.death_time = 0
        self.bomb_time += 1


    cdef bint commit_death(self) except True:
        # respawn_timer ran out without a deathbomb: drop items and lose power (lives and bombs
        # change at respawn, 30 frames after the hit).
        cdef long i
        self.miss += 1
        self._game.cancel_player_lasers()
        if self.lives > 0:
            self._game.drop_bonus(self.x, self.y, 2, player=self,
                                  end_pos=(self._game.prng.rand_double() * 288 + 48,
                                           self._game.prng.rand_double() * 192 - 64))
            for i in range(5):
                self._game.drop_bonus(self.x, self.y, 0, player=self,
                                      end_pos=(self._game.prng.rand_double() * 288 + 48,
                                               self._game.prng.rand_double() * 192 - 64))
            if self.power <= 16:
                self.power = 0
            else:
                self.power -= 16
        else:
            for i in range(5):
                self._game.drop_bonus(self.x, self.y, 4, player=self,
                                      end_pos=(self._game.prng.rand_double() * 288 + 48,
                                               self._game.prng.rand_double() * 192 - 64))
            self.power = 0
        self.sprite.mirrored = False
        self.sprite.blendfunc = 0
        self.sprite._rescale[:] = [0.75, 1.5]
        self.sprite.fade(26, 96)
        self.sprite.scale_in(26, 0., 2.5)


    cdef bint use_continue(self) except True:
        #TODO: display a menu to ask the players if they want to continue.
        if self.continues == 0:
            raise GameOver
        # Don’t decrement if it’s infinite.
        if self.continues >= 0:
            self.continues -= 1
        self.continues_used += 1
        self.score = self.continues_used if self.continues_used <= 9 else 9
        self.effective_score = 0
        self.lives = 2 #TODO: use the right default.
        self.bombs = 3 #TODO: use the right default.
        self.power = 0
        self.graze = 0
        self.points = 0


    cdef bint set_flash(self, bint dark) except True:
        cdef long i
        cdef long value = 64 if dark else 255
        if self.sprite._color[0] != value:
            for i in range(3):
                self.sprite._color[i] = value
            self.sprite.changed = True


    def start_focusing(self):
        self.focused = True


    def stop_focusing(self):
        self.focused = False


    cdef bint fire(self) except True:
        cdef long shot_power

        sht = self.focused_sht if self.focused else self.sht

        # Don’t use min() since sht.shots could be an empty dict.
        power = 999
        for shot_power in sht.shots:
            if self.power < shot_power:
                power = power if power < shot_power else shot_power

        bullets = self._game.players_bullets
        lasers = self._game.players_lasers
        nb_bullets_max = self._game.nb_bullets_max

        if self.fire_time % 5 == 0:
            self.play_sound('plst00')

        for shot in sht.shots[power]:
            origin = <Element>(self.orbs[shot.orb - 1] if shot.orb else self)
            shot_type = <unsigned char>shot.type

            if shot_type == 3:
                if self.fire_time != 30:
                    continue

                #TODO: number can do very surprising things, like removing any
                # bullet creation from enemies with 3. For now, crash when not
                # an actual laser number.
                number = <long>shot.delay
                if lasers[number] is not None:
                    continue

                laser_type = LaserType(self.anm, shot.sprite % 256, 68)
                lasers[number] = PlayerLaser(laser_type, 0, (shot.hitbox[0] / 2., shot.hitbox[1] / 2.), shot.damage, shot.angle, shot.speed, shot.interval, origin)
                continue

            if (self.fire_time + shot.delay) % shot.interval != 0:
                continue

            if nb_bullets_max != 0 and len(bullets) == nb_bullets_max:
                break

            x = origin.x + <double>shot.pos[0]
            y = origin.y + <double>shot.pos[1]

            #TODO: find a better way to do that.
            bullet_type = BulletType(self.anm, shot.sprite % 256,
                                     shot.sprite % 256 + 32, #TODO: find the real cancel anim
                                     0, 0, 0, 0.)
            #TODO: Type 1 (homing bullets)
            if shot_type == 2:
                #TODO: triple-check acceleration!
                bullets.append(Bullet((x, y), bullet_type, 0,
                                      shot.angle, shot.speed,
                                      (-1, 0, 0, 0, 0.15, -pi/2., 0., 0.),
                                      16, self, self._game, player=self.number,
                                      damage=shot.damage, hitbox=(shot.hitbox[0] / 2., shot.hitbox[1] / 2.)))
            else:
                bullets.append(Bullet((x, y), bullet_type, 0,
                                      shot.angle, shot.speed,
                                      (0, 0, 0, 0, 0., 0., 0., 0.),
                                      0, self, self._game, player=self.number,
                                      damage=shot.damage, hitbox=(shot.hitbox[0] / 2., shot.hitbox[1] / 2.)))


    cpdef update(self, long keystate):
        """One frame of the player, ported from Player::OnUpdate in the EoSD 1.02h decompilation.

        Order matches the original: bomb (start or continue), death/respawn state machine, the
        post-respawn bullet clear, invulnerability countdown, then movement/focus/shot input
        (skipped while DEAD or SPAWNING).
        """
        cdef double dx, dy
        cdef long pressed = keystate & ~self.last_keystate
        self.last_keystate = keystate

        # Bomb. Pressing X while DEAD with respawn_timer > 0 is the deathbomb: the bomb sets the
        # state back to INVULNERABLE before the death is committed.
        msg_active = self._game.msg_runner is not None and not self._game.msg_runner.ended
        if self.bomb_active:
            self.update_bomb()
        elif (not msg_active and self.respawn_timer != 0 and self.bombs > 0 and pressed & 2):
            self.bombs_used += 1
            self.bombs -= 1
            self.bomb_active = True
            self.bomb_time = 0
            self.bomb_duration = 999
            self._game.set_player_bomb()
            self.update_bomb()

        if self.state == PLAYER_DEAD:
            if self.respawn_timer != 0:
                self.respawn_timer -= 1
                if self.respawn_timer == 0:
                    self.commit_death()
            elif self.state_timer >= 30:
                self.state = PLAYER_SPAWNING
                self.x = float(self._game.width) / 2.
                self.y = float(self._game.height) - 64.
                self.state_timer = 0
                self.direction = 0
                self.sprite = Sprite()
                self.anmrunner = ANMRunner(self.anm, 0, self.sprite)
                self.sprite._color[3] = 128
                self.sprite._rescale[:] = [0., 2.5]
                self.sprite.fade(30, 255)
                self.sprite.blendfunc = 1
                self.sprite.scale_in(30, 1., 1.)
                if self.lives <= 0:
                    self.use_continue()
                else:
                    self.lives -= 1
                    self.bombs = 3

        if self.state == PLAYER_SPAWNING:
            self.bullet_grace_period = 90
            self.respawn_timer = 0
            if self.state_timer >= 30:
                self.state = PLAYER_INVULNERABLE
                self.state_timer = 240
                self.respawn_timer = 6
                self.touchable = True
                self.death_time = 0
                self.sprite.blendfunc = 0
                self.sprite.changed = True

        if self.bullet_grace_period != 0:
            self.bullet_grace_period -= 1
            self._game.cancel_bullets()

        if self.state == PLAYER_INVULNERABLE:
            self.state_timer -= 1
            if self.state_timer <= 0:
                self.state = PLAYER_ALIVE
                self.state_timer = 0
            self.set_flash(self.state_timer > 0 and self.state_timer % 8 < 2)
        else:
            self.state_timer += 1
        self.invulnerable_time = self.state_timer if self.state == PLAYER_INVULNERABLE else 0

        if self.state != PLAYER_DEAD and self.state != PLAYER_SPAWNING:
            speed, diag_speed = self.speeds[2:] if self.focused else self.speeds[:2]
            try:
                dx, dy = {16: (0., -speed), 32: (0., speed), 64: (-speed, 0.), 128: (speed, 0.),
                          16|64: (-diag_speed, -diag_speed), 16|128: (diag_speed, -diag_speed),
                          32|64: (-diag_speed, diag_speed), 32|128:  (diag_speed, diag_speed)}[keystate & (16|32|64|128)]
            except KeyError:
                dx, dy = 0., 0.

            if dx < 0 and self.direction != -1:
                self.set_anim(1)
                self.direction = -1
            elif dx > 0 and self.direction != +1:
                self.set_anim(3)
                self.direction = +1
            elif dx == 0 and self.direction != 0:
                self.set_anim({-1: 2, +1: 4}[self.direction])
                self.direction = 0

            self.x += dx
            self.y += dy

            if self.x < 8.:
                self.x = 8.
            if self.x > self._game.width - 8:
                self.x = self._game.width - 8.
            if self.y < 16.:
                self.y = 16.
            if self.y > self._game.height - 16:
                self.y = self._game.height -16.

            if not self.focused and keystate & 4:
                self.start_focusing()
            elif self.focused and not keystate & 4:
                self.stop_focusing()

            if keystate & 1 and self.fire_time == 0:
                self.fire_time = 30
            if self.fire_time > 0:
                self.fire()
                self.fire_time -= 1

        self.anmrunner.run_frame()

