from pytouhou.game.element cimport Element
from pytouhou.game.game cimport Game

cdef class Player(Element):
    cdef public Game _game
    cdef public long death_time
    cdef public bint touchable, focused
    cdef public long character, score, effective_score, lives, bombs, power, rewards
    cdef public long graze, points

    cdef long number
    cdef public long invulnerable_time, bomb_time, bombs_used, miss
    cdef public long state, state_timer, respawn_timer, bullet_grace_period
    cdef public bint bomb_active
    cdef long bomb_duration, last_keystate
    cdef long power_bonus, continues, continues_used

    cdef object anm
    cdef tuple speeds
    cdef long fire_time, direction

    cdef bint set_anim(self, index) except True
    cdef bint play_sound(self, str name) except True
    cdef bint collide(self) except True
    cdef bint update_bomb(self) except True
    cdef bint commit_death(self) except True
    cdef bint use_continue(self) except True
    cdef bint set_flash(self, bint dark) except True
    cdef bint fire(self) except True
    cpdef update(self, long keystate)
