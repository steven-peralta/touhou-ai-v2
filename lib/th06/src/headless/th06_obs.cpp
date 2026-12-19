// The gym's observation, computed in the library for callers without numpy (the web player).
//
// This must give what TouhouGym._get_obs (src/touhou_gym.py) gives: the same features in the same
// order, float32 arithmetic where numpy uses float32 and double where Python uses its own floats.
// src/obs_check.py compares the two over whole episodes; run it after changing either.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include <cstddef>

#include "th06_headless.h"

namespace
{
const float GAME_WIDTH = 384.0f, GAME_HEIGHT = 448.0f;
const float NEAR_SCALE = 48.0f, HITBOX_SCALE = 32.0f, VELOCITY_SCALE = 8.0f, ACCEL_SCALE = 0.5f;
const float DIR_CHANGE_FRAMES = 120.0f;
const double BOSS_TIME_FRAMES = 3600.0, MAX_POWER = 128.0, DEATHBOMB_FRAMES = 8.0;
const double MAX_BOMBS = 8.0, INVULNERABLE_FRAMES = 360.0;
const int PLAYER_DEAD = 2;
const float LASER_STARTING = 0.0f, LASER_STARTED = 1.0f;

// The engine's tables (th06_engine.py MAX_*): every entity the game can hold.
const int RAW_BULLETS = 640, RAW_LASERS = 64, RAW_ENEMIES = 257, RAW_ITEMS = 513;

float s_Bullets[RAW_BULLETS * TH06_BULLET_FIELDS];
float s_Lasers[RAW_LASERS * TH06_LASER_FIELDS];
float s_Enemies[RAW_ENEMIES * TH06_ENEMY_FIELDS];
float s_Items[RAW_ITEMS * TH06_ITEM_FIELDS];
float s_Rows[RAW_ITEMS * TH06_OBS_ENEMY_FEATURES]; // unclipped rows of enemies or items, before the nearest are picked
int s_Order[RAW_ITEMS];

inline float Clip(float v)
{
    return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
}

// The row closest to the player (gym_utils.closest_entity): the first of the smallest dx^2 + dy^2.
void Closest(const float *rows, int n, int features, float *out)
{
    std::memset(out, 0, features * sizeof(float));
    int best = -1;
    float bestDist = 0.0f;
    for (int i = 0; i < n; i++)
    {
        const float *row = rows + i * features;
        if (!(row[0] > 0.0f))
        {
            continue;
        }
        const float dist = row[1] * row[1] + row[2] * row[2];
        if (best < 0 || dist < bestDist)
        {
            best = i;
            bestDist = dist;
        }
    }
    if (best >= 0)
    {
        std::memcpy(out, rows + best * features, features * sizeof(float));
    }
}

// rows (present, dx, dy, ...) cut down to the max closest to the player, in order of distance; all of
// them, in table order, when they fit (touhou_gym._nearest). Clipped into out.
int NearestClipped(const float *rows, int n, int features, int max, float *out)
{
    if (n <= max)
    {
        for (int i = 0; i < n * features; i++)
        {
            out[i] = Clip(rows[i]);
        }
        return n;
    }
    std::iota(s_Order, s_Order + n, 0);
    std::stable_sort(s_Order, s_Order + n, [&](int a, int b) {
        const float *ra = rows + a * features, *rb = rows + b * features;
        return ra[1] * ra[1] + ra[2] * ra[2] < rb[1] * rb[1] + rb[2] * rb[2];
    });
    for (int i = 0; i < max; i++)
    {
        const float *row = rows + s_Order[i] * features;
        for (int f = 0; f < features; f++)
        {
            out[i * features + f] = Clip(row[f]);
        }
    }
    return max;
}
} // namespace

extern "C" void th06_obs(float lives_fraction, th06_observation *out)
{
    std::memset(out, 0, sizeof(*out));
    th06_state state;
    th06_get_state(&state);
    const float px = state.player_x, py = state.player_y;

    // The player's row is computed by Python in double precision and rounded once.
    {
        const double x = px, y = py, h = state.player_hitbox;
        out->player[0] = (float)((x + h) / GAME_WIDTH);
        out->player[1] = (float)((x - h) / GAME_WIDTH);
        out->player[2] = (float)((y + h) / GAME_HEIGHT);
        out->player[3] = (float)((y - h) / GAME_HEIGHT);
        out->player[4] = lives_fraction;
        out->player[5] = (float)(state.bombs / MAX_BOMBS);
        out->player[6] = (float)std::min(state.invulnerable_frames / INVULNERABLE_FRAMES, 1.0);
        out->player[7] = (float)std::min(state.power / MAX_POWER, 1.0);
        out->player[8] =
            state.player_state == PLAYER_DEAD ? (float)std::min(state.respawn_timer / DEATHBOMB_FRAMES, 1.0) : 0.0f;
    }

    // bullets: x, y, vx, vy, half width, half height, spawning, ax, ay, frames to the next direction
    // change (-1 = none), vx and vy after it, bounces
    const int nBullets = th06_get_bullets(s_Bullets, RAW_BULLETS);
    for (int i = 0; i < nBullets; i++)
    {
        const float *b = s_Bullets + i * TH06_BULLET_FIELDS;
        float *row = out->bullets + i * TH06_OBS_BULLET_FEATURES;
        const float dx = b[0] - px, dy = b[1] - py;
        const bool turns = b[9] >= 0.0f;
        row[0] = 1.0f;
        row[1] = Clip(dx / GAME_WIDTH);
        row[2] = Clip(dy / GAME_HEIGHT);
        row[3] = Clip(dx / NEAR_SCALE);
        row[4] = Clip(dy / NEAR_SCALE);
        row[5] = Clip(b[2] / VELOCITY_SCALE);
        row[6] = Clip(b[3] / VELOCITY_SCALE);
        row[7] = Clip(b[4] / HITBOX_SCALE);
        row[8] = Clip(b[5] / HITBOX_SCALE);
        row[9] = Clip(b[6]);
        row[10] = Clip(b[7] / ACCEL_SCALE);
        row[11] = Clip(b[8] / ACCEL_SCALE);
        row[12] = turns ? 1.0f : 0.0f;
        row[13] = turns ? Clip(b[9] / DIR_CHANGE_FRAMES) : 0.0f;
        row[14] = Clip(b[10] / VELOCITY_SCALE);
        row[15] = Clip(b[11] / VELOCITY_SCALE);
        row[16] = Clip(b[12]);
    }
    out->n_bullets = nBullets;

    // lasers: origin x, origin y, angle, start offset, end offset, half width, state, start progress.
    // The row describes the point of the beam closest to the player.
    const int nLasers = th06_get_lasers(s_Lasers, RAW_LASERS);
    for (int i = 0; i < nLasers; i++)
    {
        const float *l = s_Lasers + i * TH06_LASER_FIELDS;
        float *row = out->lasers + i * TH06_OBS_LASER_FEATURES;
        const float c = cosf(l[2]), s = sinf(l[2]);
        const float lo = l[3], hi = std::max(l[3], l[4]);
        float along = (px - l[0]) * c + (py - l[1]) * s;
        along = along < lo ? lo : (along > hi ? hi : along);
        const float dx = l[0] + along * c - px, dy = l[1] + along * s - py;
        row[0] = 1.0f;
        row[1] = Clip(dx / GAME_WIDTH);
        row[2] = Clip(dy / GAME_HEIGHT);
        row[3] = Clip(dx / NEAR_SCALE);
        row[4] = Clip(dy / NEAR_SCALE);
        row[5] = Clip(c);
        row[6] = Clip(s);
        row[7] = Clip(l[5] / HITBOX_SCALE);
        row[8] = l[6] == LASER_STARTED ? 1.0f : 0.0f;
        row[9] = l[6] == LASER_STARTING ? 1.0f : 0.0f;
        row[10] = Clip(l[7]);
    }
    out->n_lasers = nLasers;

    // enemies: x, y, half width, half height, is boss, life
    const int nEnemies = th06_get_enemies(s_Enemies, RAW_ENEMIES);
    for (int i = 0; i < nEnemies; i++)
    {
        const float *e = s_Enemies + i * TH06_ENEMY_FIELDS;
        float *row = s_Rows + i * TH06_OBS_ENEMY_FEATURES;
        row[0] = 1.0f;
        row[1] = (e[0] - px) / GAME_WIDTH;
        row[2] = (e[1] - py) / GAME_HEIGHT;
        row[3] = e[2] / HITBOX_SCALE;
        row[4] = e[3] / HITBOX_SCALE;
    }
    out->n_enemies = NearestClipped(s_Rows, nEnemies, TH06_OBS_ENEMY_FEATURES, TH06_OBS_MAX_ENEMIES, out->enemies);

    // items: x, y, type
    const int nItems = th06_get_items(s_Items, RAW_ITEMS);
    for (int i = 0; i < nItems; i++)
    {
        const float *it = s_Items + i * TH06_ITEM_FIELDS;
        float *row = s_Rows + i * TH06_OBS_ITEM_FEATURES;
        row[0] = 1.0f;
        row[1] = (it[0] - px) / GAME_WIDTH;
        row[2] = (it[1] - py) / GAME_HEIGHT;
        row[3] = it[2] / 6.0f;
    }
    out->n_items = NearestClipped(s_Rows, nItems, TH06_OBS_ITEM_FEATURES, TH06_OBS_MAX_ITEMS, out->items);

    if (state.boss_present)
    {
        // Python floats again: double precision, rounded once, then clipped.
        const double dx = (double)state.boss_x - (double)px, dy = (double)state.boss_y - (double)py;
        out->boss[0] = 1.0f;
        out->boss[1] = Clip((float)(dx / GAME_WIDTH));
        out->boss[2] = Clip((float)(dy / GAME_HEIGHT));
        out->boss[3] = Clip(state.boss_life);
        out->boss[4] = Clip((float)state.spellcard_active);
        out->boss[5] = Clip(state.boss_time_left >= 0 ? (float)(state.boss_time_left / BOSS_TIME_FRAMES) : 1.0f);
    }

    Closest(out->bullets, out->n_bullets, TH06_OBS_BULLET_FEATURES, out->closest_bullet);
    Closest(out->items, out->n_items, TH06_OBS_ITEM_FEATURES, out->closest_item);
    Closest(out->enemies, out->n_enemies, TH06_OBS_ENEMY_FEATURES, out->closest_enemy);
}

extern "C" void th06_obs_layout(int32_t *out)
{
    const size_t offsets[] = {
        offsetof(th06_observation, n_bullets),      offsetof(th06_observation, n_lasers),
        offsetof(th06_observation, n_enemies),      offsetof(th06_observation, n_items),
        offsetof(th06_observation, player),         offsetof(th06_observation, boss),
        offsetof(th06_observation, closest_bullet), offsetof(th06_observation, closest_item),
        offsetof(th06_observation, closest_enemy),  offsetof(th06_observation, bullets),
        offsetof(th06_observation, lasers),         offsetof(th06_observation, enemies),
        offsetof(th06_observation, items),          sizeof(th06_observation),
    };
    for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); i++)
    {
        out[i] = (int32_t)offsets[i];
    }
}
