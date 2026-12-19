#pragma once
// C API of the headless EoSD engine (see th06_headless.cpp).
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TH06_MAX_STAGES 7

enum
{
    TH06_IN_GAME = 0,     // gameplay (a stage) is running
    TH06_OUT_OF_GAME = 1, // menus, results, ending: the game or replay is over
    TH06_EXITED = 2,
    TH06_ERROR = 3,
};

typedef struct th06_stage_end
{
    int32_t valid;
    int32_t stage;
    int32_t frames; // replay frame counter when the stage ended
    uint32_t score;
    uint32_t gui_score;
    int32_t lives;
    int32_t bombs;
    int32_t power;
    int32_t rank;
    int32_t sub_rank;
    int32_t point_items;
    int32_t power_item_count;
    int32_t deaths;
    int32_t bombs_used;
    int32_t graze_in_stage;
    int32_t point_items_in_stage;
} th06_stage_end;

typedef struct th06_state
{
    int32_t supervisor_state;
    int32_t stage;
    uint32_t score;
    int32_t lives;
    int32_t bombs;
    int32_t power;
    int32_t rank;
    int32_t deaths;     // hits, including ones cancelled by a deathbomb
    int32_t bombs_used;
    float player_x;
    float player_y;
    int32_t player_state; // 0 alive, 1 spawning, 2 dead (deathbomb window, then respawn), 3 invulnerable
    int32_t replay_frame;
    // live-play fields
    int32_t misses;          // deaths that were committed (the deathbomb window ran out)
    int32_t respawn_timer;   // frames left in the deathbomb window while player_state == 2
    int32_t invulnerable_frames;
    int32_t bomb_active;
    int32_t graze;           // graze count this stage
    int32_t items_collected; // item pickups this game
    int32_t point_items;
    int32_t msg_active;      // a dialogue or stage-result script is running
    int32_t in_retry_menu;   // game over
    int32_t boss_present;
    float boss_x;
    float boss_y;
    float player_hitbox;     // half-extent
    int32_t frame;           // frames stepped since the game started
    int32_t input;           // key bits the game used on the last frame (a replay's keys during playback)
    float boss_life;           // the boss health bar: life / max life of the current phase (0 without a boss)
    int32_t boss_time_left;    // frames until the boss phase times out, -1 when it has no timer
    int32_t spellcard_active;
} th06_state;

// Rows written by the th06_get_* functions (floats per entity).
// Bullets: x, y, vx, vy, half width, half height, spawning (1 = visible but not lethal yet), then what
// the bullet's script will do to its velocity: ax, ay (change per frame now), frames until its next
// scheduled direction change (-1 = none), vx and vy after that change (an aimed change uses the
// player's current position), bounces off the field edges (0/1).
#define TH06_BULLET_FIELDS 13
#define TH06_LASER_FIELDS 8  // origin x, origin y, angle, start offset, end offset, half width, state, start progress
#define TH06_ENEMY_FIELDS 6  // x, y, half width, half height, is boss, life
#define TH06_ITEM_FIELDS 3   // x, y, type

#define TH06_INPUT_QUIT (1 << 16) // th06_read_input: the window was closed

// render: 0 = no window (draws nothing), 1 = open the game window.
int th06_init(const char *game_dir, int render);
// Returns non-zero, starting nothing, for a file the game would not list: not a replay, a wrong
// checksum, or recorded by another game version.
int th06_start_replay(const char *replay_path, int stage, int difficulty, int shottype, int lives, int bombs);
// Start one stage as stage practice does (power 0/64/128 by stage). lives = spare lives. seed < 0 keeps
// the generator's current state. A game already running is abandoned.
int th06_start_game(int stage, int difficulty, int shottype, int lives, int bombs, int seed);
int th06_step(unsigned short input);
int th06_stage_end_info(int stage, th06_stage_end *out);
void th06_get_state(th06_state *out);
int th06_data_version(void); // 0x102, or 0x100 when 1.00 data was loaded
void th06_set_lives(int lives);
// on = 0: a respawn leaves the bomb stock as it is, so a game has one stock (what it started with plus
// bomb items) however often the player is hit. on = 1: the original's refill to 3 at every respawn; this
// is the state after th06_init, and th06_start_replay sets it again (a replay needs the original's rules).
void th06_set_bomb_refill(int on);
int th06_get_bullets(float *out, int max_rows);
int th06_get_lasers(float *out, int max_rows);
int th06_get_enemies(float *out, int max_rows);
int th06_get_items(float *out, int max_rows);
// Keyboard/controller state as game button bits (rendered mode), plus TH06_INPUT_QUIT.
int th06_read_input(void);
// Copy the last drawn frame (640x480 RGBA, top row first) into out. Returns 0 if a frame was captured.
int th06_read_frame(unsigned char *out);

// Replace a game file (by its entry name, e.g. "ecldata1.ecl" or "msg1.dat") with the caller's data from the
// next time the game loads it; data NULL removes the replacement. Used for generated stages.
void th06_set_file_override(const char *name, const unsigned char *data, int size);
void th06_clear_file_overrides(void);
// Copy a game file (an archive entry name such as "ecldata1.ecl") into out (up to max_size bytes; out may
// be NULL). Returns the file's size, or -1 if there is no such file. Needs th06_init first.
int th06_read_game_file(const char *name, unsigned char *out, int max_size);

// The gym's observation (TouhouGym._get_obs in src/touhou_gym.py), for callers without numpy: the web
// player runs the policy on it. Entity tables hold their rows first (n_* of them) and zeros after.
#define TH06_OBS_PLAYER_FEATURES 9
#define TH06_OBS_BOSS_FEATURES 6
#define TH06_OBS_BULLET_FEATURES 17
#define TH06_OBS_LASER_FEATURES 11
#define TH06_OBS_ENEMY_FEATURES 5
#define TH06_OBS_ITEM_FEATURES 4
#define TH06_OBS_MAX_BULLETS 640
#define TH06_OBS_MAX_LASERS 64
#define TH06_OBS_MAX_ENEMIES 64 // the nearest ones, when the game has more
#define TH06_OBS_MAX_ITEMS 64   // likewise

typedef struct th06_observation
{
    int32_t n_bullets;
    int32_t n_lasers;
    int32_t n_enemies;
    int32_t n_items;
    float player[TH06_OBS_PLAYER_FEATURES];
    float boss[TH06_OBS_BOSS_FEATURES];
    float closest_bullet[TH06_OBS_BULLET_FEATURES];
    float closest_item[TH06_OBS_ITEM_FEATURES];
    float closest_enemy[TH06_OBS_ENEMY_FEATURES];
    float bullets[TH06_OBS_MAX_BULLETS * TH06_OBS_BULLET_FEATURES];
    float lasers[TH06_OBS_MAX_LASERS * TH06_OBS_LASER_FEATURES];
    float enemies[TH06_OBS_MAX_ENEMIES * TH06_OBS_ENEMY_FEATURES];
    float items[TH06_OBS_MAX_ITEMS * TH06_OBS_ITEM_FEATURES];
} th06_observation;

// lives_fraction: the remaining hits as a fraction of the episode's budget (the gym's
// _lives_fraction), which the caller tracks; 1.0 when invincible.
void th06_obs(float lives_fraction, th06_observation *out);
// Byte offsets of th06_observation's fields in declaration order (13 of them), then its size: for
// callers that read the struct from raw memory (JavaScript).
void th06_obs_layout(int32_t *out);

// Sound effects in a rendered game (off after th06_init). The library mixes them from th06_step, so
// they play only while the game is stepped at about 60 fps. The WebAssembly build only.
void th06_set_sound(int on);

// Hooks called from the game code (TH06_HEADLESS builds only).
void th06_headless_stage_finished(int32_t frames);
void th06_headless_stage_started(void);

#ifdef __cplusplus
}
#endif
