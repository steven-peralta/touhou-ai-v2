// Headless driver for the EoSD port: no window, no audio, frames stepped by the caller.
//
// The game runs exactly as GameWindow::Render would (draw chain, then calc chain) with a
// graphics backend that draws nothing. Input comes from th06_step's argument instead of
// the keyboard. Exposed as a plain C API for Python (ctypes).

#include <cstdlib>
#include <SDL2/SDL.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "../AnmManager.hpp"
#include "../Chain.hpp"
#include "../GameErrorContext.hpp"
#include "../BulletManager.hpp"
#include "../Controller.hpp"
#include "../EnemyManager.hpp"
#include "../FileSystem.hpp"
#include "../GameManager.hpp"
#include "../Gui.hpp"
#include "../ItemManager.hpp"
#include "../GameWindow.hpp"
#include "../Player.hpp"
#include "../SoundPlayer.hpp"
#include "../ReplayManager.hpp"
#include "../Stage.hpp"
#include "../Supervisor.hpp"
#include "../i18n.hpp"
#include "../utils.hpp"
#include "NullGfx.hpp"
#include "th06_headless.h"

extern ReplayManager *g_ReplayManager;

// Read by the TH06_HEADLESS hooks in Controller.cpp, Supervisor.cpp and ReplayManager.cpp.
u16 g_HeadlessInput = 0;
bool g_HeadlessAutostart = false;
std::string g_HeadlessBaseDir;
int g_HeadlessSeed = -1;
int g_HeadlessItemsCollected = 0;
bool g_HeadlessBombRefill = true; // read by Player.cpp at the respawn
extern bool g_HeadlessExiting;  // Chain.cpp

u16 HeadlessReadDevices(void);

static bool s_Render = false;
static i32 s_Misses = 0;
static i32 s_Frame = 0;
static bool s_WasPendingDeath = false;
static bool s_HaveFrame = false;
static u8 s_FramePixels[GAME_WINDOW_WIDTH * GAME_WINDOW_HEIGHT * 4];
i32 g_HeadlessDataVersion = GAME_VERSION;
#ifdef __EMSCRIPTEN__
static bool s_Sound = false;
static bool s_SoundInitialized = false;
#endif

static th06_stage_end s_StageEnds[TH06_MAX_STAGES + 1];
static i32 s_PlayingStage = 0;
static bool s_Initialized = false;
static i32 s_LastReplayFrame = 0;

extern "C" void th06_headless_stage_finished(i32 frames)
{
    // Called before a replay loads the next stage (and when the replay manager goes away):
    // the game state still belongs to the stage that just ended.
    if (s_PlayingStage <= 0 || s_PlayingStage > TH06_MAX_STAGES || s_StageEnds[s_PlayingStage].valid)
    {
        return;
    }
    th06_stage_end *end = &s_StageEnds[s_PlayingStage];
    end->valid = 1;
    end->stage = s_PlayingStage;
    end->frames = frames;
    end->score = g_GameManager.score;
    end->gui_score = g_GameManager.guiScore;
    end->lives = g_GameManager.livesRemaining;
    end->bombs = g_GameManager.bombsRemaining;
    end->power = g_GameManager.currentPower;
    end->rank = g_GameManager.rank;
    end->sub_rank = g_GameManager.subRank;
    end->point_items = g_GameManager.pointItemsCollected;
    end->power_item_count = g_GameManager.powerItemCountForScore;
    end->deaths = g_GameManager.deaths;
    end->bombs_used = g_GameManager.bombsUsed;
    end->graze_in_stage = g_GameManager.grazeInStage;
    end->point_items_in_stage = g_GameManager.pointItemsCollectedInStage;
}

extern "C" void th06_headless_stage_started(void)
{
    s_PlayingStage = g_GameManager.currentStage;
}

extern "C" int th06_init(const char *game_dir, int render)
{
    if (s_Initialized)
    {
        return 0;
    }
    g_HeadlessBaseDir = game_dir;
    while (g_HeadlessBaseDir.size() > 1 && g_HeadlessBaseDir.back() == '/')
    {
        g_HeadlessBaseDir.pop_back();
    }
    // Registered after the library's statics were constructed, so it runs before their destructors.
    std::atexit([] { g_HeadlessExiting = true; });
    SDL_Init(SDL_INIT_TIMER);
    if (g_Supervisor.LoadConfig(TH_CONFIG_FILE) != ZUN_SUCCESS)
    {
        return -2;
    }
    g_Supervisor.cfg.windowed = 1;
    s_Render = render != 0;
    if (s_Render)
    {
#ifdef __EMSCRIPTEN__
        // SDL would otherwise take every key press on the page; the page reads the keyboard itself.
        SDL_SetHint(SDL_HINT_EMSCRIPTEN_KEYBOARD_ELEMENT, "#canvas");
#endif
        GameWindow::CreateGameWindow();
    }
    g_AnmManager = new AnmManager();
    if (!s_Render)
    {
        g_GfxBackend = new NullGfx();
    }
    if (GameWindow::InitD3dRendering() != ZUN_SUCCESS)
    {
        return -3;
    }
    if (s_Render)
    {
        Controller::ResetKeyboard();
    }
    if (Supervisor::RegisterChain() != ZUN_SUCCESS)
    {
        g_GameErrorContext.Flush();  // writes ./log.txt in the game directory
        return -4;
    }
    s_Initialized = true;
    return 0;
}

// Whether ReplayManager will accept the file: T6RP, checksum right, recorded by this game version.
static bool ReplayIsPlayable(const char *path)
{
    FILE *file = std::fopen(path, "rb");
    if (file == NULL)
    {
        return false;
    }
    std::fseek(file, 0, SEEK_END);
    long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    bool playable = false;
    if (size >= (long)sizeof(ReplayHeader))
    {
        // ValidateReplayData deobfuscates in place, so it gets its own copy
        u8 *data = (u8 *)std::malloc(size);
        if (data != NULL && std::fread(data, 1, size, file) == (size_t)size)
        {
            playable = ReplayManager::ValidateReplayData((ReplayHeader *)data, (i32)size) == ZUN_SUCCESS;
        }
        std::free(data);
    }
    std::fclose(file);
    return playable;
}

extern "C" int th06_start_replay(const char *replay_path, int stage, int difficulty, int shottype, int lives,
                                 int bombs)
{
    // The original only lists replays that pass this check. Without it ReplayManager's added callback
    // fails (another game version, a bad checksum) and playback reads an input pointer never set.
    if (!ReplayIsPlayable(replay_path))
    {
        return 1;
    }
    // Same setup as MainMenu's replay selection; the supervisor then starts the game directly.
    std::memset(s_StageEnds, 0, sizeof(s_StageEnds));
    s_PlayingStage = 0;
    s_LastReplayFrame = 0;
    g_HeadlessSeed = -1;
    g_HeadlessBombRefill = true;
    g_GameManager.isInPracticeMode = 0;
    g_GameManager.isInReplay = 1;
    g_GameManager.demoMode = 0;
    g_Supervisor.framerateMultiplier = 1.0;
    std::snprintf((char *)g_GameManager.replayFile, sizeof(g_GameManager.replayFile), "%s", replay_path);
    g_GameManager.difficulty = (Difficulty)difficulty;
    g_GameManager.character = shottype / 2;
    g_GameManager.shotType = shottype % 2;
    g_GameManager.livesRemaining = lives;
    g_GameManager.bombsRemaining = bombs;
    g_GameManager.currentStage = stage - 1;
    g_HeadlessAutostart = true;
    return 0;
}

extern "C" int th06_start_game(int stage, int difficulty, int shottype, int lives, int bombs, int seed)
{
    std::memset(s_StageEnds, 0, sizeof(s_StageEnds));
    s_PlayingStage = 0;
    s_LastReplayFrame = 0;
    s_Misses = 0;
    s_Frame = 0;
    s_WasPendingDeath = false;
    g_HeadlessItemsCollected = 0;
    g_HeadlessSeed = seed;
    g_GameManager.isInReplay = 0;
    g_GameManager.demoMode = 0;
    g_GameManager.isInPracticeMode = 1;
    g_GameManager.isInRetryMenu = 0;
    g_GameManager.isGameCompleted = 0;
    g_Supervisor.framerateMultiplier = 1.0;
    g_GameManager.difficulty = (Difficulty)difficulty;
    g_GameManager.character = shottype / 2;
    g_GameManager.shotType = shottype % 2;
    g_GameManager.livesRemaining = lives;
    g_GameManager.bombsRemaining = bombs;
    g_GameManager.currentStage = stage - 1;
    g_HeadlessAutostart = true;
    // Whatever is running (a game, or the screen after one) is dropped on the next step: the
    // supervisor treats this as "return to the menu", and the autostart hook starts the game there.
    g_Supervisor.curState = SUPERVISOR_STATE_MAINMENU;
    return 0;
}

static void DrawFrame()
{
    if (g_Supervisor.RedrawWholeFrame())
    {
        ZunViewport viewport;
        viewport.x = 0;
        viewport.y = 0;
        viewport.width = GAME_WINDOW_WIDTH;
        viewport.height = GAME_WINDOW_HEIGHT;
        viewport.minZ = 0.0;
        viewport.maxZ = 1.0;
        viewport.Set();
        g_GfxBackend->SetClearColor(((g_Stage.skyFog.color >> 16) & 0xFF) / 255.0f,
                                    ((g_Stage.skyFog.color >> 8) & 0xFF) / 255.0f,
                                    (g_Stage.skyFog.color & 0xFF) / 255.0f, (g_Stage.skyFog.color >> 24) / 255.0f);
        g_GfxBackend->Clear(CLEAR_COLOR_BUFFER | CLEAR_DEPTH_BUFFER);
        g_AnmManager->SetProjectionMode(PROJECTION_MODE_PERSPECTIVE);
        g_Supervisor.viewport.Set();
    }
    g_AnmManager->ClearVertexBuffer();
    g_AnmManager->flushesThisFrame = 0;
    g_Chain.RunDrawChain();
    g_AnmManager->SetCurrentTexture(0);
    g_AnmManager->FlushVertexBuffer();
}

extern "C" int th06_step(unsigned short input)
{
    g_HeadlessInput = input;
    // GameWindow::Render sets these from wall-clock timing; at a steady 60 fps both are exactly 1.
    g_Supervisor.framerateMultiplier = 1.0;
    g_Supervisor.effectiveFramerateMultiplier = 1.0;

    // Same order as GameWindow::Render: draw the current state, present it, then advance the game.
    DrawFrame();
    if (s_Render)
    {
#ifndef __EMSCRIPTEN__ // the page shows the canvas itself; reading every frame back would stall WebGL
        // Rows come back bottom-up from the framebuffer; flip them so the first row is the top.
        static u8 row[GAME_WINDOW_WIDTH * 4];
        g_GfxBackend->ReadPixels(0, 0, GAME_WINDOW_WIDTH, GAME_WINDOW_HEIGHT, s_FramePixels);
        for (i32 y = 0; y < GAME_WINDOW_HEIGHT / 2; y++)
        {
            u8 *top = s_FramePixels + y * sizeof(row);
            u8 *bottom = s_FramePixels + (GAME_WINDOW_HEIGHT - 1 - y) * sizeof(row);
            std::memcpy(row, top, sizeof(row));
            std::memcpy(top, bottom, sizeof(row));
            std::memcpy(bottom, row, sizeof(row));
        }
        s_HaveFrame = true;
#endif
        g_Supervisor.viewport.x = 0;
        g_Supervisor.viewport.y = 0;
        g_Supervisor.viewport.width = GAME_WINDOW_WIDTH;
        g_Supervisor.viewport.height = GAME_WINDOW_HEIGHT;
        g_AnmManager->SetProjectionMode(PROJECTION_MODE_PERSPECTIVE);
        g_Supervisor.viewport.Set();
        GameWindow::Present();
    }
    i32 res = g_Chain.RunCalcChain();
#ifdef __EMSCRIPTEN__
    if (s_Sound)
    {
        g_SoundPlayer.PlaySounds();
        g_SoundPlayer.PumpAudio();
    }
    else
    {
        g_SoundPlayer.DropSounds();
    }
#endif
    s_Frame++;
    if (res == 0)
    {
        return TH06_EXITED;
    }
    if (res == -1)
    {
        return TH06_ERROR;
    }
    if (g_Supervisor.curState == SUPERVISOR_STATE_GAMEMANAGER ||
        g_Supervisor.curState == SUPERVISOR_STATE_GAMEMANAGER_REINIT)
    {
        if (g_ReplayManager != NULL)
        {
            s_LastReplayFrame = g_ReplayManager->frameId;
        }
        // A death is committed when the deathbomb window (respawnTimer) runs out while DEAD.
        bool pendingDeath = g_Player.playerState == PLAYER_STATE_DEAD && g_Player.respawnTimer != 0;
        if (s_WasPendingDeath && g_Player.playerState == PLAYER_STATE_DEAD && g_Player.respawnTimer == 0)
        {
            s_Misses++;
        }
        s_WasPendingDeath = pendingDeath;
        return TH06_IN_GAME;
    }
    // Left gameplay (game over, ending, results): the last stage has ended.
    th06_headless_stage_finished(g_ReplayManager != NULL ? g_ReplayManager->frameId : s_LastReplayFrame + 1);
    return TH06_OUT_OF_GAME;
}

extern "C" int th06_stage_end_info(int stage, th06_stage_end *out)
{
    if (stage < 1 || stage > TH06_MAX_STAGES)
    {
        return -1;
    }
    *out = s_StageEnds[stage];
    return out->valid ? 0 : 1;
}

extern "C" void th06_get_state(th06_state *out)
{
    std::memset(out, 0, sizeof(*out));
    out->supervisor_state = g_Supervisor.curState;
    out->stage = g_GameManager.currentStage;
    out->score = g_GameManager.score;
    out->lives = g_GameManager.livesRemaining;
    out->bombs = g_GameManager.bombsRemaining;
    out->power = g_GameManager.currentPower;
    out->rank = g_GameManager.rank;
    out->deaths = g_GameManager.deaths;
    out->bombs_used = g_GameManager.bombsUsed;
    out->player_x = g_Player.positionCenter.x;
    out->player_y = g_Player.positionCenter.y;
    out->player_state = g_Player.playerState;
    out->replay_frame = g_ReplayManager != NULL ? g_ReplayManager->frameId : -1;
    out->misses = s_Misses;
    out->respawn_timer = g_Player.respawnTimer;
    out->invulnerable_frames =
        g_Player.playerState == PLAYER_STATE_INVULNERABLE ? g_Player.invulnerabilityTimer.AsFrames() : 0;
    out->bomb_active = g_Player.bombInfo.isInUse ? 1 : 0;
    out->graze = g_GameManager.grazeInStage;
    out->items_collected = g_HeadlessItemsCollected;
    out->point_items = g_GameManager.pointItemsCollected;
    // The GUI's state is freed when gameplay ends (a second step after th06_step reported it).
    out->msg_active = g_Gui.impl != NULL && g_Gui.HasCurrentMsgIdx() ? 1 : 0;
    out->in_retry_menu = g_GameManager.isInRetryMenu ? 1 : 0;
    out->player_hitbox = g_Player.hitboxSize.x;
    out->frame = s_Frame;
    out->input = g_CurFrameInput;
    out->boss_time_left = -1;
    out->spellcard_active = g_EnemyManager.spellcardInfo.isActive ? 1 : 0;
    for (i32 i = 0; i < ARRAY_SIZE_SIGNED(g_EnemyManager.enemies); i++)
    {
        const Enemy *enemy = &g_EnemyManager.enemies[i];
        if (enemy->flags.active && enemy->flags.isBoss)
        {
            out->boss_present = 1;
            out->boss_x = enemy->position.x;
            out->boss_y = enemy->position.y;
            out->boss_life = enemy->maxLife > 0 ? ZUN_MAX(enemy->LifePercent(), 0.0f) : 0.0f;
            out->boss_time_left = enemy->timerCallbackThreshold >= 0
                                      ? ZUN_MAX(enemy->timerCallbackThreshold - enemy->bossTimer.AsFrames(), 0)
                                      : -1;
            break;
        }
    }
}

extern "C" void th06_set_lives(int lives)
{
    g_GameManager.livesRemaining = lives;
}

extern "C" void th06_set_bomb_refill(int on)
{
    g_HeadlessBombRefill = on != 0;
}

// What the bullet's script (BulletManager::OnUpdate, the exFlags branches) will do to its velocity.
// out: ax, ay, frames until the next scheduled direction change (-1 = none), vx and vy after it, bounces.
static void BulletMotion(const Bullet *bullet, float *out)
{
    // A bullet still in its spawn animation starts its script, with a fresh timer, once it is fired.
    const u16 flags = bullet->exFlags;
    const i32 t = bullet->state == 1 ? bullet->timer.current : 0;
    const float dirX = cosf(bullet->angle), dirY = sinf(bullet->angle);
    float ax = 0.0f, ay = 0.0f, changeFrames = -1.0f, nextVx = 0.0f, nextVy = 0.0f;

    if (flags & 1)
    {
        if (t <= 16) // launched 5 px/frame faster, easing off over 16 frames
        {
            ax = -5.0f / 16.0f * dirX;
            ay = -5.0f / 16.0f * dirY;
        }
    }
    else if (flags & 0x10)
    {
        if (t < bullet->ex5Int0)
        {
            ax = bullet->ex4Acceleration.x;
            ay = bullet->ex4Acceleration.y;
        }
    }
    else if (flags & 0x20)
    {
        if (t < bullet->ex5Int0) // turning and speeding up
        {
            const float angle = bullet->angle + bullet->ex5Float1, speed = bullet->speed + bullet->ex5Float0;
            ax = cosf(angle) * speed - bullet->velocity.x;
            ay = sinf(angle) * speed - bullet->velocity.y;
        }
    }
    if ((flags & (0x40 | 0x100 | 0x80)) && bullet->dirChangeInterval > 0)
    {
        // Slows to a stop over the interval, then leaves at dirChangeSpeed on a new heading.
        float angle;
        if (flags & 0x40)
        {
            angle = bullet->angle + bullet->dirChangeRotation;
        }
        else if (flags & 0x100)
        {
            angle = bullet->dirChangeRotation;
        }
        else
        {
            angle = g_Player.AngleToPlayer(&bullet->pos) + bullet->dirChangeRotation;
        }
        ax = -bullet->speed / bullet->dirChangeInterval * dirX;
        ay = -bullet->speed / bullet->dirChangeInterval * dirY;
        changeFrames = (float)ZUN_MAX(bullet->dirChangeInterval * (bullet->dirChangeNumTimes + 1) - t, 0);
        nextVx = cosf(angle) * bullet->dirChangeSpeed;
        nextVy = sinf(angle) * bullet->dirChangeSpeed;
    }
    out[0] = ax;
    out[1] = ay;
    out[2] = changeFrames;
    out[3] = nextVx;
    out[4] = nextVy;
    out[5] = (flags & (0x400 | 0x800)) ? 1.0f : 0.0f;
}

extern "C" int th06_get_bullets(float *out, int max_rows)
{
    int n = 0;
    for (i32 i = 0; i < ARRAY_SIZE_SIGNED(g_BulletManager.bullets) && n < max_rows; i++)
    {
        const Bullet *bullet = &g_BulletManager.bullets[i];
        // 0 = free slot, 1 = fired, 2-4 = spawn animation (not lethal yet), 5 = despawning
        if (bullet->state < 1 || bullet->state > 4)
        {
            continue;
        }
        float *row = out + n * TH06_BULLET_FIELDS;
        row[0] = bullet->pos.x;
        row[1] = bullet->pos.y;
        row[2] = bullet->velocity.x;
        row[3] = bullet->velocity.y;
        row[4] = bullet->sprites.grazeSize.x / 2.0f;
        row[5] = bullet->sprites.grazeSize.y / 2.0f;
        row[6] = bullet->state != 1 ? 1.0f : 0.0f;
        BulletMotion(bullet, row + 7);
        n++;
    }
    return n;
}

extern "C" int th06_get_lasers(float *out, int max_rows)
{
    int n = 0;
    for (i32 i = 0; i < ARRAY_SIZE_SIGNED(g_BulletManager.lasers) && n < max_rows; i++)
    {
        const Laser *laser = &g_BulletManager.lasers[i];
        if (!laser->inUse)
        {
            continue;
        }
        float *row = out + n * TH06_LASER_FIELDS;
        row[0] = laser->pos.x;
        row[1] = laser->pos.y;
        row[2] = laser->angle;
        row[3] = laser->startOffset;
        row[4] = laser->endOffset;
        row[5] = laser->width / 4.0f; // the kill box is half the drawn width
        row[6] = (float)laser->state; // 0 = warming up, 1 = active, 2 = fading
        row[7] = (laser->state == 0 && laser->startTime > 0)
                     ? ZUN_MIN(laser->timer.AsFramesFloat() / laser->startTime, 1.0f)
                     : 1.0f;
        n++;
    }
    return n;
}

extern "C" int th06_get_enemies(float *out, int max_rows)
{
    int n = 0;
    for (i32 i = 0; i < ARRAY_SIZE_SIGNED(g_EnemyManager.enemies) && n < max_rows; i++)
    {
        const Enemy *enemy = &g_EnemyManager.enemies[i];
        if (!enemy->flags.active)
        {
            continue;
        }
        float *row = out + n * TH06_ENEMY_FIELDS;
        row[0] = enemy->position.x;
        row[1] = enemy->position.y;
        row[2] = enemy->hitboxDimensions.x / 2.0f;
        row[3] = enemy->hitboxDimensions.y / 2.0f;
        row[4] = enemy->flags.isBoss ? 1.0f : 0.0f;
        row[5] = (float)enemy->life;
        n++;
    }
    return n;
}

extern "C" int th06_get_items(float *out, int max_rows)
{
    int n = 0;
    for (i32 i = 0; i < ARRAY_SIZE_SIGNED(g_ItemManager.items) && n < max_rows; i++)
    {
        const Item *item = &g_ItemManager.items[i];
        if (!item->isInUse)
        {
            continue;
        }
        float *row = out + n * TH06_ITEM_FIELDS;
        row[0] = item->currentPosition.x;
        row[1] = item->currentPosition.y;
        row[2] = (float)item->itemType;
        n++;
    }
    return n;
}

extern "C" int th06_read_input(void)
{
    int result = 0;
    SDL_Event event;
    while (SDL_PollEvent(&event))
    {
        if (event.type == SDL_QUIT)
        {
            result |= TH06_INPUT_QUIT;
        }
    }
    return result | HeadlessReadDevices();
}

extern "C" int th06_read_frame(unsigned char *out)
{
    if (!s_HaveFrame)
    {
        return 1;
    }
    std::memcpy(out, s_FramePixels, sizeof(s_FramePixels));
    return 0;
}

extern "C" void th06_set_sound(int on)
{
#ifdef __EMSCRIPTEN__
    if (on && !s_SoundInitialized && s_Render)
    {
        // The browser only lets audio start from a user gesture, which is when the page calls this.
        s_SoundInitialized = g_SoundPlayer.InitializeDSound() == ZUN_SUCCESS;
        if (s_SoundInitialized)
        {
            g_SoundPlayer.InitSoundBuffers();
        }
    }
    s_Sound = on != 0 && s_SoundInitialized;
#else
    (void)on;
#endif
}

extern "C" int th06_data_version(void)
{
    return g_HeadlessDataVersion;
}

// Game files replaced by the caller (th06_set_file_override), keyed by entry name ("ecldata1.ecl").
static std::map<std::string, std::vector<unsigned char>> s_FileOverrides;

// Called from FileSystem::OpenPath: a malloc'd copy of the replacement (the game frees what it loads).
unsigned char *HeadlessOverrideFile(const char *entryname, size_t *size)
{
    auto it = s_FileOverrides.find(entryname);
    if (it == s_FileOverrides.end())
    {
        return NULL;
    }
    unsigned char *data = (unsigned char *)std::malloc(it->second.size() ? it->second.size() : 1);
    std::memcpy(data, it->second.data(), it->second.size());
    *size = it->second.size();
    return data;
}

extern "C" void th06_set_file_override(const char *name, const unsigned char *data, int size)
{
    if (data == NULL || size < 0)
    {
        s_FileOverrides.erase(name);
        return;
    }
    s_FileOverrides[name].assign(data, data + size);
}

extern "C" void th06_clear_file_overrides(void)
{
    s_FileOverrides.clear();
}

extern "C" int th06_read_game_file(const char *name, unsigned char *out, int max_size)
{
    // Archive entries are looked up by their name; anything else is a path in the game directory. The
    // stage archives (ECL, MSG, stage ANMs) are opened as a game start would; LoadPbg3 keeps open ones.
    g_Supervisor.LoadPbg3(CM_PBG3_INDEX, TH_CM_DAT_FILE);
    g_Supervisor.LoadPbg3(ST_PBG3_INDEX, TH_ST_DAT_FILE);
    u8 *data = FileSystem::OpenPath(name, 0);
    if (data == NULL)
    {
        return -1;
    }
    i32 size = (i32)g_LastFileSize;
    if (out != NULL)
    {
        std::memcpy(out, data, ZUN_MIN(size, max_size));
    }
    std::free(data);
    return size;
}
