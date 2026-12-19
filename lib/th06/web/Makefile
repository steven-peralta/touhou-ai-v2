# WebAssembly build of the headless engine (libth06headless's API, drawn on a canvas with WebGL).
#   source <emsdk>/emsdk_env.sh && make -C lib/th06/web        -> ../../../web/engine/th06.{js,wasm}
# The same sources and float flags as the native library (premake5.lua): the game must play the same.
SRC := ../src
OUT ?= ../../../web/engine
OBJ := obj

SOURCES := AnmManager AsciiManager BombData BulletData BulletManager Chain Controller EclManager EffectManager \
  Ending EnemyEclInstr EnemyManager FileSystem GameErrorContext GameManager GameWindow Gui ItemManager MainMenu \
  MidiOutput MusicRoom Player ReplayManager ResultScreen Rng ScreenEffect SoundPlayer Stage Supervisor TextHelper \
  ZunMath utils ZunTimer graphics/GLFunc graphics/FixedFunctionGL graphics/WebGL graphics/Software \
  pbg3/FileAbstraction pbg3/IPbg3Parser pbg3/Pbg3Archive pbg3/Pbg3Parser thirdparty/sjis_converter \
  midi/MidiDefault headless/th06_headless headless/th06_obs

OBJECTS := $(addprefix $(OBJ)/,$(addsuffix .o,$(SOURCES)))

PORTS := -sUSE_SDL=2 -sUSE_SDL_IMAGE=2 -sUSE_SDL_TTF=2 -sSDL2_IMAGE_FORMATS=png,jpg
# -ffp-contract=off: no fused multiply-adds, the original rounds every float operation separately
CXXFLAGS := -std=c++20 -O2 -ffp-contract=off -DNDEBUG -DTH06_HEADLESS -DUSE_C23_EMBED -I$(SRC) $(PORTS) \
  -include cstdlib -Wno-c23-extensions -Wno-inconsistent-missing-override -Wno-gnu-anonymous-struct -Wno-nested-anon-types

EXPORTS := _malloc,_free,_th06_init,_th06_start_game,_th06_step,_th06_get_state,_th06_data_version,_th06_set_lives,_th06_set_bomb_refill,_th06_get_bullets,_th06_get_lasers,_th06_get_enemies,_th06_get_items,_th06_set_file_override,_th06_clear_file_overrides,_th06_read_game_file,_th06_obs,_th06_obs_layout,_th06_set_sound

LDFLAGS := $(PORTS) -O2 -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createTh06 -sENVIRONMENT=web,node \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=134217728 -sSTACK_SIZE=1048576 \
  -sFULL_ES2=1 -sGL_ENABLE_GET_PROC_ADDRESS=1 \
  -sEXPORTED_FUNCTIONS=$(EXPORTS) -sEXPORTED_RUNTIME_METHODS=FS,HEAPU8,HEAP32,HEAPF32,stringToNewUTF8

all: $(OUT)/th06.js

$(OUT)/th06.js: $(OBJECTS)
	@mkdir -p $(OUT)
	em++ $(OBJECTS) $(LDFLAGS) -o $@

$(OBJ)/%.o: $(SRC)/%.cpp
	@mkdir -p $(dir $@)
	em++ $(CXXFLAGS) -MMD -MP -c $< -o $@

clean:
	rm -rf $(OBJ) $(OUT)/th06.js $(OUT)/th06.wasm

-include $(OBJECTS:.o=.d)
.PHONY: all clean
