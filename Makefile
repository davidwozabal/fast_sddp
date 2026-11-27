# Developer build (macOS and Linux): the C++ core as a static library and every tests/cpp/test_*.cpp
# as a test binary in tests/cpp/bin/.
#   make            -> Coin-OR (first time only), library + all test binaries
#   make test       -> build and run all tests
#   make coin       -> build the pinned Coin-OR of the current settings (no-op if present)
#   make coin-info  -> print the Coin-OR prefix and what it holds
#   make clean      -> remove fast-sddp's objects and binaries (Coin-OR stays)
#   make coin-clean -> remove the repository-local Coin-OR builds (the downloaded sources and
#                      $(COIN_ROOT)/mimalloc stay)
# Header changes trigger rebuilds through the dependency files written by -MMD; a change of the
# compiler, the flags or the Coin-OR prefix rebuilds everything (build/obj/config.txt).
#
# Variables:
#   COIN_PREFIX=<dir>       an existing Coin-OR prefix with static CoinUtils and Clp, used as it is
#                           (headers in include/coin-or or include/coin are both recognised).
#                           Default: the Coin-OR pinned in build/coin_versions.txt, built for this
#                           compiler and NATIVE setting by build/build_coin_unix.sh into
#                           $(COIN_ROOT)/<variant>-<tuning>-<key> on first use (about one minute
#                           on 8 cores; docs/dev/BUILDING.md, section 1). The script's variables
#                           apply: COIN_VARIANT=master, COIN_SRC_DIR=<local sources>,
#                           COIN_OFFLINE=1, JOBS, ...
#   COIN_LTO=1              Coin-OR as ThinLTO bitcode, linked with LTO across Clp and fast-sddp
#                           (default with clang: the fastest build; COIN_LTO=0 for ordinary
#                           archives; GCC builds ordinary archives)
#   PGO=<file.profdata>     profile-guided optimization of fast-sddp and the Coin-OR it builds with a
#                           profile of setup.py's profile-guided build (build/pgo/auto-<key>.profdata,
#                           the same clang); default none: the profile comes from the Python workload
#   COIN_ROOT=.coin         directory of the repository-local Coin-OR builds (relative to this
#                           directory; make cannot handle paths with spaces)
#   NATIVE=1                tune for this machine (-mcpu=native / -march=native), fast-sddp and the
#                           Coin-OR it builds; NATIVE=0 builds portable binaries
#   MIMALLOC=<file|dir>     mimalloc in place of the allocator. A file: an object file that defines
#                           operator new/delete itself (Homebrew's mimalloc.o). A directory: a prefix
#                           of build/build_mimalloc_unix.sh (lib/mimalloc.o on macOS; on Linux
#                           lib/libmimalloc.a plus src/mimalloc_override.cpp, whose operator
#                           new/delete in an executable replace those of the whole process).
#                           Default: the default prefix of build/build_mimalloc_unix.sh if it
#                           holds such a build ($(MIMALLOC_PREFIX), else $(COIN_PREFIX)/mimalloc
#                           for a given COIN_PREFIX, else $(COIN_ROOT)/mimalloc), else on macOS
#                           the Homebrew object (/opt/homebrew/lib/mimalloc.o or the one under
#                           `brew --prefix mimalloc`). MIMALLOC=0 links none. This concerns
#                           the C++ test executables only; the Python extension (setup.py) uses
#                           the system allocator on macOS and Linux by default
#                           (docs/dev/BUILDING.md, section 5).
#                           Clp allocates and frees work arrays in every solve; on macOS mimalloc
#                           makes training about 1 % faster now (25 % before the per-thread
#                           factorization).
#   LTO=1                   link-time optimization of fast-sddp's sources (default 1 with COIN_LTO=1,
#                           so that the links optimize across Clp and fast-sddp; else 0: no
#                           measurable gain on its own)
# The Python extension is built by setup.py (or CMakeLists.txt), not by this file.

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CXX      ?= clang++
CC       ?= clang
NATIVE   ?= 1
IS_CLANG := $(findstring clang,$(shell $(CXX) --version 2>/dev/null))
ifeq ($(strip $(COIN_LTO)),)
  COIN_LTO := $(if $(IS_CLANG),1,0)
endif
PGO_FILE := $(if $(strip $(PGO)),$(abspath $(PGO)),)

# ------------------------------------------------------------------------------------------------
# Coin-OR
# ------------------------------------------------------------------------------------------------
ifeq ($(strip $(COIN_ROOT)),)
  COIN_ROOT := .coin
endif
# Everything that selects the Coin-OR build is passed explicitly: $(shell) does not see variables
# given on make's command line.
COIN_SCRIPT = CC="$(CC)" CXX="$(CXX)" NATIVE="$(NATIVE)" COIN_ROOT="$(COIN_ROOT)" \
              COIN_VARIANT="$(COIN_VARIANT)" COINUTILS_REF="$(COINUTILS_REF)" CLP_REF="$(CLP_REF)" \
              COIN_LTO="$(COIN_LTO)" COIN_PGO="$(if $(PGO_FILE),use:$(PGO_FILE),)" EXTRA_FLAGS="$(EXTRA_FLAGS)" \
              bash build/build_coin_unix.sh
ifeq ($(strip $(COIN_PREFIX)),)
  COIN_NAME := $(shell $(COIN_SCRIPT) --print-name)
  ifeq ($(COIN_NAME),)
    $(error build/build_coin_unix.sh --print-name failed (see the message above))
  endif
  COIN_PREFIX := $(COIN_ROOT)/$(COIN_NAME)
  COIN_AUTO := 1
endif
COIN_STAMP := $(COIN_PREFIX)/share/fsddp-coin-stamp
COIN_ARCHIVES := $(COIN_PREFIX)/lib/libClp.a $(COIN_PREFIX)/lib/libCoinUtils.a

# The repository-local prefix is built (or checked, a no-op when it is complete) before anything
# is compiled; test binaries are relinked when it changes. A given prefix must exist.
ifeq ($(COIN_AUTO),1)
  COIN_DEP := $(COIN_STAMP)
else
  COIN_DEP := $(COIN_ARCHIVES)
endif

# Coin-OR header directory: include/coin-or (current Coin-OR layout) or include/coin (2.x releases);
# both while the repository-local prefix does not exist yet.
COIN_INC := $(firstword $(wildcard $(COIN_PREFIX)/include/coin-or/ClpSimplex.hpp \
                                   $(COIN_PREFIX)/include/coin/ClpSimplex.hpp))
COIN_INCFLAGS := $(if $(COIN_INC),-I$(dir $(COIN_INC)),-I$(COIN_PREFIX)/include/coin-or -I$(COIN_PREFIX)/include/coin)

# System libraries Coin-OR was configured with, read from its pkg-config files (zlib, bzlib,
# LAPACK/BLAS or the Accelerate framework); readline and ncurses serve only the clp executable.
# The builds of build/build_coin_unix.sh need none beyond libm.
COIN_PC_LIBS := $(shell cat $(wildcard $(COIN_PREFIX)/lib/pkgconfig/coinutils.pc \
                                       $(COIN_PREFIX)/lib/pkgconfig/clp.pc) /dev/null | sed -n 's/^Libs://p')
COIN_SYS_LIBS := $(filter -lz -lbz2 -llapack -lblas -lm,$(COIN_PC_LIBS))
ifneq ($(findstring Accelerate,$(COIN_PC_LIBS)),)
  COIN_SYS_LIBS += -framework Accelerate
endif
COIN_LIBS := $(COIN_ARCHIVES) $(COIN_SYS_LIBS)

# ------------------------------------------------------------------------------------------------
# Flags
# ------------------------------------------------------------------------------------------------
CXXFLAGS := -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations
DEPFLAGS := -MMD -MP
CFLAGS   := -O2
INCFLAGS := -Iinclude $(COIN_INCFLAGS)

ifeq ($(NATIVE),1)
  ifneq ($(filter arm64 aarch64,$(UNAME_M)),)
    CXXFLAGS += -mcpu=native
  else
    CXXFLAGS += -march=native
  endif
endif

ifeq ($(filter-out 0,$(COIN_LTO)),)
  LTO ?= 0
else
  LTO ?= 1
endif
ifeq ($(LTO),1)
  # Archives of LTO objects need the compiler's archiver (gcc-ar loads the LTO plugin).
  ifneq ($(IS_CLANG),)
    LTOFLAGS := -flto=thin
    # ld64 caches the ThinLTO modules it optimizes, so the many test binaries share the work.
    ifeq ($(UNAME_S),Darwin)
      LTOFLAGS_LINK := -Wl,-cache_path_lto,build/lto-cache
    endif
  else
    LTOFLAGS := -flto=auto
    AR := gcc-ar
  endif
  CXXFLAGS += $(LTOFLAGS)
endif

ifneq ($(PGO_FILE),)
  ifeq ($(IS_CLANG),)
    $(error PGO needs clang (clang's instrumentation profiles))
  endif
  CXXFLAGS += -fprofile-instr-use=$(PGO_FILE)
endif

# mimalloc: the default prefix of build/build_mimalloc_unix.sh first (outside the hash-named
# Coin-OR prefixes, so that it survives a new Coin-OR build), then (macOS) Homebrew's object.
ifneq ($(strip $(MIMALLOC_PREFIX)),)
  MI_PREFIX := $(MIMALLOC_PREFIX)
else ifeq ($(COIN_AUTO),1)
  MI_PREFIX := $(COIN_ROOT)/mimalloc
else
  MI_PREFIX := $(COIN_PREFIX)/mimalloc
endif
ifeq ($(UNAME_S),Darwin)
  MIMALLOC ?= $(firstword $(wildcard $(MI_PREFIX)/lib/mimalloc.o) $(wildcard /opt/homebrew/lib/mimalloc.o) \
                          $(wildcard $(shell brew --prefix mimalloc 2>/dev/null)/lib/mimalloc.o))
else
  MIMALLOC ?= $(if $(wildcard $(MI_PREFIX)/lib/libmimalloc.a),$(MI_PREFIX),)
  CXXFLAGS += -pthread
  COIN_LIBS += -pthread
endif
MI_OVERRIDE_OBJ :=
ifneq ($(filter-out 0,$(MIMALLOC)),)
  ifneq ($(wildcard $(MIMALLOC)/lib/.),)
    ifeq ($(UNAME_S),Darwin)
      COIN_LIBS += $(MIMALLOC)/lib/mimalloc.o
    else
      MI_OVERRIDE_OBJ := build/obj/mimalloc_override.o
      COIN_LIBS += $(MI_OVERRIDE_OBJ) $(MIMALLOC)/lib/libmimalloc.a
    endif
  else
    COIN_LIBS += $(MIMALLOC)
  endif
endif

# The build configuration; objects and binaries depend on this file, which is rewritten only
# when its text changes.
BUILD_CONFIG := build/obj/config.txt
BUILD_CONFIG_TEXT := $(CXX) | $(CXXFLAGS) | $(CC) $(CFLAGS) | $(COIN_PREFIX) | $(MIMALLOC) $(LTOFLAGS_LINK)
$(shell mkdir -p build/obj && { printf '%s\n' '$(BUILD_CONFIG_TEXT)' | cmp -s - $(BUILD_CONFIG) \
          || printf '%s\n' '$(BUILD_CONFIG_TEXT)' > $(BUILD_CONFIG); })

SRCS   := $(wildcard src/*/*.cpp)
CSRCS  := $(wildcard src/*.c)
OBJS   := $(patsubst src/%.cpp,build/obj/%.o,$(SRCS)) $(patsubst src/%.c,build/obj/%.o,$(CSRCS))
LIB    := build/libfsddp.a

TEST_SRCS := $(wildcard tests/cpp/test_*.cpp)
TEST_BINS := $(patsubst tests/cpp/%.cpp,tests/cpp/bin/%,$(TEST_SRCS))

all: $(LIB) $(TEST_BINS)

ifeq ($(COIN_AUTO),1)
# Runs on every make: the script returns at once when the prefix holds the pinned build, so the
# stamp (and with it the test binaries) changes only when Coin-OR is (re)built.
$(COIN_STAMP): FORCE
	@$(COIN_SCRIPT) "$(COIN_PREFIX)"
endif

build/obj/%.o: src/%.cpp $(BUILD_CONFIG) | $(COIN_DEP)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) $(INCFLAGS) -c $< -o $@

build/obj/%.o: src/%.c $(BUILD_CONFIG)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

build/obj/mimalloc_override.o: src/mimalloc_override.cpp $(BUILD_CONFIG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -DFSDDP_MIMALLOC_OVERRIDE -I$(MIMALLOC)/include -c $< -o $@

$(LIB): $(OBJS)
	@mkdir -p build
	rm -f $@
	$(AR) rcs $@ $^

tests/cpp/bin/%: tests/cpp/%.cpp $(LIB) $(MI_OVERRIDE_OBJ) $(BUILD_CONFIG) $(COIN_DEP)
	@mkdir -p tests/cpp/bin build/dep
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF build/dep/$*.d $(INCFLAGS) -Itests/cpp $< $(LIB) $(COIN_LIBS) $(LTOFLAGS_LINK) -o $@

# Header dependencies generated by -MMD (objects and test binaries).
-include $(OBJS:.o=.d) $(wildcard build/dep/*.d)

test: $(TEST_BINS)
	@set -e; for t in $(TEST_BINS); do echo "== $$t"; ./$$t; done

coin:
	$(COIN_SCRIPT) "$(COIN_PREFIX)"

coin-info:
	@echo "Coin-OR prefix: $(COIN_PREFIX)$(if $(COIN_AUTO), (repository-local, built from build/coin_versions.txt))"
	@if [ -f "$(COIN_STAMP)" ]; then cat "$(COIN_STAMP)"; \
	 elif [ -f "$(COIN_PREFIX)/lib/libClp.a" ]; then echo "(not built by build/build_coin_unix.sh: versions and flags unknown)"; \
	 else echo "(not built yet: make coin)"; fi

coin-clean:
	@if [ -d "$(COIN_ROOT)" ]; then find "$(COIN_ROOT)" -mindepth 1 -maxdepth 1 ! -name src ! -name mimalloc -exec rm -rf {} +; fi

clean:
	rm -rf build/obj build/dep build/libfsddp.a build/lto-cache tests/cpp/bin

FORCE:

.PHONY: all test clean coin coin-info coin-clean FORCE
