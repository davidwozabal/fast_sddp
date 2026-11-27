# CMake build of fast-sddp for macOS, Linux and Windows: the static core library, the C++ tests
# (ctest) and the Python extension module.
#
#   cmake -S . -B build-cmake                     (add -G Ninja or a generator of choice)
#   cmake --build build-cmake --config Release -j
#   ctest --test-dir build-cmake -C Release --output-on-failure
#
# Options and cache variables:
#   COIN_PREFIX            an existing prefix with static CoinUtils and Clp, used as it is
#                          (default: the environment variable COIN_PREFIX). Empty: the configure
#                          step builds the Coin-OR pinned in build/coin_versions.txt for this
#                          compiler and FSDDP_NATIVE setting with build/build_coin_unix.sh or
#                          build_coin_windows.ps1 into .coin/ in the source tree (once; later
#                          configure runs find it). The scripts' environment variables apply
#                          (COIN_VARIANT, COIN_SRC_DIR, COIN_OFFLINE, ...).
#   FSDDP_NATIVE           tune for the build machine, fast-sddp and the Coin-OR it builds
#                          (default OFF: portable code)
#   FSDDP_LTO              link-time optimization of the fast-sddp targets (default ON)
#   FSDDP_COIN_LTO         the Coin-OR built here as ThinLTO bitcode, so that the links optimize
#                          across Clp and fast-sddp (default ON with Clang on macOS and Linux, the
#                          fastest build; needs FSDDP_LTO); COIN_LTO and COIN_PGO of the
#                          environment are not passed to the build script
#   FSDDP_PGO_PROFILE      profile-guided optimization (Clang) of the fast-sddp targets and the
#                          Coin-OR built here with a profile of setup.py's profile-guided build
#                          (build/pgo/auto-<key>.profdata, the same compiler); default empty: none
#   FSDDP_BUILD_TESTS      C++ tests (default ON)
#   FSDDP_BUILD_PYTHON     Python extension fast_sddp._fast_sddp (default ON; needs pybind11 in the
#                          Python environment found by CMake, or pybind11_DIR)
#   FSDDP_PYTHON_INPLACE   put the extension into python/fast_sddp/ (default OFF: into the build tree)
#   FSDDP_MIMALLOC         mimalloc for the extension and the tests (default empty:
#                          system allocator): an object file or static library that defines
#                          operator new/delete itself (e.g. Homebrew's mimalloc.o; macOS and
#                          Linux only), or a prefix built by build/build_mimalloc_unix.sh /
#                          build_mimalloc_windows.ps1, as setup.py accepts it. On macOS the object
#                          replaces the malloc zone of the whole Python process: an opt-in for
#                          experiments only (docs/dev/BUILDING.md, section 5). On Windows only a
#                          prefix built without malloc override (its stamp file says so) is taken.
#
# Release flags: GCC and Clang use CMake's -O3; with MSVC and clang-cl the fast-sddp targets add
# /Ob3 /Oi /Ot /Oy /GS- after CMake's /O2 (the last flag wins). Python modules on Linux export only
# PyInit__fast_sddp (version script, archives' symbols hidden).
#
# The Makefile (C++ developer build) and setup.py (Python packaging) build the same sources.

cmake_minimum_required(VERSION 3.18)

# The version is defined once, in python/fast_sddp/__init__.py.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/python/fast_sddp/__init__.py" _fsddp_version_line
     REGEX "^__version__ *= *\"[^\"]+\"")
string(REGEX REPLACE "^__version__ *= *\"([^\"]+)\".*" "\\1" FSDDP_VERSION "${_fsddp_version_line}")

project(fast_sddp VERSION ${FSDDP_VERSION} LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(COIN_PREFIX "$ENV{COIN_PREFIX}" CACHE PATH
    "Existing prefix of static CoinUtils and Clp (empty: build the pinned version into .coin/)")
option(FSDDP_NATIVE "Tune for the build machine" OFF)
option(FSDDP_LTO "Link-time optimization of the fast-sddp targets" ON)
if(NOT WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(_fsddp_coin_lto_default ON)
else()
    set(_fsddp_coin_lto_default OFF)
endif()
option(FSDDP_COIN_LTO "Coin-OR as ThinLTO bitcode, optimized with fast-sddp at link time (Clang)"
       ${_fsddp_coin_lto_default})
set(FSDDP_PGO_PROFILE "" CACHE FILEPATH "Clang profile (.profdata) for profile-guided optimization (optional)")
if(FSDDP_COIN_LTO AND (WIN32 OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR NOT FSDDP_LTO))
    message(FATAL_ERROR "FSDDP_COIN_LTO needs Clang on macOS or Linux and FSDDP_LTO=ON")
endif()
if(FSDDP_PGO_PROFILE AND (WIN32 OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR NOT EXISTS "${FSDDP_PGO_PROFILE}"))
    message(FATAL_ERROR "FSDDP_PGO_PROFILE needs Clang on macOS or Linux and an existing profile")
endif()
option(FSDDP_BUILD_TESTS "Build the C++ tests" ON)
option(FSDDP_BUILD_PYTHON "Build the Python extension" ON)
option(FSDDP_PYTHON_INPLACE "Write the extension into python/fast_sddp/" OFF)
set(FSDDP_MIMALLOC "" CACHE PATH "mimalloc object file, static library or prefix (optional)")

# ------------------------------------------------------------------------------------------------
# Coin-OR (CoinUtils, Clp): imported static libraries from COIN_PREFIX or the pinned build
# ------------------------------------------------------------------------------------------------
# A changed pin re-runs the configure step, which then builds (or finds) the new version.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${CMAKE_CURRENT_SOURCE_DIR}/build/coin_versions.txt")

# Builds the Coin-OR of build/coin_versions.txt for this compiler and tuning into its prefix
# under .coin/ (a no-op when the prefix holds it) and stores the prefix in out_var.
function(fsddp_build_pinned_coin out_var)
    if(WIN32)
        find_program(_fsddp_ps NAMES pwsh powershell REQUIRED)
        set(_cmd "${_fsddp_ps}" -NoProfile -ExecutionPolicy Bypass
                 -File "${CMAKE_CURRENT_SOURCE_DIR}/build/build_coin_windows.ps1")
        if(FSDDP_NATIVE)
            list(APPEND _cmd -Native)
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            list(APPEND _cmd -Toolset MSVC)
        endif()
        # Coin-OR from the Visual Studio installation of this build: the instance of a Visual
        # Studio generator, else that of the developer prompt (Ninja, NMake); without either the
        # script takes the newest installation with the C++ tools.
        set(_vs_instance "")
        if(CMAKE_GENERATOR_INSTANCE)
            string(REGEX REPLACE ",.*" "" _vs_instance "${CMAKE_GENERATOR_INSTANCE}")
        elseif(DEFINED ENV{VSINSTALLDIR})
            set(_vs_instance "$ENV{VSINSTALLDIR}")
        endif()
        if(_vs_instance)
            string(REGEX REPLACE "[/\\\\]+$" "" _vs_instance "${_vs_instance}")
            file(TO_NATIVE_PATH "${_vs_instance}" _vs_instance)
            list(APPEND _cmd -VsInstance "${_vs_instance}")
        endif()
        set(_print -PrintPrefix)
        set(_to -Prefix)
    else()
        if(FSDDP_NATIVE)
            set(_native 1)
        else()
            set(_native 0)
        endif()
        # ThinLTO bitcode (FSDDP_COIN_LTO) and the profile (FSDDP_PGO_PROFILE) of this build.
        set(_lto 0)
        if(FSDDP_COIN_LTO)
            set(_lto 1)
        endif()
        set(_pgo "")
        if(FSDDP_PGO_PROFILE)
            get_filename_component(_pgo_abs "${FSDDP_PGO_PROFILE}" ABSOLUTE)
            set(_pgo "use:${_pgo_abs}")
        endif()
        set(_cmd "${CMAKE_COMMAND}" -E env --unset=COIN_PREFIX --unset=CLP_PREFIX "COIN_LTO=${_lto}"
                 "COIN_PGO=${_pgo}" "CC=${CMAKE_C_COMPILER}" "CXX=${CMAKE_CXX_COMPILER}" "NATIVE=${_native}"
                 bash "${CMAKE_CURRENT_SOURCE_DIR}/build/build_coin_unix.sh")
        set(_print --print-prefix)
        set(_to "")
    endif()
    execute_process(COMMAND ${_cmd} ${_print} OUTPUT_VARIABLE _prefix
                    OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0 OR NOT _prefix)
        message(FATAL_ERROR "The Coin-OR build script failed; set COIN_PREFIX to an existing "
                            "Coin-OR prefix or see docs/dev/BUILDING.md, section 1.")
    endif()
    string(REGEX REPLACE ".*[\r\n]" "" _prefix "${_prefix}")
    message(STATUS "Coin-OR: pinned build in ${_prefix} (built now unless present)")
    execute_process(COMMAND ${_cmd} ${_to} "${_prefix}" RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "Building Coin-OR into ${_prefix} failed (see the output above).")
    endif()
    set(${out_var} "${_prefix}" PARENT_SCOPE)
endfunction()

if(COIN_PREFIX)
    set(_coin_prefix "${COIN_PREFIX}")
else()
    fsddp_build_pinned_coin(_coin_prefix)
endif()

# The paths are looked up directly (not through cached find_* results), so that a new prefix after
# a changed pin is always taken.
set(COIN_INCLUDE_DIR "")
foreach(_d "include/coin-or" "include/coin" "include")
    if(NOT COIN_INCLUDE_DIR AND EXISTS "${_coin_prefix}/${_d}/ClpSimplex.hpp")
        set(COIN_INCLUDE_DIR "${_coin_prefix}/${_d}")
    endif()
endforeach()
foreach(_lib Clp CoinUtils)
    string(TOUPPER "${_lib}" _LIB)
    set(COIN_${_LIB}_LIBRARY "")
    foreach(_name "lib${_lib}.a" "${_lib}.lib" "lib${_lib}.lib" "lib${_lib}.so" "lib${_lib}.dylib")
        if(NOT COIN_${_LIB}_LIBRARY AND EXISTS "${_coin_prefix}/lib/${_name}")
            set(COIN_${_LIB}_LIBRARY "${_coin_prefix}/lib/${_name}")
        endif()
    endforeach()
endforeach()
if(NOT COIN_INCLUDE_DIR OR NOT COIN_CLP_LIBRARY OR NOT COIN_COINUTILS_LIBRARY)
    message(FATAL_ERROR "CoinUtils/Clp not found under ${_coin_prefix}. Leave COIN_PREFIX empty to "
                        "build the pinned version (docs/dev/BUILDING.md, section 1).")
endif()
if(EXISTS "${_coin_prefix}/share/fsddp-coin-stamp")
    file(STRINGS "${_coin_prefix}/share/fsddp-coin-stamp" _coin_versions REGEX "^(CoinUtils|Clp)=")
    message(STATUS "Coin-OR versions: ${_coin_versions}")
else()
    message(STATUS "Coin-OR in ${_coin_prefix} was not built by build/build_coin_*: versions unknown")
endif()

# System libraries Coin-OR was configured with, from the Libs lines of its pkg-config files
# (zlib, bzlib, LAPACK/BLAS or Accelerate). readline and ncurses serve only the clp executable.
set(COIN_SYSTEM_LIBS "")
foreach(_pc coinutils.pc clp.pc)
    set(_pcfile "${_coin_prefix}/lib/pkgconfig/${_pc}")
    if(EXISTS "${_pcfile}")
        file(STRINGS "${_pcfile}" _libs REGEX "^Libs:")
        foreach(_lib z bz2 lapack blas m)
            if(_libs MATCHES "(^|[ \t])-l${_lib}([ \t]|$)")
                list(APPEND COIN_SYSTEM_LIBS ${_lib})
            endif()
        endforeach()
        if(APPLE AND _libs MATCHES "Accelerate")
            list(APPEND COIN_SYSTEM_LIBS "-framework Accelerate")
        endif()
    endif()
endforeach()
list(REMOVE_DUPLICATES COIN_SYSTEM_LIBS)

add_library(coin INTERFACE)
target_include_directories(coin SYSTEM INTERFACE "${COIN_INCLUDE_DIR}")
target_link_libraries(coin INTERFACE "${COIN_CLP_LIBRARY}" "${COIN_COINUTILS_LIBRARY}" ${COIN_SYSTEM_LIBS})
message(STATUS "Coin-OR: ${COIN_INCLUDE_DIR}; ${COIN_CLP_LIBRARY}; ${COIN_COINUTILS_LIBRARY}; system: ${COIN_SYSTEM_LIBS}")

find_package(Threads REQUIRED)

# ------------------------------------------------------------------------------------------------
# Common compile settings of the fast-sddp targets. Release builds use the CMake defaults
# (-O3 -DNDEBUG for GCC and Clang, /O2 /Ob2 /DNDEBUG for MSVC). Link-time optimization applies to
# the targets of this project and, with FSDDP_COIN_LTO, to the Coin-OR bitcode they link.
# ------------------------------------------------------------------------------------------------
set(_ipo OFF)
if(FSDDP_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _ipo OUTPUT _ipo_msg LANGUAGES C CXX)
    if(NOT _ipo)
        message(STATUS "Link-time optimization not available: ${_ipo_msg}")
        if(FSDDP_COIN_LTO)
            message(FATAL_ERROR "FSDDP_COIN_LTO: Coin-OR is ThinLTO bitcode, but link-time optimization "
                                "is not available; configure with -DFSDDP_COIN_LTO=OFF")
        endif()
    endif()
endif()
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ${_ipo})

add_library(fsddp_options INTERFACE)
target_compile_features(fsddp_options INTERFACE cxx_std_17)
if(MSVC)
    target_compile_options(fsddp_options INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:/EHsc;/Zc:__cplusplus>"
                           "$<$<CONFIG:Release>:/Ob3;/Oi;/Ot;/Oy;/GS->")
    target_compile_definitions(fsddp_options INTERFACE _CRT_SECURE_NO_WARNINGS)
    if(FSDDP_NATIVE)
        target_compile_options(fsddp_options INTERFACE /arch:AVX2)
    endif()
else()
    target_compile_options(fsddp_options INTERFACE
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-unused-parameter;-Wno-deprecated-declarations>")
    if(FSDDP_NATIVE)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
            target_compile_options(fsddp_options INTERFACE -mcpu=native)
        else()
            target_compile_options(fsddp_options INTERFACE -march=native)
        endif()
    endif()
    if(FSDDP_PGO_PROFILE)
        get_filename_component(_pgo_abs "${FSDDP_PGO_PROFILE}" ABSOLUTE)
        target_compile_options(fsddp_options INTERFACE "-fprofile-instr-use=${_pgo_abs}")
    endif()
endif()

# The optional allocator (FSDDP_MIMALLOC). A prefix of build/build_mimalloc_* holds lib/mimalloc.o
# on macOS (with its own operator new/delete, used like any such object) and a static library
# without overrides elsewhere; src/mimalloc_override.cpp then supplies operator new/delete.
set(_mi_override_lib "")
if(FSDDP_MIMALLOC AND WIN32)
    # Windows: mimalloc stays module-local (operator new/delete of src/mimalloc_override.cpp bind
    # inside the DLL). A library with its own malloc override would patch the C runtime of the
    # whole process, so only the MI_OVERRIDE=OFF build of build_mimalloc_windows.ps1 is accepted.
    set(_mi_stamp "${FSDDP_MIMALLOC}/share/fsddp-mimalloc-stamp")
    if(NOT IS_DIRECTORY "${FSDDP_MIMALLOC}" OR NOT EXISTS "${_mi_stamp}")
        message(FATAL_ERROR "FSDDP_MIMALLOC=${FSDDP_MIMALLOC}: on Windows a prefix built by build/build_mimalloc_windows.ps1 is required")
    endif()
    file(READ "${_mi_stamp}" _mi_stamp_text)
    if(NOT _mi_stamp_text MATCHES "kind=static-no-override")
        message(FATAL_ERROR "FSDDP_MIMALLOC=${FSDDP_MIMALLOC}: ${_mi_stamp} does not mark a build without malloc override")
    endif()
endif()
if(FSDDP_MIMALLOC AND IS_DIRECTORY "${FSDDP_MIMALLOC}")
    if(APPLE)
        set(_mi_obj "${FSDDP_MIMALLOC}/lib/mimalloc.o")
        if(NOT EXISTS "${_mi_obj}")
            message(FATAL_ERROR "FSDDP_MIMALLOC=${FSDDP_MIMALLOC} has no lib/mimalloc.o")
        endif()
        set(FSDDP_MIMALLOC "${_mi_obj}")
    else()
        find_library(_mi_override_lib NAMES libmimalloc.a mimalloc.lib mimalloc-static.lib
                     PATHS "${FSDDP_MIMALLOC}/lib" NO_DEFAULT_PATH)
        if(NOT _mi_override_lib OR NOT EXISTS "${FSDDP_MIMALLOC}/include/mimalloc-new-delete.h")
            message(FATAL_ERROR "FSDDP_MIMALLOC=${FSDDP_MIMALLOC} is not a build of build/build_mimalloc_*")
        endif()
        add_library(fsddp_mimalloc OBJECT "${CMAKE_CURRENT_SOURCE_DIR}/src/mimalloc_override.cpp")
        target_include_directories(fsddp_mimalloc PRIVATE "${FSDDP_MIMALLOC}/include")
        target_compile_definitions(fsddp_mimalloc PRIVATE FSDDP_MIMALLOC_OVERRIDE)
        target_link_libraries(fsddp_mimalloc PUBLIC "${_mi_override_lib}" fsddp_options)
        if(WIN32)
            target_link_libraries(fsddp_mimalloc PUBLIC psapi shell32 user32 advapi32 bcrypt)
        endif()
        set_target_properties(fsddp_mimalloc PROPERTIES POSITION_INDEPENDENT_CODE ON)
        set(FSDDP_MIMALLOC "")
    endif()
endif()

# Links the optional allocator into an executable or module. An archive with its own overrides is
# linked whole: its operator new/delete are not referenced and would otherwise be dropped. The
# override source is an object library, whose object is always linked.
function(fsddp_link_allocator tgt)
    if(TARGET fsddp_mimalloc)
        target_link_libraries(${tgt} PRIVATE fsddp_mimalloc)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # The C++ runtime must be inside the module, see src/mimalloc_override.cpp.
            target_link_options(${tgt} PRIVATE -static-libstdc++)
        endif()
    elseif(FSDDP_MIMALLOC)
        if(FSDDP_MIMALLOC MATCHES "\\.(o|obj)$" OR WIN32)
            target_link_libraries(${tgt} PRIVATE "${FSDDP_MIMALLOC}")
        elseif(APPLE)
            target_link_options(${tgt} PRIVATE "LINKER:-force_load,${FSDDP_MIMALLOC}")
        else()
            target_link_libraries(${tgt} PRIVATE -Wl,--whole-archive "${FSDDP_MIMALLOC}" -Wl,--no-whole-archive)
        endif()
    endif()
endfunction()

# ------------------------------------------------------------------------------------------------
# Core library: src/<module>/*.cpp and the LAPACK stubs src/*.c
# ------------------------------------------------------------------------------------------------
file(GLOB FSDDP_CXX_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*/*.cpp")
file(GLOB FSDDP_C_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c")

add_library(fsddp_core STATIC ${FSDDP_CXX_SOURCES} ${FSDDP_C_SOURCES})
target_include_directories(fsddp_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(fsddp_core PUBLIC coin Threads::Threads fsddp_options)
set_target_properties(fsddp_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ------------------------------------------------------------------------------------------------
# C++ tests: one executable per tests/cpp/test_*.cpp. They run in <build>/testrun, which has the
# build/ subdirectory some tests write scratch files to (by relative path, as from the repository
# root with the Makefile).
# ------------------------------------------------------------------------------------------------
if(FSDDP_BUILD_TESTS)
    enable_testing()
    set(_testrun "${CMAKE_CURRENT_BINARY_DIR}/testrun")
    file(MAKE_DIRECTORY "${_testrun}/build")
    file(GLOB FSDDP_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_*.cpp")
    foreach(_src ${FSDDP_TEST_SOURCES})
        get_filename_component(_name "${_src}" NAME_WE)
        add_executable(${_name} "${_src}")
        target_include_directories(${_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp")
        target_link_libraries(${_name} PRIVATE fsddp_core)
        fsddp_link_allocator(${_name})
        add_test(NAME ${_name} COMMAND ${_name} WORKING_DIRECTORY "${_testrun}")
    endforeach()
endif()

# ------------------------------------------------------------------------------------------------
# Python extension fast_sddp._fast_sddp
# ------------------------------------------------------------------------------------------------
if(FSDDP_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    if(NOT pybind11_DIR)
        execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                        OUTPUT_VARIABLE _pybind11_dir OUTPUT_STRIP_TRAILING_WHITESPACE
                        RESULT_VARIABLE _pybind11_rc)
        if(_pybind11_rc EQUAL 0)
            set(pybind11_DIR "${_pybind11_dir}" CACHE PATH "pybind11 CMake directory")
        endif()
    endif()
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_fast_sddp MODULE "${CMAKE_CURRENT_SOURCE_DIR}/python/src/_fast_sddp.cpp")
    target_link_libraries(_fast_sddp PRIVATE fsddp_core)
    fsddp_link_allocator(_fast_sddp)
    # A pybind11 registry of this module's own on every platform and with every allocator (see
    # python/src/_fast_sddp.cpp and setup.py).
    target_compile_definitions(_fast_sddp PRIVATE "PYBIND11_BUILD_ABI=\"_fast_sddp\"")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # Export only the init function; the archives' symbols stay inside the module.
        set(_map "${CMAKE_CURRENT_BINARY_DIR}/fast_sddp.map")
        file(WRITE "${_map}" "{ global: PyInit__fast_sddp; local: *; };\n")
        target_link_options(_fast_sddp PRIVATE "LINKER:--version-script=${_map}" "LINKER:--exclude-libs,ALL")
    endif()
    if(FSDDP_PYTHON_INPLACE)
        set(_pydir "${CMAKE_CURRENT_SOURCE_DIR}/python/fast_sddp")
    else()
        set(_pydir "${CMAKE_CURRENT_BINARY_DIR}/python/fast_sddp")
    endif()
    # The same directory for every configuration (multi-config generators append none).
    set_target_properties(_fast_sddp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${_pydir}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${_pydir}"
        LIBRARY_OUTPUT_DIRECTORY_DEBUG "${_pydir}"
        LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_pydir}")
    install(TARGETS _fast_sddp LIBRARY DESTINATION fast_sddp)
endif()
