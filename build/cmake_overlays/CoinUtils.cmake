# CMake build of the CoinUtils library for Windows (MSVC or clang-cl), for the release tags (2.11)
# and the master branch. build/build_coin_windows.ps1 copies this file as CMakeLists.txt into the
# root of the CoinUtils source tree and passes COIN_SOURCE_DIR, the package directory with src/
# (<root>/CoinUtils for a release, <root> itself for master).
#
# Configuration: without HAVE_CONFIG_H the headers take their settings from
# config_coinutils_default.h and configall_system_msc.h, the configuration CoinUtils ships for
# Visual Studio builds (no zlib, no bzlib, no LAPACK/BLAS). The library consists of every
# src/*.cpp, which is what the autotools build compiles into libCoinUtils with that configuration
# in both versions. COINUTILS_BUILD (2.11) and COINUTILSLIB_BUILD (master) mark the library's own
# translation units.
cmake_minimum_required(VERSION 3.15)
project(CoinUtils LANGUAGES CXX)

if(NOT COIN_SOURCE_DIR)
    set(COIN_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/CoinUtils")
endif()
set(_src "${COIN_SOURCE_DIR}/src")

file(GLOB COINUTILS_SOURCES "${_src}/*.cpp")
if(NOT COINUTILS_SOURCES)
    message(FATAL_ERROR "no sources in ${_src}")
endif()

add_library(CoinUtils STATIC ${COINUTILS_SOURCES})
target_include_directories(CoinUtils PUBLIC
    $<BUILD_INTERFACE:${_src}>
    $<INSTALL_INTERFACE:include/coin>)
target_compile_definitions(CoinUtils PRIVATE COINUTILS_BUILD COINUTILSLIB_BUILD _CRT_SECURE_NO_WARNINGS)

file(GLOB COINUTILS_HEADERS "${_src}/*.hpp" "${_src}/*.h")
install(TARGETS CoinUtils EXPORT CoinUtilsTargets ARCHIVE DESTINATION lib)
install(FILES ${COINUTILS_HEADERS} DESTINATION include/coin)
install(EXPORT CoinUtilsTargets FILE CoinUtilsConfig.cmake NAMESPACE Coin:: DESTINATION lib/cmake/CoinUtils)
