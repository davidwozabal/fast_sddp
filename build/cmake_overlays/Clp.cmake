# CMake build of the Clp library for Windows (MSVC or clang-cl), for the release tags (1.17) and
# the master branch. build/build_coin_windows.ps1 copies this file as CMakeLists.txt into the root
# of the Clp source tree and passes COIN_SOURCE_DIR, the package directory with src/ (<root>/Clp
# for a release, <root> itself for master), and CoinUtils_DIR (the CMake package of the CoinUtils
# installation, see CoinUtils.cmake).
#
# Configuration: without HAVE_CONFIG_H the headers take their settings from config_clp_default.h,
# the configuration Clp ships for Visual Studio builds. The sources are those the autotools build
# compiles into libClp without third-party packages: every src/*.cpp except the Abc (parallel
# simplex) files, the Cholesky backends of external solvers, the clp executable and the examples.
# CbcOrClpParam belongs to the solver library in the 1.17 releases and to libClp (next to
# ClpParam) on master. CLP_BUILD (1.17) and CLPLIB_BUILD (master) mark the library's own
# translation units.
cmake_minimum_required(VERSION 3.15)
project(Clp LANGUAGES CXX)

find_package(CoinUtils REQUIRED CONFIG)

if(NOT COIN_SOURCE_DIR)
    set(COIN_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/Clp")
endif()
set(_src "${COIN_SOURCE_DIR}/src")

file(GLOB CLP_SOURCES "${_src}/*.cpp")
if(NOT CLP_SOURCES)
    message(FATAL_ERROR "no sources in ${_src}")
endif()
list(FILTER CLP_SOURCES EXCLUDE REGEX "/(Abc|CoinAbc)[^/]*\\.cpp$")
list(FILTER CLP_SOURCES EXCLUDE REGEX
     "/(ClpCholesky(Mumps|Taucs|Ufl|Wssmp|WssmpKKT)|ClpMain|ClpSolver|Clp_ampl|MyEventHandler|MyMessageHandler|unitTest)\\.cpp$")
if(NOT EXISTS "${_src}/ClpParam.cpp")
    list(FILTER CLP_SOURCES EXCLUDE REGEX "/CbcOrClpParam\\.cpp$")
endif()

add_library(Clp STATIC ${CLP_SOURCES})
target_include_directories(Clp PUBLIC
    $<BUILD_INTERFACE:${_src}>
    $<INSTALL_INTERFACE:include/coin>)
target_compile_definitions(Clp PRIVATE CLP_BUILD CLPLIB_BUILD _CRT_SECURE_NO_WARNINGS)
target_link_libraries(Clp PUBLIC Coin::CoinUtils)

# Public headers of the library (the Abc, OsiClp and executable headers are not needed).
file(GLOB CLP_HEADERS "${_src}/Clp*.hpp" "${_src}/Clp*.h" "${_src}/Idi*.hpp"
     "${_src}/config_clp_default.h" "${_src}/CbcOrClpParam.hpp")
install(TARGETS Clp EXPORT ClpTargets ARCHIVE DESTINATION lib)
install(FILES ${CLP_HEADERS} DESTINATION include/coin)
install(EXPORT ClpTargets FILE ClpConfig.cmake NAMESPACE Coin:: DESTINATION lib/cmake/Clp)
