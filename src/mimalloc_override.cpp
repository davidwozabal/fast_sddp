// Replaces the global operator new and delete of the fast-sddp extension module with mimalloc.
//
// setup.py and CMakeLists.txt compile this file only when they link a mimalloc static library that
// does not override malloc itself (built by build/build_mimalloc_unix.sh on Linux or
// build/build_mimalloc_windows.ps1, MI_OVERRIDE=OFF), and then define FSDDP_MIMALLOC_OVERRIDE.
// The Windows wheels use it by default; on Linux it is linked only when FSDDP_MIMALLOC names a
// prefix (docs/dev/BUILDING.md, section 5).
// It lies outside the source directories the builds glob (src/<module>/), so the C++ tests and
// the other builds never pick it up.
//
// Scope of the replacement. The definitions below bind every operator new and delete of the
// extension's own code (fast-sddp, Clp, CoinUtils, pybind11) to mimalloc. They must not leak into
// the process:
//   * Linux: the extension is linked with -static-libstdc++ and a version script that exports only
//     PyInit__fast_sddp, so these definitions, mimalloc and the C++ runtime are all local to the
//     module. Without the static C++ runtime, std::string members instantiated in the shared
//     libstdc++ would allocate with the system operator new while inline code in the module frees
//     with mimalloc (or the other way round).
//   * Windows: operator new/delete defined in a DLL apply to that DLL only; the Microsoft C++
//     library allocates container memory in header code, i.e. inside the module.
//   * pybind11 keeps a registry shared by all pybind11 modules of the same internals key; the
//     extension always uses a key of its own (PYBIND11_BUILD_ABI="_fast_sddp", see
//     python/src/_fast_sddp.cpp), because other modules could otherwise free nodes this module
//     allocated with mimalloc, or the other way round.
// malloc and free are not replaced: memory that C functions hand out with malloc is freed with
// free as before, and Python's own allocator is not affected.
#ifdef FSDDP_MIMALLOC_OVERRIDE
#include <mimalloc-new-delete.h>
#endif
