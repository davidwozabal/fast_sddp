"""Builds the fast-sddp extension module (pybind11 over the C++ core) on macOS, Linux and Windows.

Project metadata (name, version, dependencies) lives in pyproject.toml; this file only describes
the extension. Typical developer use (no installation into the interpreter):

    python3 setup.py build_ext --inplace
    PYTHONPATH=python python3 -c "import fast_sddp"

Wheels: python3 -m pip wheel . -w wheelhouse   (or cibuildwheel, see docs/dev/BUILDING.md)

By default the build is the fastest one the machine can make (run time, not build time, counts;
docs/dev/BUILDING.md, section 1): clang on macOS and Linux, clang-cl with lld-link on Windows, the
extension and Coin-OR linked with ThinLTO across both, and profile-guided optimization from a
workload run on an instrumented build (build/pgo_workload.py, a few minutes, once per source tree,
compiler and settings; the profile is kept in build/pgo/). Without clang (Linux), clang-cl
(Windows), llvm-profdata or numpy the build falls back to what is possible and says so. For quick
development builds: FSDDP_PGO=off.

Coin-OR (CoinUtils and Clp) is linked statically, so the extension has no run-time dependency on
it. Without COIN_PREFIX the build first compiles the Coin-OR version pinned in
build/coin_versions.txt with build/build_coin_unix.sh (macOS, Linux) or
build/build_coin_windows.ps1 (Windows) into a prefix under .coin/ in the source tree, for the
same compiler and tuning as the extension; later builds reuse it. The reasons for the compiler,
flags and allocator chosen below are listed in docs/dev/BUILDING.md, "Performance-relevant build
choices".

Environment variables:
    COIN_PREFIX     an existing prefix with CoinUtils and Clp, used as it is (CLP_PREFIX is
                    accepted as an alias); static archives are preferred, shared libraries only
                    (distribution packages, COIN_PREFIX=/usr) are linked dynamically. Without it:
                    the pinned build described above. The variables of the build scripts apply
                    to that build (COIN_VARIANT, COIN_SRC_DIR, COINUTILS_SRC, CLP_SRC,
                    COIN_OFFLINE, COIN_ROOT, JOBS; docs/dev/BUILDING.md, section 1).
    FSDDP_COMPILER  Linux: "auto" (default) clang and clang++ from the PATH unless CC or CXX is set,
                    "system" the compiler of the Python build (normally GCC), "clang" requires clang.
    FSDDP_NATIVE=1  tune for the build machine (-mcpu=native on arm64, -march=native on x86-64;
                    on Windows -march=native through clang-cl, /arch:AVX2 with MSVC), the
                    extension and the Coin-OR it builds. Off by default: wheels must run on any
                    machine of their platform.
    FSDDP_LTO       "1" (default): link-time optimization of the extension's own sources
                    (-flto=thin with clang, -flto=auto with GCC, -flto=thin plus lld-link with
                    clang-cl, /GL plus /LTCG with MSVC). "0": none. Coin-OR enters as machine
                    code (ordinary static archives) unless COIN_LTO=1 (below).
    FSDDP_MIMALLOC  mimalloc in place of the extension's C++ allocator.
                    "auto" (default): Windows only, the default prefix of
                    build/build_mimalloc_windows.ps1 (MIMALLOC_PREFIX, else
                    <COIN_PREFIX>\\mimalloc, else C:\\coin\\mimalloc) if it holds its build;
                    macOS and Linux: none.
                    "0": none.
                    A directory: a prefix built by build/build_mimalloc_unix.sh or
                    build_mimalloc_windows.ps1 (required: the build fails if it is incomplete).
                    macOS: lib/mimalloc.o; Linux and Windows: the static library plus
                    src/mimalloc_override.cpp, with the C++ runtime kept local to the module.
                    A file (macOS and Linux): an object file or static archive that defines
                    operator new/delete itself (the whole archive is force-loaded).
                    On macOS and Linux mimalloc is an opt-in for experiments: on macOS the object
                    replaces the malloc zone of the whole process, and a build with it crashed
                    on import after matplotlib (docs/dev/BUILDING.md, section 5). On Windows it
                    stays module-local: only a prefix whose stamp says MI_OVERRIDE=OFF is
                    accepted, so nothing replaces malloc or the allocator of the process.
    FSDDP_WIN_COMPILER  Windows only. "auto" (default): clang-cl from Visual Studio's Clang
                    component, C:\\Program Files\\LLVM or the PATH (FSDDP_LLVM_DIR names another
                    directory), falling back to MSVC with a warning if there is none; Coin-OR
                    with the toolset ClangCL if the Visual Studio installation has it, else
                    MSVC. "clang-cl": the same compilers, required: the build stops if clang-cl
                    (with FSDDP_LTO=1 also lld-link) or Visual Studio's ClangCL toolset for
                    Coin-OR is missing (the Windows wheels). "msvc": MSVC for both.
    FSDDP_EXTRA_COMPILE_ARGS  further compiler arguments, appended last (experiments, e.g. -O2).
    COIN_LTO        (clang on macOS and Linux, clang-cl with lld-link on Windows) the Coin-OR built
                    here is compiled to ThinLTO bitcode, so that the link of the extension
                    optimizes across Clp and fast-sddp. "auto" (default): with clang or clang-cl
                    and FSDDP_LTO=1; "1": required; "0": ordinary archives.
    FSDDP_PGO       (clang on macOS and Linux, clang-cl on Windows) profile-guided optimization of
                    the extension and of the Coin-OR built here (passed on as COIN_PGO). "auto"
                    (default): the profile
                    of build/pgo/auto-<key>.profdata, made first if missing (an instrumented
                    build, build/pgo_workload.py, llvm-profdata merge), or no profile with a
                    message where that is impossible; "on": the same, required; "off": none;
                    "generate": an instrumented build (-fprofile-instr-generate);
                    "use:<file.profdata>": optimized with that profile (-fprofile-instr-use).
                    LLVM_PROFDATA names llvm-profdata (default: the one of the compiler's LLVM).
"""
import glob
import hashlib
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig

import pybind11
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = os.path.dirname(os.path.abspath(__file__))
SYSTEM = platform.system()
MACHINE = platform.machine().lower()

# System libraries Coin-OR may have been configured with (taken from its pkg-config files).
# Everything else in those files (readline, ncurses) belongs to the clp executable only.
_ALLOWED_SYSTEM_LIBS = {"-lz", "-lbz2", "-llapack", "-lblas", "-lm"}

# Release flags for clang-cl and MSVC (the same set as build/windows_toolset.ps1). clang-cl
# translates /O2 to its -O3; a cl-style /O3 is ignored by clang-cl and never used.
_WIN_OPT_FLAGS = ["/O2", "/Ob3", "/Oi", "/Ot", "/Oy", "/GS-"]

# System libraries a static mimalloc needs on Windows.
_WIN_MIMALLOC_LIBS = ["psapi", "shell32", "user32", "advapi32", "bcrypt"]


def _env_flag(name, default):
    return os.environ.get(name, default).strip().lower() not in ("0", "off", "no", "false", "")


def _log(msg):
    print(f"fast-sddp: {msg}")


# --- Sources and header dependencies ---

def _sources():
    """C++ sources of the core (src/<module>/*.cpp), plain C sources (src/*.c) and the binding.
    src/mimalloc_override.cpp is added separately when a mimalloc prefix is linked."""
    src = os.path.join(ROOT, "src")
    cpp, c = [], []
    for sub in sorted(os.listdir(src)):
        d = os.path.join(src, sub)
        if os.path.isdir(d):
            cpp += [os.path.join("src", sub, f) for f in sorted(os.listdir(d)) if f.endswith(".cpp")]
        elif sub.endswith(".c"):
            c.append(os.path.join("src", sub))
    return ["python/src/_fast_sddp.cpp"] + cpp + c


def _headers():
    """Public and internal headers, so that a header change triggers a rebuild of the extension."""
    inc = os.path.join(ROOT, "include", "fsddp")
    hdrs = [os.path.join("include", "fsddp", f) for f in sorted(os.listdir(inc))]
    src = os.path.join(ROOT, "src")
    for sub in sorted(os.listdir(src)):
        d = os.path.join(src, sub)
        if os.path.isdir(d):
            hdrs += [os.path.join("src", sub, f) for f in sorted(os.listdir(d)) if f.endswith(".hpp")]
    return hdrs


# --- Coin-OR: the given prefix, or the pinned build of build/coin_versions.txt ---

_COIN_STAMP = os.path.join("share", "fsddp-coin-stamp")


def _coin_include_dir(prefix):
    """The directory under prefix/include that holds ClpSimplex.hpp (coin-or/ or coin/)."""
    for sub in ("coin-or", "coin", ""):
        d = os.path.join(prefix, "include", sub)
        if os.path.exists(os.path.join(d, "ClpSimplex.hpp")):
            return d
    return None


def _read_text(path):
    """A text file written by bash or PowerShell (UTF-8 or UTF-16 with byte-order mark), or ""."""
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as fh:
        raw = fh.read()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return raw.decode(enc, errors="replace")


def _lines(text):
    """The stripped lines of a text (line endings of bash and PowerShell alike)."""
    return [line.strip() for line in text.strip().splitlines()]


def _unix_cc(compiler):
    """The C compiler executable of a Unix compiler object (without a ccache wrapper)."""
    words = [w for w in (getattr(compiler, "compiler", None) or []) if not w.endswith("ccache")]
    return words[0] if words else "cc"


def _coin_script_command(compiler, native, pgo, coin_lto):
    """The command line and environment of the Coin-OR build script of this platform, for the
    compiler, tuning, link-time and profile-guided optimization of the extension."""
    env = dict(os.environ)
    env.pop("COIN_PGO", None)
    if pgo:
        env["COIN_PGO"] = pgo
    env["COIN_LTO"] = "1" if coin_lto else "0"
    if SYSTEM == "Windows":
        shell = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        cmd = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
               os.path.join(ROOT, "build", "build_coin_windows.ps1")]
        if native:
            cmd.append("-Native")
        # "auto" lets the script choose (ClangCL if installed, else MSVC with a warning).
        toolset = {"clang-cl": "ClangCL", "msvc": "MSVC"}.get(_win_compiler_choice())
        if toolset:
            cmd += ["-Toolset", toolset]
        # Coin-OR from the same Visual Studio installation as the extension (recorded by _configure
        # before _use_clang_cl replaced the compiler, whose path then no longer names it).
        inst = getattr(compiler, "_fsddp_vs_installation", None) or _msvc_installation(compiler)
        if inst:
            cmd += ["-VsInstance", inst]
        return cmd, env, {"print": ["-PrintPrefix"], "stamp": ["-PrintStamp"], "prefix": "-Prefix"}
    env.update(CC=_unix_cc(compiler), CXX=_unix_cxx(compiler), NATIVE="1" if native else "0")
    cmd = ["bash", os.path.join(ROOT, "build", "build_coin_unix.sh")]
    return cmd, env, {"print": ["--print-prefix"], "stamp": ["--print-stamp"], "prefix": None}


def _build_pinned_coin(compiler, native, pgo, coin_lto):
    """Builds the Coin-OR of build/coin_versions.txt into its prefix under .coin/ unless that
    prefix already holds it, and returns the prefix."""
    cmd, env, opts = _coin_script_command(compiler, native, pgo, coin_lto)
    env.pop("COIN_PREFIX", None)
    env.pop("CLP_PREFIX", None)
    try:
        prefix = _lines(subprocess.check_output(cmd + opts["print"], env=env).decode())[-1]
        stamp = _lines(subprocess.check_output(cmd + opts["stamp"], env=env).decode())
    except (OSError, subprocess.CalledProcessError, IndexError) as exc:
        sys.exit(f"fast-sddp: the Coin-OR build script failed ({exc}); set COIN_PREFIX to an "
                 "existing Coin-OR prefix or see docs/dev/BUILDING.md, section 1")
    if _lines(_read_text(os.path.join(prefix, _COIN_STAMP))) == stamp:
        _log(f"Coin-OR: {prefix} (pinned build present)")
        return prefix
    _log(f"building Coin-OR ({', '.join(stamp[:2])}) into {prefix}; this takes one "
         "to a few minutes and happens once per compiler and tuning (pip install -v shows the "
         "progress)")
    sys.stdout.flush()
    build = cmd + ([opts["prefix"], prefix] if opts["prefix"] else [prefix])
    try:
        subprocess.check_call(build, env=env)
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"fast-sddp: building Coin-OR failed ({exc}). Offline builds take the sources from "
                 "COIN_SRC_DIR (or COINUTILS_SRC and CLP_SRC); an existing build is used with "
                 "COIN_PREFIX (docs/dev/BUILDING.md, section 1)")
    return prefix


def _describe_coin(prefix):
    """One line on what a given prefix holds, from the stamp of the build scripts."""
    stamp = _read_text(os.path.join(prefix, _COIN_STAMP)).split()
    versions = [s for s in stamp if s.startswith(("CoinUtils=", "Clp="))]
    if versions:
        return f"Coin-OR: {prefix} ({', '.join(versions)})"
    return (f"Coin-OR: {prefix} (not built by build/build_coin_*; versions unknown, the pinned "
            "ones are in build/coin_versions.txt)")


def _pkgconfig_libs(prefix):
    """Allowed system libraries and frameworks from the Libs lines of coinutils.pc and clp.pc."""
    flags = []
    for name in ("coinutils.pc", "clp.pc"):
        pc = os.path.join(prefix, "lib", "pkgconfig", name)
        if not os.path.exists(pc):
            continue
        with open(pc) as fh:
            for line in fh:
                if not line.startswith("Libs:"):
                    continue
                toks = line.split()[1:]
                i = 0
                while i < len(toks):
                    t = toks[i]
                    if t == "-framework" and i + 1 < len(toks):
                        fw = ["-framework", toks[i + 1]]
                        if fw[1] == "Accelerate" and "Accelerate" not in flags:
                            flags += fw
                        i += 2
                        continue
                    if t in _ALLOWED_SYSTEM_LIBS and t not in flags:
                        flags.append(t)
                    i += 1
    return flags


def _find_coin(compiler, native, pgo, coin_lto):
    """Returns (prefix, include_dir, link_args, libraries, library_dirs) for CoinUtils and Clp:
    from COIN_PREFIX (or CLP_PREFIX) if set, else from the pinned build (built if needed)."""
    prefix = os.environ.get("COIN_PREFIX") or os.environ.get("CLP_PREFIX")
    if prefix:
        _log(_describe_coin(prefix))
    else:
        prefix = _build_pinned_coin(compiler, native, pgo, coin_lto)
    inc = _coin_include_dir(prefix)
    lib = os.path.join(prefix, "lib")
    if inc and SYSTEM == "Windows":
        names = []
        for base in ("Clp", "CoinUtils"):
            found = [n for n in (base, "lib" + base) if os.path.exists(os.path.join(lib, n + ".lib"))]
            if found:
                names.append(found[0])
        if len(names) == 2:
            return prefix, inc, [], names, [lib]
    elif inc:
        static = [os.path.join(lib, "libClp.a"), os.path.join(lib, "libCoinUtils.a")]
        if all(os.path.exists(s) for s in static):
            return prefix, inc, static + _pkgconfig_libs(prefix), [], []
        # Shared libraries only (for example distribution packages): link dynamically.
        if any(os.path.exists(os.path.join(lib, f"libClp{ext}")) for ext in (".so", ".dylib")):
            rpath = [f"-Wl,-rpath,{lib}"] if prefix not in ("/usr", "/usr/local") else []
            return prefix, inc, rpath, ["Clp", "CoinUtils"], [lib]
    sys.exit(f"fast-sddp: no CoinUtils/Clp headers and libraries in {prefix}. Without COIN_PREFIX "
             "the build compiles the pinned Coin-OR itself (docs/dev/BUILDING.md, section 1).")


# --- mimalloc ---

class Mimalloc:
    """How mimalloc enters the extension.

    kind "object": an object file or archive that defines operator new/delete itself (Homebrew's
    mimalloc.o, or lib/mimalloc.o of build_mimalloc_unix.sh on macOS); it is linked as is.
    kind "override": a static library without overrides (Linux, Windows); src/mimalloc_override.cpp
    supplies operator new/delete, compiled with include_dir on the include path."""

    def __init__(self, kind, path, include_dir=None, required=False):
        self.kind, self.path, self.include_dir = kind, path, include_dir
        self.required = required     # named explicitly by FSDDP_MIMALLOC: never dropped silently


# Stamp written by build/build_mimalloc_* into <prefix>/share; "kind=static-no-override" marks a
# library built with MI_OVERRIDE=OFF, which defines only the mi_* functions (no malloc or free).
_MI_STAMP = os.path.join("share", "fsddp-mimalloc-stamp")
_MI_NO_OVERRIDE = "kind=static-no-override"


def _mimalloc_from_prefix(prefix, required):
    """The mimalloc build of build/build_mimalloc_* in prefix, or None (error if required)."""
    lib = os.path.join(prefix, "lib")
    inc = os.path.join(prefix, "include")
    if SYSTEM == "Darwin":
        obj = os.path.join(lib, "mimalloc.o")
        if os.path.exists(obj):
            return Mimalloc("object", obj, required=required)
        expected = obj
    else:
        names = ["mimalloc.lib", "mimalloc-static.lib"] if SYSTEM == "Windows" else ["libmimalloc.a"]
        found = [os.path.join(lib, n) for n in names if os.path.exists(os.path.join(lib, n))]
        if found and os.path.exists(os.path.join(inc, "mimalloc-new-delete.h")):
            problem = _override_stamp_problem(prefix) if SYSTEM == "Windows" else None
            if problem is None:
                return Mimalloc("override", found[0], inc, required=required)
            if required:
                sys.exit(f"fast-sddp: FSDDP_MIMALLOC={prefix}: {problem}")
            print(f"fast-sddp: WARNING: {prefix}: {problem}; building without mimalloc",
                  file=sys.stderr)
            return None
        expected = " or ".join(os.path.join(lib, n) for n in names) + " and include/mimalloc-new-delete.h"
    if required:
        sys.exit(f"fast-sddp: FSDDP_MIMALLOC={prefix} lacks {expected}; build it with "
                 "build/build_mimalloc_unix.sh or build/build_mimalloc_windows.ps1")
    return None


def _override_stamp_problem(prefix):
    """Windows: None if the prefix holds the MI_OVERRIDE=OFF build of build_mimalloc_windows.ps1,
    else the reason why it is not used.

    Only src/mimalloc_override.cpp then routes allocations to mimalloc, and operator new/delete
    defined in a DLL bind inside that DLL; malloc, free and the allocators of Python and of other
    extensions stay untouched. A library with its own malloc override (mimalloc's MI_OVERRIDE=ON,
    which on Windows patches the C runtime of the process through mimalloc-redirect.dll) is
    refused, because it would replace the allocator of the whole process."""
    stamp = os.path.join(prefix, _MI_STAMP)
    if _MI_NO_OVERRIDE in _read_text(stamp).split():
        return None
    return (f"{stamp} does not mark a build without malloc override ({_MI_NO_OVERRIDE}); "
            "build the prefix with build/build_mimalloc_windows.ps1")


def _default_mimalloc_prefix():
    """The prefix build/build_mimalloc_windows.ps1 installs into when given none."""
    if os.environ.get("MIMALLOC_PREFIX"):
        return os.environ["MIMALLOC_PREFIX"]
    if os.environ.get("COIN_PREFIX"):
        return os.path.join(os.environ["COIN_PREFIX"], "mimalloc")
    return r"C:\coin\mimalloc"


def _find_mimalloc():
    """Resolves FSDDP_MIMALLOC (see the module docstring) to a Mimalloc or None.

    The default ("auto") links mimalloc only on Windows, where it stays inside the module. On macOS
    and Linux it is linked only when FSDDP_MIMALLOC names it: on macOS the mimalloc object
    replaces the default malloc zone of the whole process (docs/dev/BUILDING.md, section 5)."""
    setting = os.environ.get("FSDDP_MIMALLOC", "auto").strip()
    if setting.lower() in ("0", "off", "no", ""):
        return None
    if setting.lower() == "auto":
        if SYSTEM != "Windows":
            return None
        return _mimalloc_from_prefix(_default_mimalloc_prefix(), required=False)
    if os.path.isdir(setting):
        return _mimalloc_from_prefix(setting, required=True)
    if not os.path.exists(setting):
        sys.exit(f"fast-sddp: FSDDP_MIMALLOC={setting} does not exist")
    if SYSTEM == "Windows":
        sys.exit(f"fast-sddp: FSDDP_MIMALLOC={setting}: on Windows only a prefix built by "
                 "build/build_mimalloc_windows.ps1 is accepted (module-local mimalloc)")
    return Mimalloc("object", setting, required=True)


def _object_link_args(path):
    """Link arguments for a mimalloc object file or a static archive with its own overrides."""
    if SYSTEM == "Windows" or path.endswith(".o") or path.endswith(".obj"):
        return [path]
    # A static archive: its members are not referenced, so they must be force-loaded.
    if SYSTEM == "Darwin":
        return [f"-Wl,-force_load,{path}"]
    return ["-Wl,--whole-archive", path, "-Wl,--no-whole-archive"]


# --- Windows compiler selection ---

def _win_compiler_choice():
    """FSDDP_WIN_COMPILER in lower case: "auto" (the default; clang-cl if found, else MSVC with a
    warning), "clang-cl" (required) or "msvc"."""
    choice = os.environ.get("FSDDP_WIN_COMPILER", "").strip().lower() or "auto"
    if choice not in ("auto", "clang-cl", "msvc"):
        sys.exit(f"fast-sddp: FSDDP_WIN_COMPILER must be 'auto', 'clang-cl' or 'msvc', not {choice!r}")
    return choice


def _vs_installation_of(cl_path):
    """The Visual Studio installation directory that holds cl_path (an MSVC compiler,
    <installation>\\VC\\Tools\\MSVC\\<version>\\bin\\...), or None."""
    if not cl_path:
        return None
    marker = os.sep + os.path.join("vc", "tools", "msvc") + os.sep
    k = os.path.normcase(os.path.abspath(cl_path)).rfind(marker)
    return os.path.abspath(cl_path)[:k] if k > 0 else None


def _msvc_installation(compiler):
    """The Visual Studio installation of the MSVC that setuptools selected for the extension (the
    newest with the x64 C++ tools, found with vswhere), or None."""
    if not getattr(compiler, "initialized", True):
        compiler.initialize()
    return _vs_installation_of(getattr(compiler, "cc", None))


def _vs_llvm_dir_of(cl_path):
    """bin directory of the clang in the Visual Studio installation that holds cl_path, or None."""
    inst = _vs_installation_of(cl_path)
    return os.path.join(inst, "VC", "Tools", "Llvm", "x64", "bin") if inst else None


def _vs_llvm_dirs():
    """bin directories of the clang that Visual Studio installations with the clang component ship
    (any version, newest first)."""
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                           "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not os.path.exists(vswhere):
        return []
    try:
        out = subprocess.check_output(
            [vswhere, "-products", "*", "-prerelease", "-sort", "-requires",
             "Microsoft.VisualStudio.Component.VC.Llvm.Clang", "-property", "installationPath"],
            stderr=subprocess.DEVNULL).decode(errors="replace").splitlines()
    except (OSError, subprocess.CalledProcessError):
        return []
    return [os.path.join(p.strip(), "VC", "Tools", "Llvm", "x64", "bin") for p in out if p.strip()]


def _find_llvm_windows(cl_path):
    """Directory holding clang-cl.exe (and normally lld-link.exe), or None. The clang of the Visual
    Studio installation whose MSVC setuptools selected (cl_path) comes first: its version matches
    the Microsoft C++ library headers it compiles, and build_coin_windows.ps1 selects the same
    installation (the newest with the x64 C++ tools) for Coin-OR and mimalloc; then the clang of
    other Visual Studio installations, of C:\\Program Files\\LLVM and of the PATH."""
    dirs = []
    env = os.environ.get("FSDDP_LLVM_DIR")
    if env:
        dirs += [env, os.path.join(env, "bin")]
    own = _vs_llvm_dir_of(cl_path)
    if own:
        dirs.append(own)
    dirs += _vs_llvm_dirs()
    dirs.append(os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "LLVM", "bin"))
    on_path = shutil.which("clang-cl")
    if on_path:
        dirs.append(os.path.dirname(on_path))
    for d in dirs:
        if os.path.exists(os.path.join(d, "clang-cl.exe")):
            return d
    return None


def _windows_llvm_dir():
    """Directory of the clang-cl that the build of the extension will use (see _use_clang_cl),
    found from the MSVC that setuptools selects, or None. For the profile, which is made before
    setuptools creates its compiler object."""
    cl = None
    try:
        from distutils.ccompiler import new_compiler   # setuptools' distutils
        compiler = new_compiler()
        compiler.initialize()
        cl = getattr(compiler, "cc", None)
    except Exception:   # no MSVC found: _find_llvm_windows still looks elsewhere
        pass
    return _find_llvm_windows(cl)


def _clang_profile_runtime_args(clang_cl):
    """Link arguments for the profile runtime of clang-cl's LLVM (clang_rt.profile-x86_64.lib, or
    clang_rt.profile.lib in a per-target directory), which instrumented objects need and lld-link
    does not find by itself: its directory as /LIBPATH and the library."""
    root = os.path.dirname(os.path.dirname(clang_cl))
    found = sorted(glob.glob(os.path.join(root, "lib", "clang", "*", "lib", "**", "clang_rt.profile*.lib"),
                             recursive=True))
    x64 = [f for f in found
           if "x86_64" in os.path.basename(f) or "x86_64" in os.path.basename(os.path.dirname(f))]
    if not x64:
        sys.exit(f"fast-sddp: FSDDP_PGO: the profile runtime (clang_rt.profile*.lib) of {clang_cl} is "
                 f"not in {os.path.join(root, 'lib', 'clang')}")
    return [f"/LIBPATH:{os.path.dirname(x64[-1])}", x64[-1]]


def _use_clang_cl(compiler, lto):
    """Makes the setuptools MSVC compiler object run clang-cl (and lld-link for LTO).

    setuptools' compiler options contain /GL and its link options /LTCG (MSVC link-time code
    generation). Both are removed here: clang-cl would turn /GL into LLVM bitcode that only
    lld-link can link, and LTO is requested explicitly with -flto=thin when wanted. Returns
    whether clang-cl is used and whether its LTO can be linked."""
    if not compiler.initialized:
        compiler.initialize()
    for attr in ("compile_options", "compile_options_debug"):
        opts = getattr(compiler, attr, None)
        if isinstance(opts, list):
            opts[:] = [o for o in opts if o.upper() != "/GL"]
    for attr in dir(compiler):
        if attr.startswith("ldflags") or attr == "_ldflags":
            val = getattr(compiler, attr, None)
            lists = val.values() if isinstance(val, dict) else [val]
            for lst in lists:
                if isinstance(lst, list):
                    lst[:] = [o for o in lst if o.upper() != "/LTCG"]

    choice = _win_compiler_choice()
    if choice == "msvc":
        return False, False
    llvm = _find_llvm_windows(getattr(compiler, "cc", None))
    if llvm is None:
        missing = ("clang-cl not found (Visual Studio component 'C++ Clang Compiler for Windows', "
                   "LLVM in C:\\Program Files\\LLVM or on the PATH, or FSDDP_LLVM_DIR)")
        if choice == "clang-cl":
            sys.exit(f"fast-sddp: FSDDP_WIN_COMPILER=clang-cl, but {missing}")
        print(f"fast-sddp: WARNING: {missing}; compiling with MSVC, which gives slower code",
              file=sys.stderr)
        return False, False
    compiler.cc = os.path.join(llvm, "clang-cl.exe")
    lld = os.path.join(llvm, "lld-link.exe")
    can_lto = os.path.exists(lld)
    if lto and can_lto:
        compiler.linker = lld
    elif lto:
        if choice == "clang-cl":
            sys.exit("fast-sddp: FSDDP_WIN_COMPILER=clang-cl with FSDDP_LTO=1, but there is no "
                     f"lld-link next to {compiler.cc}")
        print("fast-sddp: WARNING: lld-link not found next to clang-cl; building without LTO",
              file=sys.stderr)
    _log(f"Windows compiler {compiler.cc}, linker {compiler.linker}")
    return True, can_lto


def _restore_msvc_ltcg(compiler):
    """MSVC with LTO: /LTCG at link time (setuptools' default, removed by _use_clang_cl)."""
    for attr in ("ldflags_shared", "ldflags_shared_debug"):
        lst = getattr(compiler, attr, None)
        if isinstance(lst, list) and "/LTCG" not in lst:
            lst.append("/LTCG")


# --- Flags per platform ---

if SYSTEM == "Darwin":
    # 11.0 is the first macOS release on arm64 and the deployment target of the wheels.
    os.environ.setdefault("MACOSX_DEPLOYMENT_TARGET", "11.0")
    # A universal2 Python would otherwise compile every source for arm64 and x86_64, while the
    # static Coin libraries hold one architecture only. cibuildwheel sets ARCHFLAGS itself. The
    # platform tag of a wheel built this way names the one architecture, not universal2.
    if "ARCHFLAGS" not in os.environ:
        os.environ["ARCHFLAGS"] = f"-arch {platform.machine()}"
        os.environ.setdefault("_PYTHON_HOST_PLATFORM",
                              f"macosx-{os.environ['MACOSX_DEPLOYMENT_TARGET']}-{platform.machine()}")


def _static_libstdcxx_available(cxx):
    """True if the C++ compiler can link libstdc++ statically (it knows a libstdc++.a)."""
    try:
        out = subprocess.check_output([cxx, "-print-file-name=libstdc++.a"],
                                      stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return False
    return os.path.isabs(out) and os.path.exists(out)


def _configure_windows(ext, compiler, native, lto, pgo, mi, clang_cl, can_lto):
    args = ["/std:c++17", "/EHsc", "/DNDEBUG", "/D_CRT_SECURE_NO_WARNINGS"] + _WIN_OPT_FLAGS
    if clang_cl:
        # The Microsoft C++ library refuses clang versions older than the ones it was tested
        # with; a clang-cl from C:\Program Files\LLVM can be older than Visual Studio's headers.
        args.append("/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")
        if native:
            args.append("/clang:-march=native")
        if lto and can_lto:
            args.append("-flto=thin")
            # The code generation of the LTO link at -O3, as -flto=thin -O3 on macOS and Linux
            # (lld-link's default is 2).
            ext.extra_link_args.append("/opt:lldlto=3")
        if pgo == "generate":
            args.append("-fprofile-instr-generate")
            ext.extra_link_args += _clang_profile_runtime_args(compiler.cc)
        elif pgo:
            args.append("-fprofile-instr-use=" + pgo[len("use:"):])
    else:
        args.append("/Zc:__cplusplus")   # a correct __cplusplus (mimalloc-new-delete.h tests it)
        if native:
            args.append("/arch:AVX2")
        if lto:
            args.append("/GL")
            _restore_msvc_ltcg(compiler)
    ext.extra_compile_args += args
    ext.extra_link_args += ["/OPT:REF", "/OPT:ICF"]
    if mi is not None and mi.kind == "override":
        ext.libraries += _WIN_MIMALLOC_LIBS


def _unix_cxx(compiler):
    """The C++ compiler executable of a Unix compiler object (without a ccache wrapper)."""
    words = [w for w in (getattr(compiler, "compiler_cxx", None) or []) if not w.endswith("ccache")]
    return words[0] if words else "c++"


# --- The fastest build by default: clang, Coin-OR as ThinLTO bitcode, profile-guided optimization ---

def _choose_compiler():
    """FSDDP_COMPILER on Linux: "auto" (default) builds with clang and clang++ from the PATH when
    neither CC nor CXX is set and both exist, "system" with the compiler of the Python build
    (normally GCC), "clang" requires clang. Other platforms: Apple's clang on macOS, see
    FSDDP_WIN_COMPILER on Windows. Sets CC and CXX, which setuptools and the Coin-OR build read."""
    choice = os.environ.get("FSDDP_COMPILER", "auto").strip().lower()
    if choice not in ("auto", "clang", "system"):
        sys.exit(f"fast-sddp: FSDDP_COMPILER must be 'auto', 'clang' or 'system', not {choice!r}")
    if SYSTEM != "Linux" or choice == "system" or os.environ.get("CC") or os.environ.get("CXX"):
        return
    cc, cxx = shutil.which("clang"), shutil.which("clang++")
    if cc and cxx:
        os.environ["CC"], os.environ["CXX"] = cc, cxx
        _log(f"compiler {cxx} (FSDDP_COMPILER=system would keep the compiler of the Python build)")
    elif choice == "clang":
        sys.exit("fast-sddp: FSDDP_COMPILER=clang, but clang and clang++ are not on the PATH")
    else:
        _log("clang not found; building with the compiler of the Python build, without Coin-OR LTO "
             "and profile-guided optimization (slower code; docs/dev/BUILDING.md, section 1)")


def _configured_cxx():
    """The C++ compiler command that setuptools will use (CXX, else the Python build's)."""
    cxx = os.environ.get("CXX") or sysconfig.get_config_var("CXX") or "c++"
    words = [w for w in shlex.split(cxx) if not w.endswith("ccache")]
    return words[0] if words else "c++"


def _is_clang(cxx):
    if SYSTEM == "Darwin" or "clang" in os.path.basename(cxx):
        return True
    try:
        out = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "clang" in out.lower()


def _coin_lto_setting(cxx, lto):
    """COIN_LTO: "auto" (default) compiles the Coin-OR built here to ThinLTO bitcode with clang on
    macOS and Linux when FSDDP_LTO is on, "1" requires it, "0" builds ordinary archives."""
    value = os.environ.get("COIN_LTO", "auto").strip().lower()
    if value == "auto":
        return SYSTEM != "Windows" and lto and _is_clang(cxx)
    on = value not in ("0", "off", "no", "false", "")
    if on and not lto:
        sys.exit("fast-sddp: COIN_LTO=1 (Coin-OR as LTO bitcode) needs FSDDP_LTO=1")
    if on and (SYSTEM == "Windows" or not _is_clang(cxx)):
        sys.exit("fast-sddp: COIN_LTO=1 needs clang on macOS or Linux")
    return on


def _coin_lto_windows(clang_cl, can_lto, lto):
    """COIN_LTO on Windows: "auto" (default) compiles the Coin-OR built here to ThinLTO bitcode when
    the extension is compiled by clang-cl and linked by lld-link with FSDDP_LTO=1, "1" requires
    it, "0" builds ordinary archives."""
    value = os.environ.get("COIN_LTO", "auto").strip().lower()
    possible = clang_cl and can_lto and lto
    if value == "auto":
        return possible
    on = value not in ("0", "off", "no", "false", "")
    if on and not possible:
        sys.exit("fast-sddp: COIN_LTO=1 needs clang-cl with lld-link and FSDDP_LTO=1 on Windows")
    return on


def _pgo_mode():
    """FSDDP_PGO (or COIN_PGO): "auto" (default), "on", "off", "generate" or "use:<file>"."""
    value = (os.environ.get("FSDDP_PGO") or os.environ.get("COIN_PGO") or "auto").strip()
    low = value.lower()
    if low in ("auto", "on", "off"):
        return low
    if low in ("1", "yes", "true"):
        return "on"
    if low in ("0", "no", "false", "none"):
        return "off"
    if low == "generate":
        return low
    if value.startswith("use:"):
        path = os.path.abspath(value[len("use:"):])
        if not os.path.exists(path):
            sys.exit(f"fast-sddp: FSDDP_PGO: the profile {path} does not exist")
        return "use:" + path
    sys.exit(f"fast-sddp: FSDDP_PGO must be 'auto', 'on', 'off', 'generate' or 'use:<file.profdata>', not {value!r}")


def _pgo_setting():
    """The profile flag of this build: "" (none), "generate" or "use:<path>" (after
    _prepare_profile has turned "auto" and "on" into one of them)."""
    mode = _pgo_mode()
    return mode if mode == "generate" or mode.startswith("use:") else ""


def _llvm_major(cmd):
    """The major version of an LLVM tool or compiler ("clang version 19.1.5", "LLVM version
    19.1.5"), or None."""
    try:
        out = subprocess.run(cmd + ["--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for word in ("clang version ", "LLVM version "):
        k = out.find(word)
        if k >= 0:
            major = out[k + len(word):].split(".")[0]
            return int(major) if major.isdigit() else None
    return None


def _find_llvm_profdata(cxx):
    """llvm-profdata of the same LLVM as the compiler: "xcrun llvm-profdata" on macOS, on Windows
    the one next to clang-cl, else one of another LLVM installation with the same major version
    (Visual Studio's, C:\\Program Files\\LLVM, the PATH), elsewhere the one next to the resolved
    compiler (/usr/lib/llvm-<n>/bin on Debian and Ubuntu), llvm-profdata-<n> or llvm-profdata on
    the PATH; LLVM_PROFDATA overrides. None if there is none."""
    if os.environ.get("LLVM_PROFDATA"):
        return shlex.split(os.environ["LLVM_PROFDATA"])
    if SYSTEM == "Darwin":
        cand = [["xcrun", "llvm-profdata"]]
    elif SYSTEM == "Windows":
        # A profile must be merged by the LLVM version that reads it: an llvm-profdata of another
        # major version can write an indexed format that this clang-cl does not know.
        major = _llvm_major([cxx])
        dirs = [os.path.dirname(cxx)] + _vs_llvm_dirs() + [
            os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "LLVM", "bin")]
        on_path = shutil.which("llvm-profdata")
        if on_path:
            dirs.append(os.path.dirname(on_path))
        cand = []
        for d in dirs:
            exe = os.path.join(d, "llvm-profdata.exe")
            if os.path.exists(exe) and [exe] not in cand and (
                    d == os.path.dirname(cxx) or (major is not None and _llvm_major([exe]) == major)):
                cand.append([exe])
    else:
        path = shutil.which(cxx) or cxx
        cand = [[os.path.join(os.path.dirname(os.path.realpath(path)), "llvm-profdata")]]
        try:
            out = subprocess.run([cxx, "-dumpversion"], capture_output=True, text=True, timeout=60).stdout
            major = out.strip().split(".")[0]
            if major.isdigit():
                cand.append([f"llvm-profdata-{major}"])
        except (OSError, subprocess.SubprocessError):
            pass
        cand.append(["llvm-profdata"])
    for c in cand:
        try:
            if subprocess.run(c + ["merge", "--help"], capture_output=True, timeout=60).returncode == 0:
                return c
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def _profile_key(cxx, coin_lto):
    """Hash of everything a profile depends on: compiler version, tuning, Coin-OR pin and build
    recipe, the C++ sources, the workload, the case and its data, and the Python package through
    which the workload drives the extension."""
    h = hashlib.sha256()
    try:
        h.update(subprocess.run([cxx, "--version"], capture_output=True, timeout=60).stdout)
    except (OSError, subprocess.SubprocessError):
        h.update(cxx.encode())
    h.update(repr((_env_flag("FSDDP_NATIVE", "0"), coin_lto, os.environ.get("COIN_VARIANT", ""),
                   os.environ.get("COIN_PREFIX") or os.environ.get("CLP_PREFIX") or "")).encode())
    files = sorted(glob.glob(os.path.join(ROOT, "src", "**", "*.*"), recursive=True)
                   + glob.glob(os.path.join(ROOT, "include", "fsddp", "*"))
                   + glob.glob(os.path.join(ROOT, "python", "src", "*")))
    coin_build = (["build_coin_windows.ps1", "windows_toolset.ps1"] if SYSTEM == "Windows"
                  else ["build_coin_unix.sh"])
    files += [os.path.join(ROOT, "build", n) for n in ["coin_versions.txt", "pgo_workload.py"] + coin_build]
    if SYSTEM == "Windows":
        files += sorted(glob.glob(os.path.join(ROOT, "build", "cmake_overlays", "*")))
    files += [os.path.join(ROOT, "cases", "brazil", "case.py")]
    files += sorted(glob.glob(os.path.join(ROOT, "cases", "brazil", "data", "*.csv")))
    files += sorted(glob.glob(os.path.join(ROOT, "python", "fast_sddp", "*.py")))
    for f in files:
        h.update(os.path.relpath(f, ROOT).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def _prepare_profile():
    """FSDDP_PGO "auto" or "on": the profile of this source tree and compiler, made when missing.

    An instrumented build of the extension and of Coin-OR (FSDDP_PGO=generate, a nested
    "setup.py build_ext" into build/pgo/auto-<key>/) runs build/pgo_workload.py; llvm-profdata
    merges the raw profiles into build/pgo/auto-<key>.profdata, which later builds of the same
    sources, compiler and settings reuse. The build that follows uses it (FSDDP_PGO=use:<file>).
    "auto" builds without a profile, with a message, where that is not possible (a compiler other
    than clang or clang-cl, no llvm-profdata, no numpy, a failing step); "on" stops there."""
    mode = _pgo_mode()
    if mode not in ("auto", "on"):
        return
    lto = _env_flag("FSDDP_LTO", "1")
    reason, profdata, coin_lto = None, None, False
    if SYSTEM == "Windows":
        llvm = None if _win_compiler_choice() == "msvc" else _windows_llvm_dir()
        if _win_compiler_choice() == "msvc":
            reason = "FSDDP_WIN_COMPILER=msvc (profile-guided builds need clang-cl)"
        elif llvm is None:
            reason = ("clang-cl not found (Visual Studio component 'C++ Clang Compiler for Windows', "
                      "C:\\Program Files\\LLVM, the PATH or FSDDP_LLVM_DIR)")
        else:
            cxx = os.path.join(llvm, "clang-cl.exe")
            coin_lto = _coin_lto_windows(True, os.path.exists(os.path.join(llvm, "lld-link.exe")), lto)
    else:
        cxx = _configured_cxx()
        coin_lto = _coin_lto_setting(cxx, lto)
        if not _is_clang(cxx):
            reason = f"the compiler {cxx} is not clang (FSDDP_COMPILER, CC and CXX)"
    if reason is None:
        profdata = _find_llvm_profdata(cxx)
        if profdata is None:
            reason = "llvm-profdata of the compiler's LLVM not found (LLVM_PROFDATA)"
        elif subprocess.run([sys.executable, "-c", "import numpy"], capture_output=True).returncode != 0:
            reason = "numpy, which the profile workload needs, is not installed"
    if reason:
        if mode == "on":
            sys.exit(f"fast-sddp: FSDDP_PGO=on: {reason}")
        _log(f"no profile-guided optimization: {reason}")
        os.environ["FSDDP_PGO"] = "off"
        return
    key = _profile_key(cxx, coin_lto)
    pgo_dir = os.path.join(ROOT, "build", "pgo")
    profile = os.path.join(pgo_dir, f"auto-{key}.profdata")
    if os.path.exists(profile):
        _log(f"profile-guided optimization with {profile} (made for these sources and settings)")
        os.environ["FSDDP_PGO"] = "use:" + profile
        return
    work = os.path.join(pgo_dir, f"auto-{key}")
    shutil.rmtree(work, ignore_errors=True)
    gen = os.path.join(work, "instrumented")
    raw = os.path.join(work, "raw")
    os.makedirs(os.path.join(gen, "fast_sddp"))
    os.makedirs(raw)
    for f in glob.glob(os.path.join(ROOT, "python", "fast_sddp", "*.py")):
        shutil.copy(f, os.path.join(gen, "fast_sddp"))
    env = dict(os.environ, FSDDP_PGO="generate", COIN_LTO="1" if coin_lto else "0")
    env.pop("COIN_PGO", None)
    run_env = dict(env, PYTHONPATH=os.pathsep.join([gen] + [p for p in [os.environ.get("PYTHONPATH")] if p]),
                   LLVM_PROFILE_FILE=os.path.join(raw, "%p-%m.profraw"))
    _log(f"profile-guided optimization: instrumented build, workload and profile in {work} "
         "(once per source tree, compiler and settings; FSDDP_PGO=off skips it)")
    _log(f"profile tool {' '.join(profdata)}")
    try:
        subprocess.run([sys.executable, os.path.join(ROOT, "setup.py"), "build_ext", "--build-lib", gen,
                        "--build-temp", os.path.join(work, "instrumented-tmp")], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "build", "pgo_workload.py")], cwd=ROOT, env=run_env,
                       check=True)
        raws = sorted(glob.glob(os.path.join(raw, "*.profraw")))
        if not raws:
            raise RuntimeError("the workload wrote no profile")
        subprocess.run(profdata + ["merge", "-output=" + profile + ".part"] + raws, check=True)
        os.replace(profile + ".part", profile)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        if mode == "on":
            sys.exit(f"fast-sddp: FSDDP_PGO=on: making the profile failed ({e})")
        print(f"fast-sddp: WARNING: making the profile failed ({e}); building without profile-guided "
              "optimization", file=sys.stderr)
        os.environ["FSDDP_PGO"] = "off"
        return
    shutil.rmtree(work, ignore_errors=True)
    _log(f"profile-guided optimization with {profile}")
    os.environ["FSDDP_PGO"] = "use:" + profile


def _configure_unix(ext, compiler, native, lto, pgo, mi, build_temp):
    cxx = _unix_cxx(compiler)
    is_clang = "clang" in os.path.basename(cxx) or SYSTEM == "Darwin"
    ext.extra_compile_args += ["-std=c++17", "-O3", "-DNDEBUG", "-Wno-deprecated-declarations",
                               "-fvisibility=hidden", "-fvisibility-inlines-hidden"]
    if native:
        ext.extra_compile_args.append("-mcpu=native" if MACHINE in ("arm64", "aarch64") else "-march=native")
    if lto:
        flag = "-flto=thin" if is_clang else "-flto=auto"
        ext.extra_compile_args.append(flag)
        ext.extra_link_args += [flag, "-O3"]
    if pgo and not is_clang:
        sys.exit("fast-sddp: FSDDP_PGO needs clang (clang's instrumentation profiles)")
    if pgo == "generate":
        ext.extra_compile_args.append("-fprofile-instr-generate")
        ext.extra_link_args.append("-fprofile-instr-generate")
    elif pgo:
        ext.extra_compile_args.append("-fprofile-instr-use=" + pgo[len("use:"):])
    if SYSTEM == "Darwin":
        return
    ext.extra_compile_args.append("-pthread")
    ext.extra_link_args.append("-pthread")
    # Only the module init function is exported; everything else (fast-sddp, Coin-OR, mimalloc,
    # a static C++ runtime) binds inside the module and cannot be interposed by, or interpose,
    # symbols of Python or other extensions. --exclude-libs hides the archives' symbols as well.
    os.makedirs(build_temp, exist_ok=True)
    script = os.path.join(build_temp, "fast_sddp.map")
    with open(script, "w") as fh:
        fh.write("{ global: PyInit__fast_sddp; local: *; };\n")
    ext.extra_link_args += [f"-Wl,--version-script={script}", "-Wl,--exclude-libs,ALL"]
    if mi is not None and mi.kind == "override":
        # The C++ runtime inside the module, see src/mimalloc_override.cpp.
        ext.extra_link_args.append("-static-libstdc++")


def _check_static_runtime(mi, compiler):
    """On Linux the module-local mimalloc needs a static libstdc++. Without one, an explicitly
    requested mimalloc stops the build, an automatically found one is left out."""
    if mi is None or mi.kind != "override" or SYSTEM in ("Darwin", "Windows"):
        return mi
    if _static_libstdcxx_available(_unix_cxx(compiler)):
        return mi
    msg = ("mimalloc needs a static libstdc++ on Linux (package libstdc++-static or the compiler "
           "toolset's libstdc++.a; see src/mimalloc_override.cpp)")
    if mi.required:
        sys.exit(f"fast-sddp: {msg}; install it or build with FSDDP_MIMALLOC=0")
    print(f"fast-sddp: WARNING: {msg}; building without mimalloc", file=sys.stderr)
    return None


def _configure(ext, compiler, build_temp):
    """Adds the Coin-OR, compiler, linker and allocator settings to the extension. Runs only when
    the extension is built, so that metadata and sdist builds do not need Coin-OR."""
    native = _env_flag("FSDDP_NATIVE", "0")
    lto = _env_flag("FSDDP_LTO", "1")
    pgo = _pgo_setting()
    if SYSTEM == "Windows":
        # The Visual Studio installation of setuptools' MSVC, for the Coin-OR build, before
        # _use_clang_cl replaces the compiler.
        compiler._fsddp_vs_installation = _msvc_installation(compiler)
        clang_cl, can_lto = _use_clang_cl(compiler, lto)
        coin_lto = _coin_lto_windows(clang_cl, can_lto, lto)
        if pgo and not clang_cl:
            sys.exit("fast-sddp: FSDDP_PGO (profile-guided optimization) needs clang-cl on Windows")
    else:
        coin_lto = _coin_lto_setting(_unix_cxx(compiler), lto)
    _log(f"Coin-OR as ThinLTO bitcode: {'yes' if coin_lto else 'no'}; profile: {pgo or 'none'}")
    coin_prefix, coin_inc, coin_link, coin_libraries, coin_library_dirs = _find_coin(compiler, native, pgo, coin_lto)
    mi = _check_static_runtime(_find_mimalloc(), compiler)
    ext.include_dirs += [os.path.join(ROOT, "include"), pybind11.get_include(), coin_inc]
    ext.libraries += coin_libraries
    ext.library_dirs += coin_library_dirs
    ext.extra_link_args += coin_link

    # A pybind11 registry ("internals") of this module's own, whatever the platform and allocator.
    # pybind11 modules built with the same internals key share one registry of C++ containers in
    # the interpreter; a module whose operator delete differs from that of the module that
    # allocated a registry node (mimalloc here, the system allocator in matplotlib's extensions)
    # would free foreign memory. pybind11 builds the key from PYBIND11_BUILD_ABI, so this module's
    # key ends in "_fast_sddp__" (__pybind11_internals_v12_system_fast_sddp__ on macOS with
    # pybind11 3.1). fast-sddp passes no C++ objects to other pybind11 modules, so nothing is lost
    # by the separation.
    ext.define_macros.append(("PYBIND11_BUILD_ABI", '"_fast_sddp"'))
    if mi is not None and mi.kind == "override":
        ext.sources.append(os.path.join("src", "mimalloc_override.cpp"))
        ext.include_dirs.append(mi.include_dir)
        ext.define_macros.append(("FSDDP_MIMALLOC_OVERRIDE", "1"))

    if SYSTEM == "Windows":
        _configure_windows(ext, compiler, native, lto, pgo, mi, clang_cl, can_lto)
    else:
        _configure_unix(ext, compiler, native, lto, pgo, mi, build_temp)

    if mi is not None:
        _log(f"mimalloc ({mi.kind}) from {mi.path}")
        if SYSTEM == "Darwin":
            print("fast-sddp: WARNING: the mimalloc object replaces the default malloc zone of the "
                  "whole Python process once fast_sddp is imported; use this build for experiments "
                  "only (docs/dev/BUILDING.md, section 5)", file=sys.stderr)
        ext.extra_link_args += [mi.path] if mi.kind == "override" else _object_link_args(mi.path)
    else:
        _log("mimalloc not linked (system allocator)")
    extra = os.environ.get("FSDDP_EXTRA_COMPILE_ARGS", "").strip()
    if extra:
        ext.extra_compile_args += shlex.split(extra)
    _log(f"compile args {' '.join(ext.extra_compile_args)}")
    _log(f"link args {' '.join(ext.extra_link_args)}")
    _track_configuration(ext, compiler, build_temp, coin_prefix)


def _track_configuration(ext, compiler, build_temp, coin_prefix):
    """Makes the extension depend on its build configuration and on the Coin-OR it links.

    setuptools rebuilds an extension only when a source or a file in ``depends`` is newer than the
    module. The configuration (compiler, flags, include directories, Coin-OR prefix) is written to
    a file in build_temp whenever it differs from the last build, so that a change of COIN_PREFIX,
    COIN_VARIANT or a flag rebuilds everything instead of reusing objects compiled against other
    Coin-OR headers; the Coin-OR archives and stamp catch a rebuild of the same prefix."""
    text = "\n".join([
        f"compiler {getattr(compiler, 'compiler_cxx', None) or getattr(compiler, 'cc', '')}",
        f"coin {coin_prefix}",
        f"include {ext.include_dirs}",
        f"macros {ext.define_macros}",
        f"sources {ext.sources}",
        f"compile {ext.extra_compile_args}",
        f"link {ext.extra_link_args}",
        f"libraries {ext.libraries} {ext.library_dirs}",
    ]) + "\n"
    os.makedirs(build_temp, exist_ok=True)
    path = os.path.join(build_temp, "fast_sddp-build-config.txt")
    if _read_text(path) != text:
        with open(path, "w") as fh:
            fh.write(text)
    ext.depends.append(path)
    for name in ("share/fsddp-coin-stamp", "lib/libClp.a", "lib/libCoinUtils.a", "lib/Clp.lib",
                 "lib/CoinUtils.lib"):
        dep = os.path.join(coin_prefix, *name.split("/"))
        if os.path.exists(dep):
            ext.depends.append(dep)


def _is_cxx_only(arg):
    return arg.startswith(("-std=", "/std:")) or arg in ("-fvisibility-inlines-hidden", "/EHsc")


class BuildExt(build_ext):
    """build_ext that chooses the compiler, makes the profile of a profile-guided build, resolves
    Coin-OR and the allocator at build time and compiles the plain C sources (src/*.c) without
    the C++-only flags."""

    def run(self):
        _choose_compiler()
        _prepare_profile()
        super().run()

    def build_extensions(self):
        for ext in self.extensions:
            _configure(ext, self.compiler, self.build_temp)
        orig = self.compiler.compile

        def compile_split(sources, *args, extra_postargs=None, **kwargs):
            c = [s for s in sources if s.endswith(".c")]
            cxx = [s for s in sources if not s.endswith(".c")]
            objects = []
            if cxx:
                objects += orig(cxx, *args, extra_postargs=extra_postargs, **kwargs)
            if c:
                c_args = [a for a in (extra_postargs or []) if not _is_cxx_only(a)]
                objects += orig(c, *args, extra_postargs=c_args, **kwargs)
            return objects

        self.compiler.compile = compile_split
        super().build_extensions()


ext = Extension(
    "fast_sddp._fast_sddp",
    sources=_sources(),
    depends=_headers(),
    language="c++",
)

# --- the project description on PyPI ---
REPOSITORY = "https://github.com/davidwozabal/fast_sddp"


def pypi_readme():
    """README.md with its links into the repository made absolute.

    In the repository the links are relative, so that they work in every copy of it. PyPI shows
    the text outside the repository: there a link to a file points to that file on the main
    branch on GitHub, and an image to its raw file. The <samp> tags around the name of the
    library (typewriter font on GitHub) are removed, since PyPI does not render them."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"</?samp>", "", text)
    relative = r"(?!https?://|#|mailto:)"
    raw = REPOSITORY.replace("github.com", "raw.githubusercontent.com") + "/main/"
    text = re.sub(r'(<img\b[^>]*\bsrc=")%s([^"]+")' % relative, r"\g<1>%s\g<2>" % raw, text)
    text = re.sub(r"(\]\()%s([^)\s]+\))" % relative, r"\g<1>%s/blob/main/\g<2>" % REPOSITORY, text)
    return text


# setuptools' own build products go to build/py: an sdist leaves out everything under the build
# base, and build/ also holds the Coin-OR pin and build scripts that the sdist needs (MANIFEST.in).
setup(ext_modules=[ext], cmdclass={"build_ext": BuildExt},
      long_description=pypi_readme(), long_description_content_type="text/markdown",
      options={"build": {"build_base": os.path.join("build", "py")}})
