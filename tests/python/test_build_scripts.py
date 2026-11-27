"""The Coin-OR pin and the prefix selection of build/build_coin_unix.sh (nothing is compiled).

Every build route (Makefile, setup.py, CMake, CI and wheels) builds Coin-OR through this script,
which takes the versions from build/coin_versions.txt and names the repository-local prefix after
a hash of its stamp (versions, compiler, flags, the script itself). The tests check the pin file,
that the stamp and the prefix name follow the variant, the refs, the flags, the compiler and the
build recipe, and which prefixes the script reuses, refuses or rebuilds (with fake prefixes and
stand-in compilers that only report a version). They need the repository's build/ directory and
bash (macOS and Linux) and are skipped elsewhere.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PIN = os.path.join(REPO, "build", "coin_versions.txt")
SCRIPT = os.path.join(REPO, "build", "build_coin_unix.sh")
REF = re.compile(r"^(releases/\d+\.\d+\.\d+|[0-9a-f]{40})$")


def _pins():
    """{first field: remaining fields} of the non-comment lines of the pin file."""
    out = {}
    with open(PIN) as fh:
        for line in fh:
            fields = line.split()
            if fields and not fields[0].startswith("#"):
                out.setdefault(fields[0], fields[1:])
    return out


@unittest.skipUnless(os.path.exists(PIN), "build/coin_versions.txt is not available")
class Pin(unittest.TestCase):
    def test_variants(self):
        pins = _pins()
        self.assertIn("default", pins)
        self.assertIn(pins["default"][0], pins)
        for name in ("release", "master"):
            refs = pins[name]
            self.assertEqual(len(refs), 2, name)
            for ref in refs:
                self.assertRegex(ref, REF)
        self.assertTrue(pins["release"][0].startswith("releases/2."))
        self.assertTrue(pins["release"][1].startswith("releases/1."))


def _fake_compiler(directory, name, version_line):
    """A stand-in compiler that prints `version_line` for any arguments (the script identifies a
    compiler by the version line of `-v`)."""
    path = os.path.join(directory, name)
    with open(path, "w") as fh:
        fh.write("#!/bin/sh\necho '%s' >&2\n" % version_line)
    os.chmod(path, 0o755)
    return path


GCC_LINE = "gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04)"
CLANG_LINE = "Ubuntu clang version 18.1.3 (1ubuntu1)"


class _ScriptTest(unittest.TestCase):
    """Runs the script (or a copy) with the environment of the test process minus the variables
    that select or locate a Coin-OR build."""

    def _run(self, *args, script=SCRIPT, **env):
        full = {k: v for k, v in os.environ.items()
                if k not in ("COIN_PREFIX", "COIN_VARIANT", "COINUTILS_REF", "CLP_REF", "COIN_LTO",
                             "COIN_PGO", "EXTRA_FLAGS", "NATIVE", "COIN_ROOT", "COIN_SRC_DIR", "COINUTILS_SRC",
                             "CLP_SRC", "COIN_OFFLINE", "COIN_REBUILD", "COIN_WORK_DIR", "COIN_VERBOSE")}
        full.update(env)
        return subprocess.run(["bash", script, *args], env=full, capture_output=True, text=True)

    def _out(self, *args, **env):
        p = self._run(*args, **env)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.strip()


@unittest.skipUnless(os.path.exists(SCRIPT) and shutil.which("bash") and sys.platform != "win32",
                     "build/build_coin_unix.sh or bash is not available")
class PrefixSelection(_ScriptTest):
    def test_stamp_holds_the_pinned_refs(self):
        pins = _pins()
        for variant in ("release", "master"):
            stamp = self._out("--print-stamp", COIN_VARIANT=variant)
            self.assertIn(f"CoinUtils={pins[variant][0]}", stamp.splitlines())
            self.assertIn(f"Clp={pins[variant][1]}", stamp.splitlines())
            self.assertIn("-O3", stamp)
        default = self._out("--print-stamp")
        self.assertEqual(default, self._out("--print-stamp", COIN_VARIANT=pins["default"][0]))

    def test_names_follow_variant_tuning_and_flags(self):
        pins = _pins()
        portable = self._out("--print-name", NATIVE="0")
        native = self._out("--print-name", NATIVE="1")
        self.assertRegex(portable, rf"^{pins['default'][0]}-portable-[0-9a-f]{{10}}$")
        self.assertRegex(native, rf"^{pins['default'][0]}-native-[0-9a-f]{{10}}$")
        self.assertRegex(self._out("--print-name", COIN_VARIANT="master"), r"^master-portable-")
        # another flag or another ref gives another key, the same settings the same one
        self.assertNotEqual(portable, self._out("--print-name", EXTRA_FLAGS="-g"))
        self.assertEqual(portable, self._out("--print-name", NATIVE="0"))
        custom = self._out("--print-name", CLP_REF="releases/1.17.10")
        self.assertRegex(custom, r"^custom-portable-")

    def test_prefix_is_under_coin_root_unless_given(self):
        name = self._out("--print-name")
        self.assertEqual(self._out("--print-prefix", COIN_ROOT="/x/y"), f"/x/y/{name}")
        self.assertEqual(self._out("--print-prefix"), os.path.join(REPO, ".coin", name))
        self.assertEqual(self._out("--print-prefix", COIN_PREFIX="/opt/c"), "/opt/c")
        self.assertEqual(self._out("--print-prefix", "/opt/d", COIN_PREFIX="/opt/c"), "/opt/d")

    def test_compiler_identity(self):
        # The stamp names the compiler by its version line; GCC gets -fno-semantic-interposition,
        # and the ThinLTO variant needs clang (the default c++ may be either).
        with tempfile.TemporaryDirectory() as d:
            gcc = _fake_compiler(d, "g++", GCC_LINE)
            clang = _fake_compiler(d, "clang++", CLANG_LINE)
            gcc_stamp = self._out("--print-stamp", CXX=gcc).splitlines()
            self.assertIn("compiler=" + GCC_LINE, gcc_stamp)
            self.assertIn("-fno-semantic-interposition", [f for f in gcc_stamp if f.startswith("flags=")][0])
            clang_stamp = self._out("--print-stamp", CXX=clang).splitlines()
            self.assertIn("compiler=" + CLANG_LINE, clang_stamp)
            self.assertNotEqual(self._out("--print-name", CXX=gcc), self._out("--print-name", CXX=clang))
            self.assertRegex(self._out("--print-name", COIN_LTO="1", CXX=clang), r"-portable-lto-[0-9a-f]{10}$")
            p = self._run("--print-name", COIN_LTO="1", CXX=gcc)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("COIN_LTO=1 needs clang", p.stderr)

    def test_name_follows_the_build_recipe(self):
        # A copy of the script names the same prefix; a changed configure option another one.
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "build"))
            shutil.copy(PIN, os.path.join(d, "build"))
            copy = os.path.join(d, "build", "build_coin_unix.sh")
            with open(SCRIPT) as fh:
                text = fh.read()
            with open(copy, "w") as fh:
                fh.write(text)
            self.assertEqual(self._out("--print-name", script=copy), self._out("--print-name"))
            changed = text.replace("--disable-zlib --disable-bzlib --without-blas", "--without-blas")
            self.assertNotEqual(changed, text)
            with open(copy, "w") as fh:
                fh.write(changed)
            self.assertNotEqual(self._out("--print-name", script=copy), self._out("--print-name"))

    def test_errors(self):
        self.assertNotEqual(self._run("--print-name", COIN_VARIANT="nonexistent").returncode, 0)
        self.assertNotEqual(self._run("--print-name", CLP_REF="bad ref").returncode, 0)
        p = self._run("--print-name", EXTRA_FLAGS="-flto=thin")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("link-time optimization", p.stderr)


@unittest.skipUnless(os.path.exists(SCRIPT) and shutil.which("bash") and sys.platform != "win32",
                     "build/build_coin_unix.sh or bash is not available")
class PrefixReuse(_ScriptTest):
    """What the script does with an existing prefix, checked with fake prefixes (empty archives):
    a prefix with this build's stamp is reused, an installation without a stamp is refused, and an
    unfinished one is rebuilt."""

    @staticmethod
    def _prefix(path, stamp=None, files=("lib/libClp.a", "lib/libCoinUtils.a"), dirs=()):
        for rel in files:
            os.makedirs(os.path.dirname(os.path.join(path, rel)), exist_ok=True)
            open(os.path.join(path, rel), "w").close()
        for rel in dirs:
            os.makedirs(os.path.join(path, rel), exist_ok=True)
        if stamp is not None:
            os.makedirs(os.path.join(path, "share"), exist_ok=True)
            with open(os.path.join(path, "share", "fsddp-coin-stamp"), "w") as fh:
                fh.write(stamp + "\n")
        return path

    def test_matching_stamp_is_reused(self):
        stamp = self._out("--print-stamp")
        with tempfile.TemporaryDirectory() as d:
            given = self._prefix(os.path.join(d, "given"), stamp)
            p = self._run(given)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("already built", p.stdout)
            # the repository-local prefix of these settings, found under COIN_ROOT by its name
            root = os.path.join(d, "root")
            self._prefix(os.path.join(root, self._out("--print-name")), stamp)
            p = self._run(COIN_ROOT=root)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("already built", p.stdout)

    def test_installation_without_stamp_is_refused(self):
        for files, dirs in (((("lib/libClp.a",)), ()), ((), ("include/coin",)), ((), ("include/coin-or",))):
            with self.subTest(files=files, dirs=dirs), tempfile.TemporaryDirectory() as d:
                prefix = self._prefix(os.path.join(d, "opt"), None, files, dirs)
                before = sorted(os.walk(prefix))
                p = self._run(prefix, COIN_ROOT=os.path.join(d, "root"))
                self.assertEqual(p.returncode, 1)
                self.assertIn("did not make", p.stderr)
                self.assertEqual(sorted(os.walk(prefix)), before)        # left untouched

    def test_incomplete_build_is_rebuilt(self):
        # The stamp of an interrupted copy says "incomplete": the script starts a build, which
        # fails here at the source lookup (offline, no sources), before it touches the prefix.
        with tempfile.TemporaryDirectory() as d:
            prefix = self._prefix(os.path.join(d, "coin"), "incomplete")
            p = self._run(prefix, COIN_OFFLINE="1", COIN_ROOT=os.path.join(d, "root"),
                          COIN_WORK_DIR=os.path.join(d, "work"))
            self.assertNotEqual(p.returncode, 0)
            self.assertNotIn("already built", p.stdout)
            self.assertIn("no local source of CoinUtils", p.stderr)
            self.assertTrue(os.path.exists(os.path.join(prefix, "lib", "libClp.a")))
            # a stamp of other settings does not count either
            with open(os.path.join(prefix, "share", "fsddp-coin-stamp"), "w") as fh:
                fh.write(self._out("--print-stamp", EXTRA_FLAGS="-g") + "\n")
            p = self._run(prefix, COIN_OFFLINE="1", COIN_ROOT=os.path.join(d, "root"),
                          COIN_WORK_DIR=os.path.join(d, "work"))
            self.assertIn("no local source of CoinUtils", p.stderr)


if __name__ == "__main__":
    unittest.main()
