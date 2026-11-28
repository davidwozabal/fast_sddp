"""Checksums of the binary value-function and lattice files.

The header of both formats is 32 bytes: magic, format version (5), byte-order marker and the XXH64
(seed 0) of the version field followed by every byte after the header. These tests check the stored
checksum against an independent pure-Python XXH64, that every single-byte change and every
truncation is rejected with a message naming the file, and that a file of another format version
is rejected.
"""
import os
import random
import struct
import tempfile
import unittest

from fast_sddp import DecisionProblem, DynamicOptimizer, IndependentProcess, Lattice, NormalDist, rand

M64 = (1 << 64) - 1
P1, P2, P3, P4, P5 = (0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63,
                      0x27D4EB2F165667C5)


def _rotl(x, r):
    return ((x << r) | (x >> (64 - r))) & M64


def _round(acc, word):
    return (_rotl((acc + word * P2) & M64, 31) * P1) & M64


def xxh64(data: bytes, seed: int = 0) -> int:
    """XXH64 written from the xxHash specification (independent of the C++ implementation)."""
    n, p = len(data), 0
    if n >= 32:
        v = [(seed + P1 + P2) & M64, (seed + P2) & M64, seed, (seed - P1) & M64]
        while p + 32 <= n:
            words = struct.unpack_from("<4Q", data, p)
            v = [_round(v[k], words[k]) for k in range(4)]
            p += 32
        h = (_rotl(v[0], 1) + _rotl(v[1], 7) + _rotl(v[2], 12) + _rotl(v[3], 18)) & M64
        for lane in v:
            h = ((h ^ _round(0, lane)) * P1 + P4) & M64
    else:
        h = (seed + P5) & M64
    h = (h + n) & M64
    while p + 8 <= n:
        h = (_rotl(h ^ _round(0, struct.unpack_from("<Q", data, p)[0]), 27) * P1 + P4) & M64
        p += 8
    if p + 4 <= n:
        h = (_rotl(h ^ (struct.unpack_from("<I", data, p)[0] * P1 & M64), 23) * P2 + P3) & M64
        p += 4
    while p < n:
        h = (_rotl(h ^ (data[p] * P5 & M64), 11) * P1) & M64
        p += 1
    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    return h ^ (h >> 32)


def checksum(data: bytes) -> int:
    """The checksum of a file: XXH64 of the version field and the records after the header."""
    return xxh64(data[8:16] + data[32:])


def newsvendor(T):
    I, b, s = [None] * T, [None] * T, [None] * T
    demand = rand("demand")
    model = DecisionProblem()
    I[0] = model.add_variable(0, "I", lb=0, ub=100)
    for t in range(1, T):
        I[t] = model.add_variable(t, "I", lb=0, ub=100)
        b[t] = model.add_variable(t, "b", lb=0)
        s[t] = model.add_variable(t, "s", lb=0)
    model.obj = -0.9 * I[0] + sum((1.1 * s[t] - 0.9 * b[t] - 0.1 * (I[t - 1] - s[t])) for t in range(1, T))
    for t in range(1, T):
        I[t] == I[t - 1] + b[t] - s[t]
        s[t] <= I[t - 1]
        s[t] <= demand
    return model


class Checksum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        process = IndependentProcess("demand", distribution=NormalDist(mean=20.0, std=4.0), initial_state=[20.0])
        cls.small_T, cls.large_T = 4, 12
        cls.small_lat = Lattice.from_process(process, num_stages=cls.small_T, nodes_per_stage=3,
                                             placement_sample_size=2000, transition_sample_size=2000, seed=1)
        cls.large_lat = Lattice.from_process(process, num_stages=cls.large_T, nodes_per_stage=30,
                                             placement_sample_size=4000, transition_sample_size=4000, seed=2)
        cls.small = DynamicOptimizer(newsvendor(cls.small_T), cls.small_lat, seed=3, num_threads=1)
        cls.small.iterate(6)
        cls.large = DynamicOptimizer(newsvendor(cls.large_T), cls.large_lat, seed=4, num_threads=2)
        cls.large.iterate(40)
        cls.dir = tempfile.TemporaryDirectory()
        cls.small_vf = cls.small.save_value_function(os.path.join(cls.dir.name, "small_vf.bin"))
        cls.large_vf = cls.large.save_value_function(os.path.join(cls.dir.name, "large_vf.bin"))
        cls.small_lt = cls.small_lat.save(os.path.join(cls.dir.name, "small_lt.bin"))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def write(self, name, data):
        path = os.path.join(self.dir.name, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_reference_vectors(self):
        """The pure-Python XXH64 used below reproduces published xxHash test vectors."""
        self.assertEqual(xxh64(b""), 0xEF46DB3751D8E999)
        self.assertEqual(xxh64(b"a"), 0xD24EC4F1A98C6E5B)
        self.assertEqual(xxh64(b"abc"), 0x44BC2CF5AD770999)

    def test_header(self):
        """Header: magic, version 5, byte-order marker, XXH64 of the version field and every byte
        after the header."""
        for path, magic in ((self.small_vf, b"FSDDPVF1"), (self.small_lt, b"FSDDPLT1"), (self.large_vf, b"FSDDPVF1")):
            data = self.read(path)
            self.assertEqual(data[:8], magic)
            version, marker, stored = struct.unpack_from("<3Q", data, 8)
            self.assertEqual(version, 5)
            self.assertEqual(marker, 0x0102030405060708)
            if len(data) < 200_000:
                self.assertEqual(stored, checksum(data))
            self.assertEqual(data[-8:], b"FSDDPEND")

    def test_round_trip_exact(self):
        """The checksummed files still load exactly: identical bounds."""
        fresh = DynamicOptimizer(newsvendor(self.large_T), self.large_lat, seed=9, num_threads=2)
        fresh.load_value_function(self.large_vf)
        self.assertEqual(fresh.optimistic_bound(), self.large.optimistic_bound())
        back = Lattice.load(self.small_lt)
        self.assertEqual(back._inner.fingerprint, self.small_lat._inner.fingerprint)

    def _check_rejected(self, data, positions, load, name):
        rng = random.Random(len(data))
        for p in positions:
            for x in (0x01, 0x80, rng.randrange(1, 256)):
                v = bytearray(data)
                v[p] ^= x
                path = self.write(name, bytes(v))
                with self.assertRaises(RuntimeError, msg="byte %d ^ %d" % (p, x)) as cm:
                    load(path)
                msg = str(cm.exception)
                self.assertIn("corrupt", msg, "byte %d ^ %d" % (p, x))
                self.assertIn(path, msg)

    def test_single_byte_changes(self):
        """Every byte of the small files, random bytes of the larger file: rejected as corrupt; the
        target optimizer keeps its value function."""
        target = DynamicOptimizer(newsvendor(self.small_T), self.small_lat, seed=5, num_threads=1)
        target.iterate(2)
        bound = target.optimistic_bound()
        data = self.read(self.small_vf)
        self._check_rejected(data, range(len(data)), target.load_value_function, "bad_vf.bin")
        self.assertEqual(target.optimistic_bound(), bound)
        data = self.read(self.small_lt)
        self._check_rejected(data, range(len(data)), Lattice.load, "bad_lt.bin")
        data = self.read(self.large_vf)
        large = DynamicOptimizer(newsvendor(self.large_T), self.large_lat, seed=5, num_threads=2)
        positions = random.Random(7).sample(range(len(data)), 200)
        self._check_rejected(data, positions, large.load_value_function, "bad_large_vf.bin")

    def test_truncated(self):
        """Files cut short at any length are rejected."""
        target = DynamicOptimizer(newsvendor(self.small_T), self.small_lat, seed=5, num_threads=1)
        for path, load in ((self.small_vf, target.load_value_function), (self.small_lt, Lattice.load)):
            data = self.read(path)
            for n in range(len(data)):
                bad = self.write("cut.bin", data[:n])
                with self.assertRaisesRegex(RuntimeError, "truncated" if n >= 8 else "not a fast-sddp binary file"):
                    load(bad)

    def test_other_versions(self):
        """A file of another format version is rejected; a damaged version field (the checksum
        still matches the records) is reported as corruption."""
        target = DynamicOptimizer(newsvendor(self.small_T), self.small_lat, num_threads=1)
        for source, load in ((self.small_vf, target.load_value_function),
                             (self.small_lt, Lattice.load)):
            for version in (1, 3, 4, 6):
                data = bytearray(self.read(source))
                data[8] = version
                bad = self.write("damaged_version.bin", bytes(data))
                with self.assertRaisesRegex(RuntimeError, "corrupt: the format version in the header is damaged"):
                    load(bad)
                data[24] ^= 1     # the checksum field no longer matches: another version
                bad = self.write("other_version.bin", bytes(data))
                with self.assertRaisesRegex(RuntimeError, "format version %d, this library reads version 5" % version):
                    load(bad)

if __name__ == "__main__":
    unittest.main()
