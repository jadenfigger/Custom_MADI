"""RNG: splitmix64-seeded xoshiro256** in pure uint64 ops (identical on CPU and CUDA targets).

Per-walker state: st (4,) uint64, spare float64, has_spare int64.  Every walk step in modes
"cell"/"free" consumes exactly 3 normals through `normal3` (Box-Muller with the spare cached), i.e.
alternately 4 and 2 uniform draws, independent of geometry or rejections.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_K2 = np.uint64(0xD6E8FEB86659FD93)
_K3 = np.uint64(0xA0761D6478BD642F)
_FIVE = np.uint64(5)
_NINE = np.uint64(9)
_INV53 = 1.0 / 9007199254740992.0
_TWO_PI = 2.0 * math.pi
_MASK64 = (1 << 64) - 1


@njit
def splitmix64(x):
    """One splitmix64 step: returns (new_state, output)."""
    x = x + _GOLD
    z = x
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    z = z ^ (z >> np.uint64(31))
    return x, z


@njit
def seed_state(st, seed, batch, wid):
    """Fill st (4,) uint64 from (seed, batch, walker) by splitmix64 hashing."""
    s = np.uint64(seed)
    s, z = splitmix64(s)
    s = z ^ (np.uint64(batch + 1) * _K2)
    s, z = splitmix64(s)
    s = z ^ (np.uint64(wid + 1) * _K3)
    s, z = splitmix64(s)
    x = z
    for i in range(4):
        x, z = splitmix64(x)
        st[i] = z
    if st[0] == np.uint64(0) and st[1] == np.uint64(0) and st[2] == np.uint64(0) and st[3] == np.uint64(0):
        st[0] = _GOLD


@njit
def next_u64(st):
    """xoshiro256** step."""
    s0 = st[0]
    s1 = st[1]
    s2 = st[2]
    s3 = st[3]
    r = s1 * _FIVE
    r = (r << np.uint64(7)) | (r >> np.uint64(57))
    r = r * _NINE
    t = s1 << np.uint64(17)
    s2 = s2 ^ s0
    s3 = s3 ^ s1
    s1 = s1 ^ s2
    s0 = s0 ^ s3
    s2 = s2 ^ t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    st[0] = s0
    st[1] = s1
    st[2] = s2
    st[3] = s3
    return r


@njit
def uniform53(st):
    """Uniform in [0, 1) with 53 random bits."""
    return np.float64(next_u64(st) >> np.uint64(11)) * _INV53


@njit
def _box_muller(st):
    u1 = (np.float64(next_u64(st) >> np.uint64(11)) + 1.0) * _INV53  # (0, 1]
    u2 = np.float64(next_u64(st) >> np.uint64(11)) * _INV53
    r = math.sqrt(-2.0 * math.log(u1))
    th = _TWO_PI * u2
    return r * math.cos(th), r * math.sin(th)


@njit
def normal3(st, spare, has_spare, w):
    """Three standard normals; spare[w] / has_spare[w] hold the cached fourth-of-two-pairs normal."""
    a, b = _box_muller(st)
    if has_spare[w] != 0:
        has_spare[w] = 0
        return a, b, spare[w]
    c, d = _box_muller(st)
    spare[w] = d
    has_spare[w] = 1
    return a, b, c


@njit
def _init_states(st, spare, has_spare, seed, batch):
    for w in range(st.shape[0]):
        seed_state(st[w], seed, batch, w)
        spare[w] = 0.0
        has_spare[w] = 0


def init_states(n, seed, batch):
    """Host helper: returns (st (n,4) uint64, spare (n,) f8, has_spare (n,) i8)."""
    st = np.zeros((n, 4), dtype=np.uint64)
    spare = np.zeros(n, dtype=np.float64)
    has_spare = np.zeros(n, dtype=np.int64)
    _init_states(st, spare, has_spare, np.int64(int(seed) & _MASK64 & 0x7FFFFFFFFFFFFFFF), np.int64(batch))
    return st, spare, has_spare
