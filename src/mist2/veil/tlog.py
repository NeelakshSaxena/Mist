"""RFC 6962 / RFC 9162 Merkle tree hashing, inclusion and consistency proofs.

Leaves are the 32-byte entry hashes of registry entries, in log order.
  leaf hash  = SHA-256(0x00 || entry_hash)
  node hash  = SHA-256(0x01 || left || right)
  empty tree = SHA-256("")
The split point is the largest power of two below n, so a tree of size m is a
prefix of every later tree: that is what makes consistency proofs possible.
"""
from __future__ import annotations

import hashlib
from typing import Sequence


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def leaf_hash(entry: bytes) -> bytes:
    return _h(b"\x00" + entry)


def node_hash(left: bytes, right: bytes) -> bytes:
    return _h(b"\x01" + left + right)


EMPTY_ROOT = _h(b"")


def _k(n: int) -> int:
    """Largest power of two strictly less than n (n >= 2)."""
    k = 1
    while k << 1 < n:
        k <<= 1
    return k


def _mth(lh: Sequence[bytes], lo: int, hi: int) -> bytes:
    n = hi - lo
    if n == 0:
        return EMPTY_ROOT
    if n == 1:
        return lh[lo]
    k = _k(n)
    return node_hash(_mth(lh, lo, lo + k), _mth(lh, lo + k, hi))


def root(leaf_hashes: Sequence[bytes]) -> bytes:
    return _mth(leaf_hashes, 0, len(leaf_hashes))


def _path(m: int, lh: Sequence[bytes], lo: int, hi: int) -> list[bytes]:
    n = hi - lo
    if n <= 1:
        return []
    k = _k(n)
    if m < k:
        return _path(m, lh, lo, lo + k) + [_mth(lh, lo + k, hi)]
    return _path(m - k, lh, lo + k, hi) + [_mth(lh, lo, lo + k)]


def inclusion_proof(index: int, leaf_hashes: Sequence[bytes]) -> list[bytes]:
    if not 0 <= index < len(leaf_hashes):
        raise IndexError("leaf index outside tree")
    return _path(index, leaf_hashes, 0, len(leaf_hashes))


def _subproof(m: int, lh: Sequence[bytes], lo: int, hi: int, b: bool) -> list[bytes]:
    n = hi - lo
    if m == n:
        return [] if b else [_mth(lh, lo, hi)]
    k = _k(n)
    if m <= k:
        return _subproof(m, lh, lo, lo + k, b) + [_mth(lh, lo + k, hi)]
    return _subproof(m - k, lh, lo + k, hi, False) + [_mth(lh, lo, lo + k)]


def consistency_proof(old_size: int, leaf_hashes: Sequence[bytes]) -> list[bytes]:
    n = len(leaf_hashes)
    if not 0 < old_size <= n:
        raise ValueError("need 0 < old_size <= new_size")
    return _subproof(old_size, leaf_hashes, 0, n, True)


def verify_inclusion(leaf: bytes, index: int, tree_size: int, path: Sequence[bytes],
                     root_hash: bytes) -> bool:
    """RFC 9162 section 2.1.3.2. `leaf` is the leaf hash, not the entry hash."""
    if index >= tree_size or index < 0:
        return False
    fn, sn, r = index, tree_size - 1, leaf
    for p in path:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            r = node_hash(p, r)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == root_hash


def verify_consistency(old_size: int, new_size: int, old_root: bytes, new_root: bytes,
                       proof: Sequence[bytes]) -> bool:
    """RFC 9162 section 2.1.4.2."""
    if old_size < 1 or old_size > new_size:
        return False
    if old_size == new_size:
        return len(proof) == 0 and old_root == new_root
    path = list(proof)
    if old_size & (old_size - 1) == 0:          # exact power of two
        path = [old_root] + path
    if not path:
        return False
    fn, sn = old_size - 1, new_size - 1
    while fn & 1:
        fn >>= 1
        sn >>= 1
    fr = sr = path[0]
    for c in path[1:]:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            fr = node_hash(c, fr)
            sr = node_hash(c, sr)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            sr = node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    return fr == old_root and sr == new_root and sn == 0
