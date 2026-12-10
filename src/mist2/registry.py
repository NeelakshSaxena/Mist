"""
mist2.registry - signed, hash-chained ownership registry.

What the cryptography buys you
------------------------------
* Ed25519 signature      : the record was created by the holder of owner_pub.
* SHA-256 of the bytes   : binds the record to the exact published file.
* Hash chain             : entry_hash = SHA256(prev_hash || canonical(record)).
                           Editing or deleting any past record breaks every
                           later hash -> tamper-evident history.
* Merkle root            : one 32-byte value summarising the whole log.
                           Publish it to an external timestamp service
                           (OpenTimestamps -> Bitcoin, RFC 3161 TSA, or any
                           public chain) to prove "this log existed at time T".
                           You do NOT need to put images or records on a
                           blockchain; anchoring one root per day is enough.

What it does NOT do: a hash chain cannot *find* images on the web - that is the
job of the perceptual fingerprint (fingerprint.py) + watermark (watermark.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature

from . import align, fingerprint as FP
from . import watermark as W

GENESIS = b"\x00" * 32


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def generate_owner_keys():
    priv = Ed25519PrivateKey.generate()
    return priv, priv.public_key()


def pub_hex(pub: Ed25519PublicKey) -> str:
    return pub.public_bytes(serialization.Encoding.Raw,
                            serialization.PublicFormat.Raw).hex()


def priv_to_bytes(priv: Ed25519PrivateKey) -> bytes:
    return priv.private_bytes(serialization.Encoding.Raw,
                              serialization.PrivateFormat.Raw,
                              serialization.NoEncryption())


def priv_from_bytes(b: bytes) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(b)


@dataclass
class Record:
    body: dict            # signed fields
    signature: str        # hex
    prev_hash: str        # hex
    entry_hash: str       # hex

    @property
    def image_id(self) -> int:
        return self.body["image_id"]


class Registry:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS log(
              seq INTEGER PRIMARY KEY AUTOINCREMENT,
              image_id INTEGER UNIQUE NOT NULL,
              body TEXT NOT NULL, signature TEXT NOT NULL,
              prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL,
              phash BLOB NOT NULL, reference BLOB);
            CREATE TABLE IF NOT EXISTS views(image_id INTEGER NOT NULL, phash BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS views_id ON views(image_id);
        """)
        self.index = FP.HashIndex()
        for image_id, ph in self.db.execute("SELECT image_id, phash FROM views"):
            self.index.add(image_id, ph)

    # ── writing ────────────────────────────────────────────────────────────
    def _tip(self) -> bytes:
        row = self.db.execute("SELECT entry_hash FROM log ORDER BY seq DESC LIMIT 1").fetchone()
        return bytes.fromhex(row[0]) if row else GENESIS

    def new_image_id(self) -> int:
        while True:
            i = int.from_bytes(os.urandom(W.ID_BYTES), "big")
            if not self.db.execute("SELECT 1 FROM log WHERE image_id=?", (i,)).fetchone():
                return i

    def register(self, published_bgr: np.ndarray, published_bytes: bytes,
                 owner_priv: Ed25519PrivateKey, image_id: int,
                 original_bytes: bytes | None = None, note: str = "",
                 extra: dict | None = None) -> Record:
        """Register the image *as published* (i.e. after cloak + watermark).

        `extra` adds signed fields to the record body, e.g. lineage
        (`derived_from`, `model`) - see lineage.py.  Records without it are
        byte-for-byte the same as before.
        """
        ph = FP.phash256(published_bgr)
        body = {
            "v": 1,
            "image_id": image_id,
            "owner_pub": pub_hex(owner_priv.public_key()),
            "created_at": int(time.time()),
            "sha256_published": hashlib.sha256(published_bytes).hexdigest(),
            "sha256_original": hashlib.sha256(original_bytes).hexdigest() if original_bytes else None,
            "phash256": ph.hex(),
            "note": note,
        }
        if extra:
            clash = set(extra) & set(body)
            if clash:
                raise ValueError(f"extra fields clash with record fields: {sorted(clash)}")
            body.update(extra)
        sig = owner_priv.sign(_canon(body)).hex()
        prev = self._tip()
        entry = hashlib.sha256(prev + _canon(body) + bytes.fromhex(sig)).digest()
        ref = _png_bytes(align.reference_thumbnail(published_bgr))
        self.db.execute(
            "INSERT INTO log(image_id,body,signature,prev_hash,entry_hash,phash,reference)"
            " VALUES(?,?,?,?,?,?,?)",
            (image_id, json.dumps(body, sort_keys=True), sig, prev.hex(), entry.hex(), ph, ref))
        for vh in FP.multi_view_hashes(published_bgr):
            self.db.execute("INSERT INTO views(image_id,phash) VALUES(?,?)", (image_id, vh))
            self.index.add(image_id, vh)
        self.db.commit()
        return Record(body, sig, prev.hex(), entry.hex())

    # ── reading ────────────────────────────────────────────────────────────
    def get(self, image_id: int) -> Record | None:
        r = self.db.execute("SELECT body,signature,prev_hash,entry_hash FROM log WHERE image_id=?",
                            (image_id,)).fetchone()
        return Record(json.loads(r[0]), r[1], r[2], r[3]) if r else None

    def lineage(self, image_id: int, max_depth: int = 32) -> list[Record]:
        """Follow `derived_from` links: [this record, its source, ..., the root]."""
        out, seen, cur = [], set(), image_id
        while cur is not None and cur not in seen and len(out) < max_depth:
            rec = self.get(cur)
            if rec is None:
                break
            out.append(rec)
            seen.add(cur)
            cur = rec.body.get("derived_from")
        return out

    def reference(self, image_id: int) -> np.ndarray | None:
        import cv2
        r = self.db.execute("SELECT reference FROM log WHERE image_id=?", (image_id,)).fetchone()
        return cv2.imdecode(np.frombuffer(r[0], np.uint8), 1) if r and r[0] else None

    def search(self, img_bgr: np.ndarray, max_dist: int = 64, dihedral: bool = True):
        """Fingerprint lookup -> [(Record, hamming_distance)]."""
        variants = FP.dihedral_variants(img_bgr) if dihedral else [img_bgr]
        best: dict[int, int] = {}
        for v in variants:
            for iid, d in self.index.search(FP.phash256(v), max_dist):
                best[iid] = min(d, best.get(iid, 999))
        return [(self.get(i), d) for i, d in sorted(best.items(), key=lambda t: t[1])]

    # ── integrity ──────────────────────────────────────────────────────────
    @staticmethod
    def verify_signature(rec: Record) -> bool:
        try:
            pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(rec.body["owner_pub"]))
            pub.verify(bytes.fromhex(rec.signature), _canon(rec.body))
            return True
        except (InvalidSignature, ValueError):
            return False

    def verify_chain(self) -> tuple[bool, int | None]:
        """Re-derive every hash and signature.  Returns (ok, first_bad_seq)."""
        prev = GENESIS
        for seq, body, sig, ph, eh in self.db.execute(
                "SELECT seq,body,signature,prev_hash,entry_hash FROM log ORDER BY seq"):
            b = json.loads(body)
            rec = Record(b, sig, ph, eh)
            calc = hashlib.sha256(prev + _canon(b) + bytes.fromhex(sig)).digest()
            if ph != prev.hex() or eh != calc.hex() or not self.verify_signature(rec):
                return False, seq
            prev = calc
        return True, None

    def merkle_root(self) -> str:
        """Merkle root of all entry hashes - the value to timestamp externally."""
        level = [bytes.fromhex(r[0]) for r in
                 self.db.execute("SELECT entry_hash FROM log ORDER BY seq")]
        if not level:
            return GENESIS.hex()
        while len(level) > 1:
            if len(level) % 2:
                level.append(level[-1])
            level = [hashlib.sha256(level[i] + level[i + 1]).digest()
                     for i in range(0, len(level), 2)]
        return level[0].hex()

    def anchor_statement(self) -> dict:
        n = self.db.execute("SELECT COUNT(*) FROM log").fetchone()[0]
        return {"entries": n, "merkle_root": self.merkle_root(),
                "generated_at": int(time.time()),
                "how_to_anchor": "submit merkle_root to OpenTimestamps / an RFC 3161 TSA"}


def _png_bytes(img) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return bytes(buf)
