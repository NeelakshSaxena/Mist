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

Version 2 additions (mist2.veil, research branch)
-------------------------------------------------
* Hybrid keys       : records signed with Ed25519 AND ML-DSA-65 (pass a
                      veil.keys.HybridPrivateKey as owner_priv). v1 records are
                      untouched and still verify exactly as before.
* Key log           : key_add / key_rotate / key_revoke events, hash-chained.
* Transparency tree : every log and key-log entry is a leaf of an RFC 6962
                      Merkle tree (`tlog`), in the order it was written; old v1
                      registries are backfilled in their original order.
                      Gives inclusion and consistency proofs.
* Checkpoints       : signed (tree size, root) statements, which can be
                      timestamped (veil.anchor) and exported with a proof
                      (veil.manifest) that anyone can check offline.
`merkle_root()` is the old v1 value and is kept unchanged for compatibility.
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
from .veil import jcs, tlog as T
from .veil.keys import HybridPrivateKey, HybridPublicKey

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
            CREATE TABLE IF NOT EXISTS keylog(
              seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
              key_id TEXT NOT NULL, body TEXT NOT NULL, signature TEXT NOT NULL,
              prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tlog(
              idx INTEGER PRIMARY KEY, source TEXT NOT NULL, source_seq INTEGER NOT NULL,
              entry_hash TEXT NOT NULL, UNIQUE(source, source_seq));
            CREATE TABLE IF NOT EXISTS checkpoints(
              tree_size INTEGER NOT NULL, root TEXT NOT NULL, body TEXT NOT NULL,
              signature TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS anchors(
              checkpoint_root TEXT NOT NULL, tree_size INTEGER NOT NULL, kind TEXT NOT NULL,
              token BLOB NOT NULL, created_at INTEGER NOT NULL);
        """)
        self._tlog_sync()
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
        hybrid = isinstance(owner_priv, HybridPrivateKey)
        if hybrid:
            st = self.key_states().get(owner_priv.key_id)
            if st is None or st["limit_idx"] is not None:
                raise ValueError("hybrid key is not an active key in this registry; "
                                 "call add_key() first")
        body = {
            "v": 2 if hybrid else 1,
            "image_id": image_id,
            "owner_pub": (owner_priv.public.owner_pub if hybrid
                          else pub_hex(owner_priv.public_key())),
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
        if hybrid:
            body["key_id"] = owner_priv.key_id
            sig = jcs.canonicalize(owner_priv.sign("record", jcs.canonicalize(body))).decode()
        else:
            sig = owner_priv.sign(_canon(body)).hex()
        prev = self._tip()
        entry = _entry_hash(prev, body, sig)
        ref = _png_bytes(align.reference_thumbnail(published_bgr))
        self.db.execute(
            "INSERT INTO log(image_id,body,signature,prev_hash,entry_hash,phash,reference)"
            " VALUES(?,?,?,?,?,?,?)",
            (image_id, json.dumps(body, sort_keys=True), sig, prev.hex(), entry.hex(), ph, ref))
        for vh in FP.multi_view_hashes(published_bgr):
            self.db.execute("INSERT INTO views(image_id,phash) VALUES(?,?)", (image_id, vh))
            self.index.add(image_id, vh)
        seq = self.db.execute("SELECT seq FROM log WHERE image_id=?", (image_id,)).fetchone()[0]
        self._tlog_append("log", seq, entry.hex())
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

    def binding_distance(self, image_id: int, img_bgr: np.ndarray) -> int | None:
        """Smallest pHash distance (of 256 bits) between this image, in any of its 8
        flips/rotations, and the registered image's stored views (full frame, crops,
        small rotations).  None when the record has no stored views."""
        views = [bytes(r[0]) for r in self.db.execute(
            "SELECT phash FROM views WHERE image_id=?", (image_id,))]
        row = self.db.execute("SELECT phash FROM log WHERE image_id=?", (image_id,)).fetchone()
        if row:
            views.append(bytes(row[0]))
        if not views:
            return None
        qs = [FP.phash256(v) for v in FP.dihedral_variants(img_bgr)]
        return min(FP.hamming(q, v) for q in qs for v in views)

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
        """v1 records only (Ed25519 key inside the record). For any record,
        prefer the instance method verify_record(), which also handles v2."""
        if rec.body.get("v") != 1:
            return False
        try:
            pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(rec.body["owner_pub"]))
            pub.verify(bytes.fromhex(rec.signature), _canon(rec.body))
            return True
        except (InvalidSignature, ValueError):
            return False

    def verify_record(self, rec: Record, states: dict | None = None) -> bool:
        """Signature check for v1 or v2 records. v2 also needs the signing key
        to have been active at the record's position in the tree."""
        v = rec.body.get("v")
        if v == 1:
            return self.verify_signature(rec)
        if v != 2:
            return False
        states = self.key_states() if states is None else states
        st = states.get(rec.body.get("key_id"))
        if st is None or st["public"].owner_pub != rec.body.get("owner_pub"):
            return False
        try:
            sigs = json.loads(rec.signature)
        except ValueError:
            return False
        if not st["public"].verify("record", jcs.canonicalize(rec.body), sigs):
            return False
        idx = self._tlog_index_of_hash(rec.entry_hash)
        return idx is not None and _key_valid_at(st, idx)

    def verify_chain(self) -> tuple[bool, int | None]:
        """Re-derive every hash and signature.  Returns (ok, first_bad_seq)."""
        prev = GENESIS
        states = self.key_states()
        for seq, body, sig, ph, eh in self.db.execute(
                "SELECT seq,body,signature,prev_hash,entry_hash FROM log ORDER BY seq"):
            b = json.loads(body)
            rec = Record(b, sig, ph, eh)
            try:
                calc = _entry_hash(prev, b, sig)
            except (ValueError, TypeError):
                return False, seq
            if ph != prev.hex() or eh != calc.hex() or not self.verify_record(rec, states):
                return False, seq
            prev = calc
        return True, None

    # ── v2: keys ───────────────────────────────────────────────────────────
    def _key_tip(self) -> bytes:
        row = self.db.execute("SELECT entry_hash FROM keylog ORDER BY seq DESC LIMIT 1").fetchone()
        return bytes.fromhex(row[0]) if row else GENESIS

    def _key_event(self, kind: str, key_id: str, body: dict, sig_obj: dict) -> None:
        prev = self._key_tip()
        sig = jcs.canonicalize(sig_obj).decode()
        entry = _entry_hash(prev, body, sig)
        cur = self.db.execute(
            "INSERT INTO keylog(kind,key_id,body,signature,prev_hash,entry_hash) VALUES(?,?,?,?,?,?)",
            (kind, key_id, json.dumps(body, sort_keys=True), sig, prev.hex(), entry.hex()))
        self._tlog_append("keylog", cur.lastrowid, entry.hex())
        self.db.commit()

    def add_key(self, key: HybridPrivateKey) -> str:
        """Introduce a hybrid key (self-signed: proves possession). Which keys
        a verifier trusts is its own decision, by key_id."""
        if key.key_id in self.key_states():
            raise ValueError("key already in this registry")
        body = {"v": 2, "kind": "key_add", "key_id": key.key_id,
                "public": key.public.to_json(), "created_at": int(time.time())}
        self._key_event("key_add", key.key_id, body,
                        key.sign("key_add", jcs.canonicalize(body)))
        return key.key_id

    def rotate_key(self, old: HybridPrivateKey, new: HybridPrivateKey) -> None:
        """Retire `old` and introduce `new`; both keys sign. Records signed by
        `old` after this point in the tree are rejected."""
        st = self.key_states()
        if old.key_id not in st or st[old.key_id]["limit_idx"] is not None:
            raise ValueError("old key is not active")
        if new.key_id in st:
            raise ValueError("new key already in this registry")
        body = {"v": 2, "kind": "key_rotate", "old_key_id": old.key_id,
                "key_id": new.key_id, "public": new.public.to_json(),
                "created_at": int(time.time())}
        m = jcs.canonicalize(body)
        self._key_event("key_rotate", new.key_id, body,
                        {"old": old.sign("key_rotate", m), "new": new.sign("key_rotate", m)})

    def revoke_key(self, key_id: str, signer: HybridPrivateKey, reason: str = "",
                   compromised_from_idx: int | None = None) -> None:
        """Revoke `key_id`. Signed by that key or by the key it was rotated
        into. With compromised_from_idx, records it signed from that tree
        index on are rejected too (use it after a key leak)."""
        st = self.key_states()
        if key_id not in st:
            raise ValueError("unknown key")
        if signer.key_id not in (key_id, st[key_id]["successor"]):
            raise ValueError("revocation must be signed by the key or its successor")
        body = {"v": 2, "kind": "key_revoke", "key_id": key_id, "reason": reason,
                "compromised_from_idx": compromised_from_idx, "created_at": int(time.time())}
        self._key_event("key_revoke", key_id, body,
                        {"by": signer.key_id,
                         "sigs": signer.sign("key_revoke", jcs.canonicalize(body))})

    def key_states(self) -> dict:
        """key_id -> {public, added_idx, limit_idx, successor, revoked}.
        A key may sign records at tree index i when added_idx < i and
        (limit_idx is None or i < limit_idx)."""
        out: dict[str, dict] = {}
        for seq, kind, body in self.db.execute(
                "SELECT seq,kind,body FROM keylog ORDER BY seq"):
            b = json.loads(body)
            idx = self._tlog_index("keylog", seq)
            if kind in ("key_add", "key_rotate"):
                out[b["key_id"]] = {"public": HybridPublicKey.from_json(b["public"]),
                                    "added_idx": idx, "limit_idx": None,
                                    "successor": None, "revoked": False}
            if kind == "key_rotate" and b["old_key_id"] in out:
                o = out[b["old_key_id"]]
                o["successor"] = b["key_id"]
                o["limit_idx"] = _min(o["limit_idx"], idx)
            if kind == "key_revoke" and b["key_id"] in out:
                o = out[b["key_id"]]
                o["revoked"] = True
                o["limit_idx"] = _min(o["limit_idx"], idx, b.get("compromised_from_idx"))
        return out

    def verify_keylog(self) -> tuple[bool, int | None]:
        prev, seen = GENESIS, {}
        for seq, kind, key_id, body, sig, ph, eh in self.db.execute(
                "SELECT seq,kind,key_id,body,signature,prev_hash,entry_hash FROM keylog ORDER BY seq"):
            b = json.loads(body)
            try:
                calc = _entry_hash(prev, b, sig)
                s = json.loads(sig)
                m = jcs.canonicalize(b)
                ok = ph == prev.hex() and eh == calc.hex() and b.get("kind") == kind \
                    and b.get("key_id") == key_id
                if ok and kind == "key_add":
                    pub = HybridPublicKey.from_json(b["public"])
                    ok = pub.key_id == key_id and key_id not in seen \
                        and pub.verify("key_add", m, s)
                    seen[key_id] = pub
                elif ok and kind == "key_rotate":
                    pub = HybridPublicKey.from_json(b["public"])
                    old = seen.get(b["old_key_id"])
                    ok = old is not None and pub.key_id == key_id and key_id not in seen \
                        and old.verify("key_rotate", m, s["old"]) \
                        and pub.verify("key_rotate", m, s["new"])
                    seen[key_id] = pub
                elif ok and kind == "key_revoke":
                    signer = seen.get(s["by"])
                    ok = key_id in seen and signer is not None \
                        and signer.verify("key_revoke", m, s["sigs"])
                elif ok:
                    ok = False
            except (KeyError, ValueError, TypeError):
                ok = False
            if not ok:
                return False, seq
            prev = calc
        return True, None

    # ── v2: transparency tree ──────────────────────────────────────────────
    def _tlog_append(self, source: str, seq: int, entry_hex: str) -> int:
        idx = self.db.execute("SELECT COUNT(*) FROM tlog").fetchone()[0]
        self.db.execute("INSERT INTO tlog(idx,source,source_seq,entry_hash) VALUES(?,?,?,?)",
                        (idx, source, seq, entry_hex))
        return idx

    def _tlog_sync(self) -> None:
        """Backfill entries written by code that predates the tree (v1
        registries), in their original order. Append-only: never reorders."""
        for src in ("log", "keylog"):
            for seq, eh in self.db.execute(
                    f"SELECT seq, entry_hash FROM {src} WHERE seq NOT IN "
                    f"(SELECT source_seq FROM tlog WHERE source=?) ORDER BY seq", (src,)).fetchall():
                self._tlog_append(src, seq, eh)
        self.db.commit()

    def _tlog_index(self, source: str, seq: int) -> int | None:
        r = self.db.execute("SELECT idx FROM tlog WHERE source=? AND source_seq=?",
                            (source, seq)).fetchone()
        return r[0] if r else None

    def _tlog_index_of_hash(self, entry_hex: str) -> int | None:
        r = self.db.execute("SELECT idx FROM tlog WHERE entry_hash=?", (entry_hex,)).fetchone()
        return r[0] if r else None

    def tree_size(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM tlog").fetchone()[0]

    def _leaves(self, size: int | None = None) -> list[bytes]:
        rows = self.db.execute("SELECT entry_hash FROM tlog ORDER BY idx").fetchall()
        rows = rows if size is None else rows[:size]
        if size is not None and len(rows) < size:
            raise ValueError("tree is smaller than requested size")
        return [T.leaf_hash(bytes.fromhex(r[0])) for r in rows]

    def tlog_root(self, size: int | None = None) -> str:
        return T.root(self._leaves(size)).hex()

    def inclusion_proof(self, image_id: int, tree_size: int | None = None) -> dict:
        rec = self.get(image_id)
        if rec is None:
            raise KeyError(image_id)
        idx = self._tlog_index_of_hash(rec.entry_hash)
        leaves = self._leaves(tree_size)
        if idx is None or idx >= len(leaves):
            raise ValueError("record is not in a tree of that size")
        return {"leaf_index": idx, "tree_size": len(leaves), "entry_hash": rec.entry_hash,
                "path": [p.hex() for p in T.inclusion_proof(idx, leaves)]}

    def consistency_proof(self, old_size: int, new_size: int | None = None) -> list[str]:
        return [p.hex() for p in T.consistency_proof(old_size, self._leaves(new_size))]

    def verify_tlog(self) -> tuple[bool, int | None]:
        """Every tree leaf must match the entry it points at, in order, and
        every entry must be in the tree exactly once."""
        n = 0
        for idx, src, seq, eh in self.db.execute(
                "SELECT idx,source,source_seq,entry_hash FROM tlog ORDER BY idx"):
            if idx != n or src not in ("log", "keylog"):
                return False, idx
            r = self.db.execute(f"SELECT entry_hash FROM {src} WHERE seq=?", (seq,)).fetchone()
            if r is None or r[0] != eh:
                return False, idx
            n += 1
        total = sum(self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("log", "keylog"))
        return (True, None) if total == n else (False, n)

    def verify_all(self) -> dict:
        ok_l, bad_l = self.verify_chain()
        ok_k, bad_k = self.verify_keylog()
        ok_t, bad_t = self.verify_tlog()
        return {"ok": ok_l and ok_k and ok_t, "log_ok": ok_l, "first_bad_seq": bad_l,
                "keylog_ok": ok_k, "first_bad_key_seq": bad_k,
                "tlog_ok": ok_t, "first_bad_leaf": bad_t}

    # ── v2: checkpoints and anchors ────────────────────────────────────────
    def checkpoint(self, signer: HybridPrivateKey) -> dict:
        """Signed statement of (tree size, root) plus the key limits in force."""
        st = self.key_states()
        s = st.get(signer.key_id)
        n = self.tree_size()
        if s is None or not _key_valid_at(s, n):
            raise ValueError("checkpoint signer is not an active key in this registry")
        body = {"v": 2, "kind": "checkpoint", "origin": "mist", "tree_size": n,
                "root": self.tlog_root(), "key_id": signer.key_id,
                "created_at": int(time.time()),
                "key_limits": sorted(({"key_id": k, "limit_idx": v["limit_idx"]}
                                      for k, v in st.items() if v["limit_idx"] is not None),
                                     key=lambda d: d["key_id"])}
        sigs = signer.sign("checkpoint", jcs.canonicalize(body))
        self.db.execute("INSERT INTO checkpoints(tree_size,root,body,signature) VALUES(?,?,?,?)",
                        (n, body["root"], json.dumps(body, sort_keys=True),
                         jcs.canonicalize(sigs).decode()))
        self.db.commit()
        return {"body": body, "signature": sigs}

    def latest_checkpoint(self) -> dict | None:
        r = self.db.execute("SELECT body,signature FROM checkpoints "
                            "ORDER BY tree_size DESC, rowid DESC LIMIT 1").fetchone()
        return {"body": json.loads(r[0]), "signature": json.loads(r[1])} if r else None

    def add_anchor(self, checkpoint: dict, kind: str, token: bytes) -> None:
        b = checkpoint["body"]
        self.db.execute("INSERT INTO anchors(checkpoint_root,tree_size,kind,token,created_at)"
                        " VALUES(?,?,?,?,?)", (b["root"], b["tree_size"], kind, token,
                                               int(time.time())))
        self.db.commit()

    def anchors_for(self, checkpoint: dict) -> list[tuple[str, bytes]]:
        b = checkpoint["body"]
        return [(k, t) for k, t in self.db.execute(
            "SELECT kind, token FROM anchors WHERE checkpoint_root=? AND tree_size=?",
            (b["root"], b["tree_size"]))]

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
                "tree_size": self.tree_size(), "tlog_root": self.tlog_root(),
                "generated_at": int(time.time()),
                "how_to_anchor": "submit merkle_root to OpenTimestamps / an RFC 3161 TSA"}


def _entry_hash(prev: bytes, body: dict, sig: str) -> bytes:
    """v1: SHA256(prev || sorted-key JSON || raw Ed25519 sig)  (unchanged).
    v2: SHA256(prev || RFC 8785 body || RFC 8785 signature object)."""
    if body.get("v") == 1:
        return hashlib.sha256(prev + _canon(body) + bytes.fromhex(sig)).digest()
    return hashlib.sha256(prev + jcs.canonicalize(body) + sig.encode()).digest()


def _min(*vals):
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def _key_valid_at(state: dict, idx: int) -> bool:
    return state["added_idx"] is not None and state["added_idx"] < idx and \
        (state["limit_idx"] is None or idx < state["limit_idx"])


def _png_bytes(img) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return bytes(buf)
