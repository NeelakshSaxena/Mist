"""Encrypted, rotatable watermark keys (VEIL v2, key hardening).

Before this module Mist had one embed key, written raw to ``embed.key``.  That
key both embeds and reads every mark, so anyone who copied the file could stamp
a valid mark on any image (forgery) or find and scrub marks (removal), with no
way to recover short of starting over.

What this module changes:

* **Encrypted at rest.**  Keys live in ``embed.keyring`` and ``owner.key.enc``,
  sealed with scrypt (N=2^15, r=8, p=1) and AES-256-GCM under one passphrase.
  The public part of the keyring (epochs, key ids, status) is in the clear but
  bound to the ciphertext as associated data, so editing it breaks decryption.
* **Epochs.**  A keyring holds several embed keys.  New photos are marked with
  the active one; older keys stay for reading older photos.  ``rotate`` starts a
  new epoch, ``revoke`` marks an epoch as leaked.
* **Each record says which epoch marked it** (signed ``wm_epoch`` field), so a
  mark made with the wrong epoch's key is caught.

What it does not change: the watermark is still symmetric.  Whoever holds a key
can still read, forge and remove marks made with it; rotation and revocation
limit the damage to one epoch, and the image-binding check in finder.py stops a
mark copied or forged onto a *different* picture from being reported as proof.
Public, keyless verification is what the signed VEIL manifest is for.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass, field

KEYRING_FORMAT = "mist.keyring/1"
OWNER_FILE_FORMAT = "mist.ownerkey/1"
SCRYPT = {"n": 2 ** 15, "r": 8, "p": 1}

ACTIVE, RETIRED, REVOKED = "active", "retired", "revoked"


# ───────────────────────────── sealing ──────────────────────────────────────
def _kdf(passphrase: bytes, salt: bytes, n: int, r: int, p: int) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(passphrase)


def _aad(head: dict) -> bytes:
    return json.dumps(head, sort_keys=True, separators=(",", ":")).encode()


def seal(secret: bytes, head: dict, passphrase: bytes) -> dict:
    """Encrypt `secret`; `head` stays readable but is authenticated."""
    if not passphrase:
        raise ValueError("an empty passphrase is not allowed")
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, nonce = os.urandom(16), os.urandom(12)
    k = _kdf(passphrase, salt, **SCRYPT)
    ct = AESGCM(k).encrypt(nonce, secret, _aad(head))
    return {**head, "kdf": "scrypt", **SCRYPT, "salt": salt.hex(), "nonce": nonce.hex(),
            "ciphertext": ct.hex()}


def unseal(d: dict, head_keys: tuple, passphrase: bytes | None) -> bytes:
    if d.get("kdf") != "scrypt":
        raise ValueError(f"unknown kdf {d.get('kdf')!r}")
    if not passphrase:
        raise ValueError("this key file is encrypted; a passphrase is needed")
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    k = _kdf(passphrase, bytes.fromhex(d["salt"]), d["n"], d["r"], d["p"])
    head = {h: d[h] for h in head_keys}
    try:
        return AESGCM(k).decrypt(bytes.fromhex(d["nonce"]), bytes.fromhex(d["ciphertext"]), _aad(head))
    except InvalidTag:
        raise ValueError("wrong passphrase, or the key file was changed or damaged") from None


def _write_new(path: str, obj: dict, replace: bool = False) -> None:
    """Write with mode 0600; atomic replace when `replace`, else refuse to overwrite."""
    if replace:
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    else:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1)


# ───────────────────────────── keyring ──────────────────────────────────────
def key_id(key: bytes) -> str:
    """Public name of an embed key: safe to publish, reveals nothing about the key."""
    return hashlib.sha256(b"mist2.embed-key-id\x00" + key).hexdigest()[:16]


@dataclass
class Epoch:
    epoch: int
    key: bytes = field(repr=False)
    status: str = ACTIVE
    created_at: int = 0
    retired_at: int | None = None
    revoked_at: int | None = None
    reason: str = ""

    @property
    def key_id(self) -> str:
        return key_id(self.key)

    def public(self) -> dict:
        return {"epoch": self.epoch, "key_id": self.key_id, "status": self.status,
                "created_at": self.created_at, "retired_at": self.retired_at,
                "revoked_at": self.revoked_at, "reason": self.reason}


class Keyring:
    """Ordered embed keys.  Exactly one epoch is active (unless every one is revoked)."""

    def __init__(self, epochs: list[Epoch], legacy: bool = False):
        self.epochs = sorted(epochs, key=lambda e: e.epoch)
        self.legacy = legacy          # True when read from an unencrypted embed.key

    # construction
    @classmethod
    def generate(cls) -> "Keyring":
        return cls([Epoch(0, os.urandom(32), ACTIVE, int(time.time()))])

    @classmethod
    def from_legacy(cls, key: bytes) -> "Keyring":
        """Epoch 0 is the old embed.key, so every photo marked before keeps verifying."""
        if len(key) < 16:
            raise ValueError("embed key too short")
        return cls([Epoch(0, key, ACTIVE, 0)], legacy=True)

    # reading
    @property
    def active(self) -> Epoch:
        act = [e for e in self.epochs if e.status == ACTIVE]
        if not act:
            raise ValueError("no active embed key: every epoch is revoked; run `mist2 keys rotate`")
        return act[0]

    def get(self, epoch: int) -> Epoch | None:
        return next((e for e in self.epochs if e.epoch == epoch), None)

    def candidates(self) -> list[Epoch]:
        """Every epoch, newest first: revoked ones too, so a mark can be reported as revoked."""
        return sorted(self.epochs, key=lambda e: -e.epoch)

    def public(self) -> list[dict]:
        return [e.public() for e in self.epochs]

    def derive(self, label: bytes) -> "Keyring":
        """Same epochs and status, each key replaced by HMAC(key, label) (e.g. lineage stamps)."""
        return Keyring([Epoch(e.epoch, hmac.new(e.key, label, hashlib.sha256).digest(), e.status,
                              e.created_at, e.retired_at, e.revoked_at, e.reason)
                        for e in self.epochs], self.legacy)

    # changes
    def rotate(self) -> Epoch:
        now = int(time.time())
        for e in self.epochs:
            if e.status == ACTIVE:
                e.status, e.retired_at = RETIRED, now
        new = Epoch(max(e.epoch for e in self.epochs) + 1, os.urandom(32), ACTIVE, now)
        self.epochs.append(new)
        return new

    def revoke(self, epoch: int, reason: str = "") -> Epoch | None:
        """Mark an epoch as leaked.  Revoking the active epoch starts a new one first;
        returns that new epoch (else None)."""
        e = self.get(epoch)
        if e is None:
            raise ValueError(f"no epoch {epoch}")
        new = self.rotate() if e.status == ACTIVE else None
        e.status, e.revoked_at, e.reason = REVOKED, int(time.time()), reason
        return new

    # files
    def _head(self) -> dict:
        return {"format": KEYRING_FORMAT, "epochs": self.public()}

    def to_file_json(self, passphrase: bytes) -> dict:
        secret = json.dumps({str(e.epoch): e.key.hex() for e in self.epochs}).encode()
        return seal(secret, self._head(), passphrase)

    @classmethod
    def from_file_json(cls, d: dict, passphrase: bytes | None) -> "Keyring":
        if d.get("format") != KEYRING_FORMAT:
            raise ValueError("not a mist.keyring/1 file")
        keys = json.loads(unseal(d, ("format", "epochs"), passphrase))
        eps = []
        for pub in d["epochs"]:
            k = bytes.fromhex(keys[str(pub["epoch"])])
            if key_id(k) != pub["key_id"]:
                raise ValueError(f"epoch {pub['epoch']}: key does not match its key_id")
            eps.append(Epoch(pub["epoch"], k, pub["status"], pub["created_at"], pub["retired_at"],
                             pub["revoked_at"], pub["reason"]))
        ring = cls(eps)
        if sum(e.status == ACTIVE for e in ring.epochs) > 1:
            raise ValueError("keyring has more than one active epoch")
        return ring

    def save(self, path: str, passphrase: bytes, replace: bool = False) -> None:
        _write_new(path, self.to_file_json(passphrase), replace)

    @classmethod
    def load(cls, path: str, passphrase: bytes | None) -> "Keyring":
        with open(path) as f:
            return cls.from_file_json(json.load(f), passphrase)


def as_keyring(key) -> Keyring:
    """Accept a Keyring or plain key bytes (older callers, tests)."""
    if isinstance(key, Keyring):
        return key
    return Keyring([Epoch(0, bytes(key), ACTIVE, 0)], legacy=True)


def active_key(key) -> tuple[bytes, int | None]:
    """(key bytes to embed with, epoch to record or None for plain bytes)."""
    if isinstance(key, Keyring):
        return key.active.key, key.active.epoch
    return bytes(key), None


# ───────────────────────────── owner (Ed25519) key ──────────────────────────
def save_owner(path: str, raw_private: bytes, passphrase: bytes) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization as s
    pub = Ed25519PrivateKey.from_private_bytes(raw_private).public_key().public_bytes(
        s.Encoding.Raw, s.PublicFormat.Raw).hex()
    _write_new(path, seal(raw_private, {"format": OWNER_FILE_FORMAT, "owner_pub": pub}, passphrase))


def load_owner(path: str, passphrase: bytes | None) -> bytes:
    with open(path) as f:
        d = json.load(f)
    if d.get("format") != OWNER_FILE_FORMAT:
        raise ValueError("not a mist.ownerkey/1 file")
    raw = unseal(d, ("format", "owner_pub"), passphrase)
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization as s
    pub = Ed25519PrivateKey.from_private_bytes(raw).public_key().public_bytes(
        s.Encoding.Raw, s.PublicFormat.Raw).hex()
    if pub != d["owner_pub"]:
        raise ValueError("owner key file does not match its public key")
    return raw
