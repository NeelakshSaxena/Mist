"""Hybrid owner keys: Ed25519 + ML-DSA-65, both must verify (AND-composition).

Why both: Ed25519 is well studied today but falls to a large quantum computer;
ML-DSA-65 (FIPS 204, NIST security category 3) is built to resist one but is
young. A forger has to break both. This follows the "both must verify" rule of
the IETF composite ML-DSA draft, with Mist's own simple encoding (a JSON object
holding one signature per algorithm), not the draft's ASN.1 format.

Every signature is domain-separated:  message = "MIST/" + domain + 0x00 + data,
and ML-DSA also gets the FIPS 204 context string "mist", so a signature made
for a checkpoint can never be replayed as a record signature.

ML-DSA needs pyca/cryptography >= 48 built against OpenSSL 3.5+ (the default
PyPI wheels are). Without it, hybrid keys raise PQUnavailable; v1 Ed25519
records keep working.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)

try:
    from cryptography.hazmat.primitives.asymmetric import mldsa as _mldsa
    _MLDSA_ERR = None
except ImportError as e:                         # pragma: no cover
    _mldsa, _MLDSA_ERR = None, e

ALG = "ed25519+ml-dsa-65"
ED, ML = "ed25519", "ml-dsa-65"
CTX = b"mist"
KEY_FILE_FORMAT = "mist.key/2"


class PQUnavailable(RuntimeError):
    pass


def _need_mldsa():
    if _mldsa is None:
        raise PQUnavailable(
            "ML-DSA needs cryptography>=48 with an OpenSSL 3.5+ or AWS-LC backend "
            f"(import failed: {_MLDSA_ERR})")
    return _mldsa


def _msg(domain: str, data: bytes) -> bytes:
    if not domain or "\x00" in domain:
        raise ValueError("bad domain")
    return b"MIST/" + domain.encode() + b"\x00" + data


def _raw_pub(k: Ed25519PublicKey) -> bytes:
    return k.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


@dataclass(frozen=True)
class HybridPublicKey:
    ed25519: bytes          # 32 bytes
    mldsa65: bytes          # 1,952 bytes

    @property
    def key_id(self) -> str:
        """128-bit id: SHA-256 over both public keys, domain separated."""
        return hashlib.sha256(b"mist.key.v2\x00" + self.ed25519 + self.mldsa65).hexdigest()[:32]

    @property
    def owner_pub(self) -> str:
        """The Ed25519 half in v1's `owner_pub` format, for older readers."""
        return self.ed25519.hex()

    def to_json(self) -> dict:
        return {"alg": ALG, ED: self.ed25519.hex(), ML: self.mldsa65.hex()}

    @classmethod
    def from_json(cls, d: dict) -> "HybridPublicKey":
        if d.get("alg") != ALG:
            raise ValueError(f"unsupported key algorithm {d.get('alg')!r}")
        ed, ml = bytes.fromhex(d[ED]), bytes.fromhex(d[ML])
        if len(ed) != 32 or len(ml) != 1952:
            raise ValueError("wrong public key length")
        return cls(ed, ml)

    def verify(self, domain: str, data: bytes, sigs: dict) -> bool:
        """True only if BOTH signatures verify."""
        if not isinstance(sigs, dict) or set(sigs) != {ED, ML}:
            return False
        m = _msg(domain, data)
        try:
            Ed25519PublicKey.from_public_bytes(self.ed25519).verify(bytes.fromhex(sigs[ED]), m)
            _need_mldsa().MLDSA65PublicKey.from_public_bytes(self.mldsa65).verify(
                bytes.fromhex(sigs[ML]), m, CTX)
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False


class HybridPrivateKey:
    def __init__(self, ed: Ed25519PrivateKey, ml):
        self._ed, self._ml = ed, ml
        self.public = HybridPublicKey(
            _raw_pub(ed.public_key()), ml.public_key().public_bytes_raw())

    @classmethod
    def generate(cls) -> "HybridPrivateKey":
        return cls(Ed25519PrivateKey.generate(), _need_mldsa().MLDSA65PrivateKey.generate())

    @property
    def key_id(self) -> str:
        return self.public.key_id

    def sign(self, domain: str, data: bytes) -> dict:
        m = _msg(domain, data)
        return {ED: self._ed.sign(m).hex(), ML: self._ml.sign(m, CTX).hex()}

    # ── storage ─────────────────────────────────────────────────────────────
    def secret_bytes(self) -> bytes:
        """64 bytes: Ed25519 private key || ML-DSA-65 seed."""
        ed = self._ed.private_bytes(serialization.Encoding.Raw,
                                    serialization.PrivateFormat.Raw,
                                    serialization.NoEncryption())
        return ed + self._ml.private_bytes_raw()

    @classmethod
    def from_secret_bytes(cls, b: bytes) -> "HybridPrivateKey":
        if len(b) != 64:
            raise ValueError("hybrid secret must be 64 bytes")
        return cls(Ed25519PrivateKey.from_private_bytes(b[:32]),
                   _need_mldsa().MLDSA65PrivateKey.from_seed_bytes(b[32:]))

    def to_file_json(self, passphrase: bytes | None) -> dict:
        """Passphrase-encrypted (scrypt + AES-256-GCM) unless passphrase is None."""
        head = {"format": KEY_FILE_FORMAT, "alg": ALG, "key_id": self.key_id}
        if passphrase is None:
            return {**head, "kdf": "none", "secret": self.secret_bytes().hex()}
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
        salt, nonce = os.urandom(16), os.urandom(12)
        n, r, p = 2 ** 15, 8, 1
        k = Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(passphrase)
        aad = json.dumps(head, sort_keys=True).encode()
        ct = AESGCM(k).encrypt(nonce, self.secret_bytes(), aad)
        return {**head, "kdf": "scrypt", "n": n, "r": r, "p": p, "salt": salt.hex(),
                "nonce": nonce.hex(), "ciphertext": ct.hex()}

    @classmethod
    def from_file_json(cls, d: dict, passphrase: bytes | None) -> "HybridPrivateKey":
        if d.get("format") != KEY_FILE_FORMAT or d.get("alg") != ALG:
            raise ValueError("not a mist.key/2 hybrid key file")
        if d["kdf"] == "none":
            key = cls.from_secret_bytes(bytes.fromhex(d["secret"]))
        elif d["kdf"] == "scrypt":
            if passphrase is None:
                raise ValueError("this key file is encrypted; a passphrase is needed")
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
            k = Scrypt(salt=bytes.fromhex(d["salt"]), length=32,
                       n=d["n"], r=d["r"], p=d["p"]).derive(passphrase)
            head = {"format": d["format"], "alg": d["alg"], "key_id": d["key_id"]}
            aad = json.dumps(head, sort_keys=True).encode()
            from cryptography.exceptions import InvalidTag
            try:
                secret = AESGCM(k).decrypt(bytes.fromhex(d["nonce"]),
                                           bytes.fromhex(d["ciphertext"]), aad)
            except InvalidTag:
                raise ValueError("wrong passphrase or damaged key file") from None
            key = cls.from_secret_bytes(secret)
        else:
            raise ValueError(f"unknown kdf {d['kdf']!r}")
        if key.key_id != d["key_id"]:
            raise ValueError("key file key_id does not match its key")
        return key

    def save(self, path: str, passphrase: bytes | None) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.to_file_json(passphrase), f, indent=1)

    @classmethod
    def load(cls, path: str, passphrase: bytes | None) -> "HybridPrivateKey":
        with open(path) as f:
            return cls.from_file_json(json.load(f), passphrase)
