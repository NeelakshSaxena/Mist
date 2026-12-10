"""
mist2.veil - provenance and verification, version 2 (research branch).

Adds to the v1 registry, without changing how v1 records verify:

* jcs.py      RFC 8785 canonical JSON for everything v2 signs.
* tlog.py     RFC 6962 / 9162 Merkle tree: inclusion and consistency proofs.
* keys.py     hybrid owner keys: Ed25519 + ML-DSA-65 (FIPS 204), both must verify;
              key ids; passphrase-encrypted key files.
* anchor.py   RFC 3161 timestamps for signed checkpoints.
* manifest.py mist.manifest/2: a self-contained proof file that anyone can check
              offline, without the registry or the watermark key.

What this proves: a record existed in this log, signed by this key, no later than
the time a timestamp authority vouches for. It does not prove who took the photo,
and none of it makes an image harder for a model to read.
"""
