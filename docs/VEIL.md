# VEIL v2: verifiable provenance with post-quantum signatures

*Research branch `veil/v2`, December 2026. Not merged into `main`.*

VEIL v2 adds to the v1 registry without changing how v1 records verify. Everything
here runs on CPU.

## What it adds

| Piece | File | What it does |
|---|---|---|
| Canonical JSON | `src/mist2/veil/jcs.py` | RFC 8785 encoding for every v2 signature. Floats are refused. |
| Transparency tree | `src/mist2/veil/tlog.py` | RFC 6962/9162 Merkle tree (0x00 leaf, 0x01 node prefixes) with inclusion and consistency proofs. Matches the Certificate Transparency test vectors. |
| Hybrid keys | `src/mist2/veil/keys.py` | Ed25519 + ML-DSA-65 (FIPS 204). A signature is valid only if both halves verify. Domain-separated per use. Key id = 128 bits of SHA-256 over both public keys. Key files are encrypted with scrypt + AES-256-GCM. |
| Key log | `registry.py` (`keylog` table) | `key_add` (self-signed), `key_rotate` (signed by old and new key), `key_revoke` (signed by the key or its successor, optionally "compromised from tree index N"). |
| Tree over the registry | `registry.py` (`tlog` table) | Every log and key-log entry is a leaf, in the order written. Existing v1 registries are backfilled in their original order the first time they are opened. |
| Checkpoints | `Registry.checkpoint()` | Signed (tree size, root, key limits) statement. |
| Timestamps | `src/mist2/veil/anchor.py` | RFC 3161 request and verification for a checkpoint. Only the SHA-256 digest leaves the machine. |
| Manifest | `src/mist2/veil/manifest.py` | `mist.manifest/2`: record + key + inclusion proof + signed checkpoint + timestamps + soft bindings (watermark id, pHash). `verify_manifest()` needs no registry and no watermark key. |

## Compatibility

* v1 records keep `"v": 1`, the same sorted-key JSON, the same Ed25519 signature
  and the same entry hash. `merkle_root()` returns the same value as before.
* v2 records add `"v": 2` and `key_id`, and keep `owner_pub` (the Ed25519 half),
  so code that reads `owner_pub` still works. Their signature column holds a JSON
  object with one signature per algorithm.
* `pipeline.protect()` and `lineage.record_derivative()` accept either an Ed25519
  key (v1 record) or a `HybridPrivateKey` (v2 record). No other caller changed.
* `pipeline.verify()` now calls `reg.verify_record()`, which handles both.

## Command line

```
export MIST_PASSPHRASE=...            # or type it when asked
python -m src.mist2.cli init --dir mistdata --hybrid
python -m src.mist2.cli protect photo.jpg photo_mist.jpg --dir mistdata
python -m src.mist2.cli checkpoint --dir mistdata
python -m src.mist2.cli anchor --tsa https://freetsa.org/tsr --dir mistdata
python -m src.mist2.cli manifest IMAGE_ID proof.json --dir mistdata
python -m src.mist2.cli verify-manifest proof.json --trust KEY_ID --tsa-chain tsa_chain.pem
python -m src.mist2.cli audit --dir mistdata
```

## Measured cost (4-core x86 CPU, cryptography 51)

| | v1 (Ed25519) | v2 (hybrid) |
|---|---|---|
| Signed body | 346 bytes | 393 bytes |
| Signature stored | 128 bytes | 6,775 bytes (ML-DSA-65 signature is 3,309 bytes, hex-encoded) |
| Sign one record | 0.04 ms | 0.32 ms |
| Verify one record | | 0.22 ms |
| Manifest file | | about 23 KB (includes the 1,952-byte ML-DSA public key twice) |
| Tree root over 100,000 entries | | 0.10 s |
| Inclusion proof in 100,000 entries | | 0.06 s |

## Tests

`tests/test_veil.py`, 19 tests: RFC 8785 sorting and escaping; the tree against the
eight Certificate Transparency reference roots; every inclusion and consistency proof
for trees of 1 to 33 leaves, plus tampered proofs; hybrid signatures failing when
either half is changed, swapped or missing; encrypted key files; a v1 registry
reopened and backfilled with its legacy root unchanged; a mixed v1/v2 log; tampered
bodies, signatures and tree leaves; rotation and revocation; consistency between two
checkpoints; manifests verified offline and rejected after four kinds of tampering;
a revoked key shown in a manifest; a real RFC 3161 token checked against its TSA chain;
and the command-line flow end to end.

## Not done, and why

* **No live timestamp yet.** This session's network could not reach a timestamp
  authority, so `anchor` has not been run against one. Verification is tested with a
  real token from the sigstage TSA, copied from the `rfc3161-client` test suite
  (see `tests/fixtures/rfc3161/NOTICE.md`). Running
  `anchor --tsa https://freetsa.org/tsr` once on your machine would close this.
* **OpenTimestamps (Bitcoin)** is not implemented.
* **C2PA export** is not implemented; the manifest's soft bindings are shaped so a
  later C2PA exporter can reuse them.
* **The watermark is still private.** Its tag uses a symmetric key, so only the
  key holder can read it. The manifest is what a third party can check. Since the
  key-hardening branch the keys are encrypted at rest, can be rotated and revoked, and
  a valid mark on the wrong picture is no longer reported as verified: see
  [KEYS.md](KEYS.md).
* **Trust is the verifier's choice.** A manifest proves which key signed and when;
  publish your key id somewhere people already trust you (your site, GitHub profile).
* **Registration is not authorship.** Whoever registers first is on record first.
