"""mist.manifest/2 - one JSON file that proves a registration, checkable offline.

Contents: the signed record, the signing key, an inclusion proof into a signed
checkpoint, the checkpoint signer's key, any RFC 3161 timestamp tokens on that
checkpoint, and two soft bindings (the Mist watermark id and the pHash) that
let a copy whose metadata was stripped be matched back to this manifest.

verify_manifest() needs no registry and no watermark key. It answers:
  * is the record signed by the key it names (both algorithms for v2)?
  * is the record in the tree whose root the checkpoint signs?
  * was the signing key still allowed to sign at that point in the tree?
  * which timestamps cover the checkpoint, and do they verify?
It cannot answer whether you should trust the key: compare the key ids with
ones the owner has published. A manifest proves registration, not authorship.
"""
from __future__ import annotations

import base64
import json

from . import jcs, tlog as T
from .keys import HybridPublicKey

FORMAT = "mist.manifest/2"


def export_manifest(reg, image_id: int, checkpoint: dict | None = None) -> dict:
    from .. import watermark as W
    cp = checkpoint or reg.latest_checkpoint()
    if cp is None:
        raise ValueError("make a checkpoint first (Registry.checkpoint)")
    rec = reg.get(image_id)
    if rec is None:
        raise KeyError(image_id)
    states = reg.key_states()
    incl = reg.inclusion_proof(image_id, cp["body"]["tree_size"])
    if rec.body.get("v") == 2:
        key = {"key_id": rec.body["key_id"],
               "public": states[rec.body["key_id"]]["public"].to_json()}
    else:
        key = {"key_id": None, "public": {"alg": "ed25519", "ed25519": rec.body["owner_pub"]}}
    cp_key = states[cp["body"]["key_id"]]["public"]
    return {
        "format": FORMAT,
        "record": {"body": rec.body, "signature": rec.signature,
                   "prev_hash": rec.prev_hash, "entry_hash": rec.entry_hash},
        "record_key": key,
        "inclusion": incl,
        "checkpoint": cp,
        "checkpoint_key": cp_key.to_json(),
        "anchors": [{"kind": k, "token_b64": base64.b64encode(t).decode()}
                    for k, t in reg.anchors_for(cp)],
        "soft_bindings": [
            {"alg": "mist.watermark/1", "value": f"{image_id:0{2 * W.ID_BYTES}x}"},
            {"alg": "mist.phash256", "value": rec.body["phash256"]},
        ],
    }


def verify_manifest(m: dict, trusted_key_ids: set[str] | None = None,
                    tsa_chain_pem: bytes | None = None) -> dict:
    """Offline check. Returns a dict of individual results and `ok`."""
    from .. import registry as R
    out: dict = {"format": m.get("format") == FORMAT}
    try:
        rec = R.Record(m["record"]["body"], m["record"]["signature"],
                       m["record"]["prev_hash"], m["record"]["entry_hash"])
        body = rec.body
        # 1. entry hash binds body + signature to the leaf
        calc = R._entry_hash(bytes.fromhex(rec.prev_hash), body, rec.signature)
        out["entry_hash"] = calc.hex() == rec.entry_hash
        # 2. record signature
        if body.get("v") == 1:
            out["record_signature"] = R.Registry.verify_signature(rec)
            out["record_key_id"] = None
            out["algorithms"] = ["ed25519"]
        else:
            pub = HybridPublicKey.from_json(m["record_key"]["public"])
            out["record_key_id"] = pub.key_id
            out["record_signature"] = (pub.key_id == body.get("key_id")
                                       and pub.owner_pub == body.get("owner_pub")
                                       and pub.verify("record", jcs.canonicalize(body),
                                                      json.loads(rec.signature)))
            out["algorithms"] = ["ed25519", "ml-dsa-65"]
        # 3. inclusion in the checkpointed tree
        cp, inc = m["checkpoint"], m["inclusion"]
        cb = cp["body"]
        out["included"] = (inc["tree_size"] == cb["tree_size"]
                           and inc["entry_hash"] == rec.entry_hash
                           and T.verify_inclusion(T.leaf_hash(bytes.fromhex(rec.entry_hash)),
                                                  inc["leaf_index"], cb["tree_size"],
                                                  [bytes.fromhex(p) for p in inc["path"]],
                                                  bytes.fromhex(cb["root"])))
        # 4. checkpoint signature
        cpk = HybridPublicKey.from_json(m["checkpoint_key"])
        out["checkpoint_key_id"] = cpk.key_id
        out["checkpoint_signature"] = (cpk.key_id == cb["key_id"] and cb.get("kind") == "checkpoint"
                                       and cpk.verify("checkpoint", jcs.canonicalize(cb),
                                                      cp["signature"]))
        # 5. key still allowed to sign at this leaf (as stated by the checkpoint)
        limits = {d["key_id"]: d["limit_idx"] for d in cb.get("key_limits", [])}
        lim = limits.get(out["record_key_id"])
        out["key_valid_at_leaf"] = lim is None or inc["leaf_index"] < lim
        # 6. trust (caller's decision)
        if trusted_key_ids is not None:
            out["trusted_keys"] = (out["checkpoint_key_id"] in trusted_key_ids and
                                   (body.get("v") == 1 or out["record_key_id"] in trusted_key_ids))
        # 7. timestamps
        out["timestamps"] = []
        for a in m.get("anchors", []):
            if a["kind"] != "rfc3161":
                out["timestamps"].append({"kind": a["kind"], "ok": None, "error": "unsupported"})
                continue
            if tsa_chain_pem is None:
                out["timestamps"].append({"kind": "rfc3161", "ok": None,
                                          "error": "no TSA certificate chain given"})
                continue
            from .anchor import verify_timestamp
            out["timestamps"].append({"kind": "rfc3161", **verify_timestamp(
                base64.b64decode(a["token_b64"]), jcs.canonicalize(cb), tsa_chain_pem)})
    except (KeyError, ValueError, TypeError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    keys = ["format", "entry_hash", "record_signature", "included",
            "checkpoint_signature", "key_valid_at_leaf"]
    out["ok"] = all(out.get(k) is True for k in keys) and out.get("trusted_keys", True) is True
    return out
