"""RFC 3161 trusted timestamps for signed checkpoints.

A timestamp authority (TSA) signs "this SHA-256 digest existed at time T".
Mist timestamps the canonical bytes of a signed checkpoint, so one token dates
every record in the tree under it. The guarantee rests on the TSA's key and on
SHA-256, not on Ed25519, so it stays meaningful for v1 records after Ed25519 is
retired (re-timestamp before the TSA's own key algorithm is retired).

Needs the optional package `rfc3161-client`. Verification needs the TSA's
certificate chain (PEM, leaf first, root last) from a source you trust.
OpenTimestamps (Bitcoin) is not implemented yet.
"""
from __future__ import annotations

import urllib.request


def _lib():
    try:
        import rfc3161_client
        return rfc3161_client
    except ImportError as e:
        raise RuntimeError("RFC 3161 needs `pip install rfc3161-client`") from e


def build_request(data: bytes) -> bytes:
    r = _lib()
    req = r.TimestampRequestBuilder(data=data, hash_algorithm=r.HashAlgorithm.SHA256,
                                    nonce=True, cert_req=True).build()
    return req.as_bytes()


def request_timestamp(data: bytes, tsa_url: str, timeout: float = 30.0) -> bytes:
    """Send SHA-256(data) (never data itself) to a TSA; return the DER response."""
    r = _lib()
    req = urllib.request.Request(tsa_url, data=build_request(data), method="POST",
                                 headers={"Content-Type": "application/timestamp-query"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    parsed = r.decode_timestamp_response(body)
    if parsed.status not in (0, 1):            # granted, grantedWithMods
        raise RuntimeError(f"TSA refused the request: status {parsed.status}")
    return body


def verify_timestamp(response_der: bytes, data: bytes, chain_pem: bytes) -> dict:
    """Check the token covers `data` and is signed by the given TSA chain.

    Returns {"ok": True, "gen_time": iso8601} or {"ok": False, "error": ...}.
    """
    import cryptography.x509 as x509
    r = _lib()
    try:
        certs = x509.load_pem_x509_certificates(chain_pem)
        resp = r.decode_timestamp_response(response_der)
        v = r.VerifierBuilder(tsa_certificate=certs[0], intermediates=certs[1:-1],
                              roots=[certs[-1]]).build()
        v.verify_message(resp, data)
        return {"ok": True, "gen_time": resp.tst_info.gen_time.isoformat()}
    except Exception as e:      # noqa: BLE001 - any failure means "not verified"
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
