"""RFC 8785 JSON Canonicalization Scheme for the types Mist signs.

Supported: dict (str keys), list, str, int (|n| <= 2**53 - 1), bool, None.
Floats are rejected on purpose: they are never needed in a record and their
canonical form is the part of RFC 8785 most often implemented wrongly.
"""
from __future__ import annotations

import json

MAX_SAFE_INT = 2 ** 53 - 1


def _str(s: str) -> str:
    try:
        s.encode("utf-8")
    except UnicodeEncodeError as e:          # lone surrogate
        raise ValueError("string is not valid Unicode") from e
    # json.dumps(ensure_ascii=False) escapes exactly ", \\, and U+0000-U+001F,
    # using \b \t \n \f \r or lower-case \u00xx: the RFC 8785 / ECMAScript form.
    return json.dumps(s, ensure_ascii=False)


def _enc(o, out: list[str]) -> None:
    if o is None:
        out.append("null")
    elif o is True:
        out.append("true")
    elif o is False:
        out.append("false")
    elif isinstance(o, int):
        if abs(o) > MAX_SAFE_INT:
            raise ValueError(f"integer {o} is outside the I-JSON safe range")
        out.append(str(o))
    elif isinstance(o, float):
        raise TypeError("floats are not allowed in signed Mist data")
    elif isinstance(o, str):
        out.append(_str(o))
    elif isinstance(o, (list, tuple)):
        out.append("[")
        for i, v in enumerate(o):
            if i:
                out.append(",")
            _enc(v, out)
        out.append("]")
    elif isinstance(o, dict):
        for k in o:
            if not isinstance(k, str):
                raise TypeError("object keys must be strings")
        # RFC 8785 3.2.3: sort by UTF-16 code units
        keys = sorted(o, key=lambda k: k.encode("utf-16-be"))
        out.append("{")
        for i, k in enumerate(keys):
            if i:
                out.append(",")
            out.append(_str(k))
            out.append(":")
            _enc(o[k], out)
        out.append("}")
    else:
        raise TypeError(f"cannot canonicalize {type(o).__name__}")


def canonicalize(obj) -> bytes:
    out: list[str] = []
    _enc(obj, out)
    return "".join(out).encode("utf-8")
