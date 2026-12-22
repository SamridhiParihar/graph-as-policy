"""Message <-> bytes (msgpack), for a Bus that leaves the program."""
from __future__ import annotations

from typing import Any

import msgpack
import numpy as np

from intervention.contracts.messages import FORMAT_VERSION, Message

_ARRAY = "__ndarray__"
_FIELDS = {"channel": str, "type": str, "seq": int, "t": float, "source": str, "version": int, "data": dict}


def _pack_other(obj: Any) -> Any:
    if isinstance(obj, np.ndarray) and not obj.dtype.hasobject:
        return {_ARRAY: [obj.dtype.str, list(obj.shape), obj.tobytes()]}
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"cannot send a {type(obj).__name__} over the bus")


def _unpack_dict(obj: dict) -> Any:
    if _ARRAY not in obj:
        return obj
    dtype, shape, raw = obj[_ARRAY]
    return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape).copy()


def pack(msg: Message) -> bytes:
    return msgpack.packb({name: getattr(msg, name) for name in _FIELDS}, default=_pack_other)


def unpack(raw: bytes) -> Message:
    """ValueError if this is not a message we understand."""
    try:
        fields = msgpack.unpackb(raw, object_hook=_unpack_dict, strict_map_key=False)
    except Exception as exc:
        raise ValueError(f"not a message: {exc!r}") from exc
    if not isinstance(fields, dict) or fields.get("version") != FORMAT_VERSION:
        raise ValueError("not a message, or another format version")
    if set(fields) != set(_FIELDS) or not all(isinstance(fields[n], k) for n, k in _FIELDS.items()):
        raise ValueError("message with missing or wrong fields")
    return Message(**fields)
