"""Contract version and the bounded-identifier rule shared by every type."""
from __future__ import annotations

import re

CONTRACT_VERSION = 1
MEDIA_CONTRACT_VERSION = CONTRACT_VERSION

# Same rule as the V2 text contract: no slashes, spaces or leading dots, so an
# identifier can never be a path, URL or flag.
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def bounded_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{name} must be a bounded identifier")
    return value
