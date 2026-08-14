"""SHELVED (doc/tasks.md D13). Ticker normalization — served the observation layer's per-ticker
attribution; not used in the vector + metadata MVP (subject ticker is content-retrieved, not a
metadata filter). Kept for the design-journal record; still importable by the existing unit tests.

Reports write the same name many ways: `NVDA` / `NVDA US` (Bloomberg) / `NVDA.O` (RIC) /
`NVIDIA Corporation`. `normalize_ticker` resolves against the `Security` universe, or None.
"""
from __future__ import annotations

import re
from functools import lru_cache

# "NVDA US", "NVDA UN", "005930 KS" -> group(1)
_BLOOMBERG = re.compile(r"^(\S+)\s+[A-Z]{2}$")
# "NVDA.O", "NVDA.OQ" -> group(1)
_RIC = re.compile(r"^([A-Z0-9]+)\.[A-Z]+$")
# Corporate suffixes to strip from company names.
_SUFFIX = re.compile(
    r"\b(CORPORATION|CORP|INCORPORATED|INC|COMPANY|COMPANIES|CO|LIMITED|LTD|PLC|SA|NV|AG|HOLDINGS?)\b\.?"
)


def _strip_name(name: str) -> str:
    return re.sub(r"\s+", " ", _SUFFIX.sub("", name.upper())).strip()


@lru_cache(maxsize=1)
def _lookup() -> dict[str, str]:
    """Build {token -> canonical symbol} from the Security universe (cached)."""
    from apps.ingestion.models import Security

    table: dict[str, str] = {}
    for sec in Security.objects.all():
        table[sec.symbol.upper()] = sec.symbol
        for alias in sec.aliases or []:
            table[alias.upper()] = sec.symbol
        table[_strip_name(sec.name)] = sec.symbol
    return table


def refresh_universe() -> None:
    """Clear the cached lookup (call after seeding/editing Securities, e.g. in tests)."""
    _lookup.cache_clear()


def _candidates(raw: str):
    clean = raw.strip().upper()
    yield clean
    if (m := _BLOOMBERG.match(clean)) is not None:
        yield m.group(1)
    if (m := _RIC.match(clean)) is not None:
        yield m.group(1)
    yield _strip_name(clean)


def normalize_ticker(raw: str | None) -> str | None:
    """Return the canonical symbol for `raw`, or None if it's not in the known universe."""
    if not raw:
        return None
    table = _lookup()
    for candidate in _candidates(raw):
        if candidate in table:
            return table[candidate]
    return None
