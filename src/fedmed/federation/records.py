"""Typed reads from Flower's records, whose values are loosely typed unions.

A wrong type means a message was built wrongly, so it fails loudly here rather
than as a confusing error further on.
"""

from collections.abc import Mapping


def integer(record: Mapping[str, object], key: str) -> int:
    value = record[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{key!r} should be an int, got {value!r}")
    return value


def number(record: Mapping[str, object], key: str) -> float:
    value = record[key]
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{key!r} should be a number, got {value!r}")
    return float(value)
