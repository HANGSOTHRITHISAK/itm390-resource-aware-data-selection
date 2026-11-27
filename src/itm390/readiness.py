# Shared repository paths and validation helpers.

import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


# Check exact integer type so boolean settings cannot pass as token counts or limits.
def integer(value, name, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{name}: expected integer" + (f" >= {minimum}" if minimum is not None else ""))


# Require the complete expected field set when checking a saved configuration.
def exact_keys(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{name}: expected fields {sorted(keys)}")


# Check the format of a SHA-256 digest stored as lowercase hexadecimal.
def sha(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name}: expected SHA-256")


# Create a new JSON artifact, raising if a previous run already wrote this path.
def write_new(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")