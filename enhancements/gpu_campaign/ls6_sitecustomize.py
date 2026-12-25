"""Compatibility for Python 3.10 in the existing Lonestar6 CUDA environment."""

import hashlib
from functools import partial


if not hasattr(hashlib, "file_digest"):
    def file_digest(stream, algorithm):
        digest = hashlib.new(algorithm)
        for block in iter(partial(stream.read, 1024 * 1024), b""):
            digest.update(block)
        return digest

    hashlib.file_digest = file_digest
