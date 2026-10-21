"""Streaming identities and atomic metadata/checkpoint writes."""
import hashlib
import json
import os
from pathlib import Path
import torch


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_bytes((json.dumps(value, indent=2, allow_nan=False)+'\n').encode('utf-8'))
    temporary.replace(path)


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
