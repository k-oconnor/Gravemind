"""Local artifact bindings; datasets/checkpoints remain outside Git."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def local_paths(root=None):
    root = Path(root) if root is not None else ROOT
    path = root/'artifacts/local_paths.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def resolve_artifact(path, root=None):
    root = Path(root) if root is not None else ROOT
    value = Path(path)
    if value.is_absolute():
        return value
    if value.parts and value.parts[0] == 'data':
        paths = local_paths(root)
        directory = Path(os.environ.get('GRAVEMIND_DATA_ROOT') or paths.get('data_root') or root/'data')
        if not directory.is_absolute():
            directory = root/directory
        return directory.joinpath(*value.parts[1:])
    return root/value


def resolve_run(run_id=None, root=None):
    root = Path(root) if root is not None else ROOT
    registry = json.loads((root/'artifacts/runs.json').read_text(encoding='utf-8'))
    run_id = run_id or registry['current']
    entry = registry['runs'][run_id]
    if entry['location'] == 'legacy':
        paths = local_paths(root)
        if not paths.get('legacy_runs_root'):
            raise FileNotFoundError('Set legacy_runs_root in artifacts/local_paths.json to locate this historical run')
        return Path(paths['legacy_runs_root'])/entry['directory']
    return root/'results'/entry['directory']
