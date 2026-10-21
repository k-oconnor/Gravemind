import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from gravemind.artifacts import resolve_artifact,resolve_run


class ArtifactTests(unittest.TestCase):
    def test_default_paths_stay_in_repository(self):
        with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,{},clear=True):
            root=Path(temp)
            self.assertEqual(resolve_artifact('data/bundle/train.bin',root),root/'data/bundle/train.bin')
            self.assertEqual(resolve_artifact('results/run/last.pt',root),root/'results/run/last.pt')

    def test_external_data_and_environment_override(self):
        with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,{},clear=True):
            root=Path(temp)
            (root/'artifacts').mkdir()
            (root/'artifacts/local_paths.json').write_text(json.dumps(dict(data_root=str(root/'external'))))
            self.assertEqual(resolve_artifact('data/bundle/train.bin',root),root/'external/bundle/train.bin')
            with patch.dict(os.environ,dict(GRAVEMIND_DATA_ROOT=str(root/'override'))):
                self.assertEqual(resolve_artifact('data/bundle/train.bin',root),root/'override/bundle/train.bin')

    def test_absolute_checkpoint_is_not_rebased(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'last.pt'
            self.assertEqual(resolve_artifact(path,Path(temp)/'new'),path)

    def test_legacy_run_requires_explicit_local_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'artifacts').mkdir()
            (root/'artifacts/runs.json').write_text(json.dumps(dict(current='x',runs=dict(x=dict(location='legacy',directory='run')))))
            with self.assertRaises(FileNotFoundError):
                resolve_run(root=root)
            (root/'artifacts/local_paths.json').write_text(json.dumps(dict(legacy_runs_root=str(root/'external'))))
            self.assertEqual(resolve_run(root=root),root/'external/run')
