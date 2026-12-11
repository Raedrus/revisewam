"""Regression checks for full-pool training against session-level splits."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.world_model.dataset import PoolADataset
from training.world_model.train import full_pool_split


class PublishedSplitTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = {}
        for split, group in (("train", "g1"), ("development", "g2"), ("qualification", "g3")):
            trial = f"trial-{group}"
            directory = self.root / "trials" / trial
            directory.mkdir(parents=True)
            (directory / "record.json").write_text(json.dumps({"trial_id": trial, "session_group": group}))
            self.manifest[split] = [{"session_id": f"s-{group}", "groups": [group], "trial_ids": [trial]}]

    def resolve(self):
        (self.root / "groups.json").write_text(json.dumps(self.manifest))
        return full_pool_split(PoolADataset(self.root), "session_group", .25)

    def test_preserves_published_membership(self):
        train, dev, receipt = self.resolve()
        self.assertEqual(train, {"g1"})
        self.assertEqual(dev, {"g2"})
        self.assertEqual(receipt["trial_ids"]["development"], ["trial-g2"])

    def test_rejects_duplicate_session(self):
        self.manifest["development"][0]["session_id"] = "s-g1"
        with self.assertRaises(ValueError):
            self.resolve()

    def test_rejects_swapped_trial_ids(self):
        self.manifest["development"][0]["trial_ids"] = ["trial-g3"]
        self.manifest["qualification"][0]["trial_ids"] = ["trial-g2"]
        with self.assertRaises(ValueError):
            self.resolve()

    def test_rejects_unlisted_record(self):
        self.manifest["qualification"] = []
        with self.assertRaises(ValueError):
            self.resolve()

    def test_production_requires_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps({"collection_mode": "a"}))
        with self.assertRaises(FileNotFoundError):
            full_pool_split(PoolADataset(self.root), "session_group", .25)
