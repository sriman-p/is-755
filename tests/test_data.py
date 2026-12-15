"""Data integrity and information-boundary tests, independent of model code."""

import copy
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from is755_motion.data import build_examples, crc32c, iter_tfrecord, parse_scenario, prepare


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/raw/motion_data_one_scenario.tfrecord"


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIXTURE.exists():
            raise unittest.SkipTest("Public test fixture absent; run `python scripts/fetch_fixtures.py` or `python scripts/reproduce_final.py`.")
        cls.scenario = parse_scenario(next(iter_tfrecord(FIXTURE)))

    def test_crc32c_known_vector_and_corruption(self):
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)
        data = bytearray(FIXTURE.read_bytes())
        data[25] ^= 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.tfrecord"
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "CRC32C"):
                list(iter_tfrecord(path))

    def test_fixture_fields_and_metric_coordinates(self):
        scene = self.scenario
        self.assertEqual(scene["scenario_id"], "637f20cafde22ff8")
        self.assertEqual(len(scene["tracks"]), 83)
        self.assertEqual(len(scene["timestamps"]), 91)
        rows, audit = build_examples(scene)
        self.assertEqual(audit["eligible_targets"], 23)
        self.assertEqual(len(rows), 92)
        for row in rows:
            gap = row["gap_steps"]
            self.assertEqual(row["target_valid"].sum(), 21)
            self.assertEqual(row["reconstruction_valid"].sum(), gap)
            np.testing.assert_allclose(row["target"][40-gap, :2], 0, atol=1e-7)
            np.testing.assert_allclose(row["target"][40-gap, 4:], [0, 1], atol=1e-6)
            self.assertTrue((row["target"][~row["target_valid"]] == 0).all())
            self.assertTrue((row["neighbors"][~row["neighbors_valid"]] == 0).all())

    def test_hidden_target_and_future_neighbor_values_do_not_change_inputs(self):
        original, _ = build_examples(self.scenario)
        target_id = original[3]["target_ids"]  # 2 s gap; last visible index20.
        changed = copy.deepcopy(self.scenario)
        for track in changed["tracks"]:
            if track["id"] == target_id:
                track["states"][21:, :4] += 10000
            else:
                track["states"][41:, :4] -= 10000
                track["valid"][41:] = False
        modified, _ = build_examples(changed)
        a = next(row for row in original if row["target_ids"] == target_id and row["gap_steps"] == 20)
        b = next(row for row in modified if row["target_ids"] == target_id and row["gap_steps"] == 20)
        for key in ["target", "target_valid", "neighbors", "neighbors_valid", "neighbor_ids", "maps", "map_valid", "center", "rotation", "anchor_velocity"]:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        self.assertFalse(np.array_equal(a["future"], b["future"]))

    def test_no_future_only_neighbor_selection(self):
        scene = copy.deepcopy(self.scenario)
        new = copy.deepcopy(scene["tracks"][0])
        new["id"] = 987654
        new["type"] = 2
        new["valid"][:41] = False
        new["states"][:, :2] = 0
        scene["tracks"].append(new)
        rows, _ = build_examples(scene)
        self.assertTrue(all(987654 not in row["neighbor_ids"] for row in rows))

    def test_external_data_requires_nonoverlapping_source_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "group-map"):
                prepare([FIXTURE], Path(tmp) / "data.npz")
            groups = {"a": {"group_id": "source", "split": "train"},
                      "b": {"group_id": "source", "split": "test"}}
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                prepare([FIXTURE], Path(tmp) / "data.npz", group_map=groups)


if __name__ == "__main__":
    unittest.main()
