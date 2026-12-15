import unittest

import numpy as np

from is755_motion.overlap import TrajectoryOverlapAudit


def scene(sid, offset=0, shift=0, tracks=3):
    out = []
    for tid in range(tracks):
        states = np.zeros((60, 6))
        states[:, 0] = np.arange(60) * .5 + tid * 10 + offset + shift * .5
        states[:, 1] = tid * 4 + offset
        states[:, 2] = 5
        states[:, 5] = 1
        out.append({"id": tid, "type": 1, "states": states, "valid": np.ones(60, bool)})
    return {"scenario_id": sid, "tracks": out}


class OverlapTests(unittest.TestCase):
    def test_shared_trajectories_at_offset_cluster_and_quarantine_cross_split(self):
        audit = TrajectoryOverlapAudit()
        audit.add(scene("original"), "train20s", "train")
        audit.add(scene("window", shift=8), "external9s", "test")
        groups, quarantined, summary = audit.finish()
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(quarantined, {0, 1})
        self.assertEqual(len(summary["evidence"]), 1)

    def test_same_split_overlap_stays_grouped_without_quarantine(self):
        audit = TrajectoryOverlapAudit()
        audit.add(scene("a"), "external9s", "test")
        audit.add(scene("b", shift=5), "external9s", "test")
        groups, quarantined, _ = audit.finish()
        self.assertEqual(groups[0], groups[1])
        self.assertFalse(quarantined)

    def test_track_id_reuse_in_other_coordinates_does_not_merge(self):
        audit = TrajectoryOverlapAudit()
        audit.add(scene("a"), "train20s", "train")
        audit.add(scene("b", offset=1000), "external9s", "test")
        groups, quarantined, _ = audit.finish()
        self.assertNotEqual(groups[0], groups[1])
        self.assertFalse(quarantined)

    def test_one_shared_track_is_insufficient_evidence(self):
        audit = TrajectoryOverlapAudit()
        audit.add(scene("a", tracks=1), "train20s", "train")
        audit.add(scene("b", shift=5, tracks=1), "external9s", "test")
        groups, _, summary = audit.finish()
        self.assertNotEqual(groups[0], groups[1])
        self.assertFalse(summary["evidence"])


if __name__ == "__main__":
    unittest.main()
