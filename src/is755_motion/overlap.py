"""Conservative shared-trajectory screening for serialized source records.

Grouping is a leakage screen, not proof that unmatched driving records are
independent. Only up to twelve ID-hash-selected moving tracks are indexed.
Candidate matches require three tracks, each with three state matches at a
common time-index offset. Coordinates/velocities are quantized to 1 cm/1 cm/s.
"""

from collections import Counter, defaultdict
import hashlib
import struct

import numpy as np


class TrajectoryOverlapAudit:
    def __init__(self):
        self.registry = {}
        self.records = []
        self.parent = []
        self.evidence = []

    def find(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max(left, right)] = min(left, right)

    def add(self, scene, cohort, split, register=True):
        index = len(self.records)
        sid = scene["scenario_id"]
        self.records.append({"scenario_id": sid, "cohort": cohort, "split": split})
        self.parent.append(index)
        moving = [track for track in scene["tracks"] if np.any(track["valid"] & (np.linalg.norm(track["states"][:, 2:4], axis=1) >= 1))]
        moving.sort(key=lambda track: hashlib.sha256(f"overlap-track:{track['id']}".encode()).digest())
        signatures, matches = {}, defaultdict(Counter)
        for track in moving[:12]:
            eligible = np.flatnonzero(track["valid"] & (np.linalg.norm(track["states"][:, 2:4], axis=1) >= 1))
            for time_index in eligible:
                values = tuple(int(round(float(value) * 100)) for value in track["states"][time_index, :4])
                key = hashlib.blake2b(struct.pack("<5q", int(track["id"]), *values), digest_size=8).digest()
                if key in self.registry:
                    previous, previous_time, previous_track = self.registry[key]
                    if previous != index:
                        matches[(previous, int(time_index) - previous_time)][previous_track] += 1
                if register:
                    signatures.setdefault(key, (index, int(time_index), int(track["id"])))
        linked = set()
        for (previous, offset), counts in matches.items():
            tracks = {int(track_id): int(count) for track_id, count in counts.items() if count >= 3}
            if len(tracks) >= 3 and previous not in linked:
                linked.add(previous)
                self.union(index, previous)
                self.evidence.append({"left": self.records[previous], "right": self.records[index],
                                      "time_index_offset": offset, "matching_moving_track_state_counts": tracks})
        for key, value in signatures.items():
            self.registry.setdefault(key, value)
        return index

    def finish(self):
        components = defaultdict(list)
        for index in range(len(self.records)):
            components[self.find(index)].append(index)
        groups, quarantined = {}, set()
        for members in components.values():
            label = "source-component:" + min(self.records[index]["scenario_id"] for index in members)
            splits = {self.records[index]["split"] for index in members}
            if len(splits) > 1:
                quarantined.update(members)
            for index in members:
                groups[index] = label
        summary = {"records_screened": len(self.records), "signature_keys": len(self.registry),
                   "connected_components": len(components),
                   "components_with_multiple_records": sum(len(members) > 1 for members in components.values()),
                   "records_quarantined_for_cross_split_components": len(quarantined),
                   "quarantined_records": [self.records[index] for index in sorted(quarantined)],
                   "evidence": self.evidence,
                   "method": "Up to12 ID-hash-selected tracks moving>=1m/s per record; shared track IDs and positions/velocities quantized to0.01; >=3 tracks with>=3 matches each at a common state-index offset",
                   "scope": "All available raw states are used for overlap provenance only; these fingerprints are never model features or target-selection scores",
                   "limitations": ["A negative match result does not establish independence; sparse/static scenes, differing IDs, map origins, label revisions, and track sampling can hide dependence.",
                                   "Same-location records with nearly identical moving trajectories may be conservatively merged.",
                                   "Clustered external windows are evaluated as repeated observations within groups, not independent examples."]}
        return groups, quarantined, summary
