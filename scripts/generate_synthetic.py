#!/usr/bin/env python3
"""Generate an explicitly synthetic engineering stress test, never WOMD evidence.

Independent scenes contain one target, two traffic-correlated agents, and up to six
distractors. Shared turn/brake commands make neighbor evidence potentially useful
by construction. This deliberately favorable setup tests the implementation, not
the frequency or predictability of real driving interactions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def simulate(rng, count=9):
    steps = 91
    times = np.arange(steps) * 0.1
    speed0 = rng.uniform(3, 14)
    kind = rng.choice(["straight", "braking", "turning"])
    onset = rng.uniform(2.0, 3.7)
    acceleration = -rng.uniform(1, 3) if kind == "braking" else rng.uniform(-.12, .12)
    yaw = rng.choice([-1, 1]) * rng.uniform(.08, .25) if kind == "turning" else 0.
    paths = np.zeros((count, steps, 6), np.float32)
    present = np.ones((count, steps), bool)
    for agent in range(count):
        correlated = agent < 3
        v0 = max(0.2, speed0 + rng.normal(0, .5)) if correlated else rng.uniform(0, 16)
        onset_a = onset + rng.uniform(-.25, .25) if correlated else rng.uniform(1, 6)
        acc = acceleration + rng.normal(0, .08) if correlated else rng.uniform(-1.5, .5)
        turn = yaw + rng.normal(0, .003) if correlated else rng.uniform(-.15, .15)
        if kind == "straight" and correlated:
            turn = 0.
        x, y = (0., 0.) if agent == 0 else (rng.uniform(-22, 24), rng.choice([-1, 1])*rng.uniform(2.5, 10))
        heading = rng.normal(0, .025) if correlated else rng.uniform(-.5, .5)
        for t in range(steps):
            elapsed = max(0., times[t] - onset_a)
            speed = max(0., v0 + acc * elapsed)
            angle = heading + turn * elapsed
            vx, vy = speed * np.cos(angle), speed * np.sin(angle)
            paths[agent, t] = (x, y, vx, vy, np.sin(angle), np.cos(angle))
            x += vx * .1
            y += vy * .1
        if agent >= 3:
            # Some distractors first become visible during the gap. The chosen
            # frozen neighbor cohort must exclude them before their first state.
            first = int(rng.choice([0, 0, 0, 22, 32, 42]))
            present[agent, :first] = False
            present[agent] &= rng.random(steps) > .04
    return paths, present, str(kind)


def generate(output: Path, seed=755, n_train=160, n_val=40, n_test=60):
    rng = np.random.default_rng(seed)
    records = []
    for split, n in [("train", n_train), ("val", n_val), ("test", n_test)]:
        for scene in range(n):
            paths, present, motion = simulate(rng)
            for gap in [0, 5, 10, 20]:
                anchor = 40 - gap
                origin = paths[0, anchor, :2].copy()
                sn, cs = paths[0, anchor, 4:6]
                rot = np.array([[cs, -sn], [sn, cs]], dtype=np.float32)
                local = paths.copy()
                local[..., :2] = (local[..., :2] - origin) @ rot
                local[..., 2:4] = local[..., 2:4] @ rot
                oldsin, oldcos = local[..., 4].copy(), local[..., 5].copy()
                local[..., 4], local[..., 5] = oldsin*cs-oldcos*sn, oldcos*cs+oldsin*sn
                target = np.zeros((41, 6), np.float32)
                target_valid = np.zeros(41, bool)
                target_valid[anchor-20:anchor+1] = True
                target[target_valid] = local[0, :41][target_valid]
                eligible = np.flatnonzero(present[1:, anchor]) + 1
                eligible = sorted(eligible, key=lambda a: np.linalg.norm(local[a, anchor, :2]))[:8]
                neighbors = np.zeros((41, 8, 6), np.float32)
                neighbors_valid = np.zeros((41, 8), bool)
                for k, a in enumerate(eligible):
                    # Start at the target history window; never reveal future.
                    valid = present[a, :41].copy()
                    valid[:anchor-20] = False
                    neighbors_valid[:, k] = valid
                    neighbors[valid, k] = local[a, :41][valid]
                maps = np.zeros((32, 4), np.float32)
                map_valid = np.ones(32, bool)
                # Straight local lanes are known scene geometry; no path labels.
                global_map = np.array([(x, y) for y in [-4, 0, 4, 8] for x in np.linspace(-30, 70, 8)], np.float32)
                maps[:, :2] = (global_map - origin) @ rot
                maps[:, 2:4] = np.array([1., 0.], np.float32) @ rot
                reconstruction = np.zeros((20, 2), np.float32)
                reconstruction_valid = np.arange(20) < gap
                reconstruction[:gap] = local[0, anchor+1:41, :2]
                records.append(dict(target=target, target_valid=target_valid,
                    neighbors=neighbors, neighbors_valid=neighbors_valid,
                    maps=maps, map_valid=map_valid, reconstruction=reconstruction,
                    reconstruction_valid=reconstruction_valid, future=local[0, 41:71, :2],
                    gap_steps=np.int64(gap), anchor_velocity=local[0, anchor, 2:4],
                    relative_times=(np.arange(71, dtype=np.float32)-anchor)*.1,
                    group_ids=f"synthetic-{seed}-{split}-{scene:05d}",
                    scenario_ids=f"synthetic-{seed}-{split}-{scene:05d}", target_ids=np.int64(0),
                    split=split, motion=motion, source_kind="synthetic"))
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.asarray([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(output, **arrays)
    manifest = dict(source_kind="synthetic", seed=seed,
        scenes={"train":n_train,"val":n_val,"test":n_test}, examples=len(records),
        gaps_seconds=[0,.5,1,2],sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        warning="Engineering stress test with constructed correlated motion; not WOMD or a real-world generalization result.",
        generator="scripts/generate_synthetic.py", neighbor_policy="Nearest at last observed target state; frozen cohort; validity mask at each step.")
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/synthetic.npz"))
    parser.add_argument("--seed", type=int, default=755)
    parser.add_argument("--train-scenes", type=int, default=160)
    parser.add_argument("--val-scenes", type=int, default=40)
    parser.add_argument("--test-scenes", type=int, default=60)
    args=parser.parse_args()
    generate(args.output,args.seed,args.train_scenes,args.val_scenes,args.test_scenes)
