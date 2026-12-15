"""Scientific reporting must preserve independent units and matched repetitions."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_experiments import aggregate, paired_bootstrap, METRICS


def row(scene="a",model="learned_gru",seed=0,error=1.):
    result=dict(scenario_id=scene,target_id="1",group_id="same-source",model=model,seed=seed,gap_seconds=1.,gap_end_error=error)
    for key in METRICS:result.setdefault(key,error)
    return result


def test_seed_repeats_do_not_inflate_examples():
    result=aggregate([row(seed=s) for s in range(3)],["model","gap_seconds"])[0]
    assert result["examples"]==1
    assert result["evaluations_including_seeds"]==3
    assert result["seed_count"]==3


def test_bootstrap_clusters_verified_sources_and_preserves_pairing():
    rows=[row(scene=scene,model=model,seed=seed,error=1. if model=="learned_gru" else 2.)
          for scene in ["a","b"] for model in ["learned_gru","distance_gru"] for seed in [0,1,2]]
    result=paired_bootstrap(rows)
    assert result["source_group_clusters"]==1
    assert result["difference"]==-1.
    assert result["ci95"]==[-1.,-1.]
    assert result["seeds_per_model"]=={"learned_gru":3,"distance_gru":3}


def test_incomplete_seed_pair_is_rejected():
    with pytest.raises(ValueError,match="identical fitted seed"):
        paired_bootstrap([row(seed=0),row(seed=1),row(model="distance_gru",seed=0)])
