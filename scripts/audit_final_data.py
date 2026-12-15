"""Verify final source boundaries, masked inputs, metadata and context controls."""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    prefix=Path("data/processed/womd_final")
    loaded={split:np.load(str(prefix)+f"_{split}.npz") for split in ["train","external"]}
    groups=[set(loaded["train"]["group_ids"][loaded["train"]["split"]==split]) for split in ["train","val"]]
    groups.append(set(loaded["external"]["group_ids"]))
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i+1,3))
    output={"fit_tune_external_groups_disjoint":True,"datasets":[],"checks":[]}
    for split,arrays in loaded.items():
        path=Path(str(prefix)+f"_{split}.npz")
        manifest=json.loads(path.with_suffix(".manifest.json").read_text())
        assert (arrays["target_valid"].sum(axis=1)==21).all()
        assert (arrays["reconstruction_valid"].sum(axis=1)==arrays["gap_steps"]).all()
        assert arrays["target_valid"][:,20].all()
        assert not arrays["target"][~arrays["target_valid"]].any()
        assert not arrays["neighbors"][~arrays["neighbors_valid"]].any()
        np.testing.assert_allclose(np.linalg.norm(arrays["target"][:,20,2:4],axis=1),arrays["speed_at_index20"],atol=1e-5,rtol=1e-5)
        assert np.isclose(arrays["sample_weight"][arrays["gap_steps"]==10].sum(),manifest["all_eligible_targets"])
        for sid,tid in set(zip(arrays["scenario_ids"],arrays["target_ids"])):
            mask=(arrays["scenario_ids"]==sid)&(arrays["target_ids"]==tid)
            assert set(arrays["gap_steps"][mask])=={0,5,10,20}
            assert len(set(arrays["group_ids"][mask]))==len(set(arrays["split"][mask]))==1
        for variant in ["", "_context16_32", "_context8_64", "_context16_64"]:
            variant_path=Path(str(prefix)+variant+f"_{split}.npz")
            with variant_path.open("rb") as stream:
                sha=hashlib.file_digest(stream,"sha256").hexdigest()
            output["datasets"].append({"path":str(variant_path),"sha256":sha,"bytes":variant_path.stat().st_size})
        context=np.load(str(prefix)+f"_context16_64_{split}.npz")
        for key in arrays.files:
            value=context[key]
            if key in ["neighbors","neighbors_valid"]:value=value[:,:,:8]
            elif key=="neighbor_ids":value=value[:,:8]
            elif key in ["maps","map_valid"]:value=value[:,:32]
            np.testing.assert_array_equal(arrays[key],value,err_msg=key)
        output["checks"].append({"split":split,"examples":len(arrays["target"]),"all_four_masks_grouped":True,
                                  "hidden_target_and_invalid_neighbor_inputs_zero":True,"index20_observed_in_all_masks":True,
                                  "inverse_inclusion_weights_cover_eligible_vehicle_count":True,
                                  "larger_context_prefix_exactly_matches_all_primary_arrays":True})
    gate_path=Path("artifacts/development_overlap_release_gate.json")
    if gate_path.exists():
        gate=json.loads(gate_path.read_text())
        assert gate["release_status"]=="cleared", "Development overlap requires new quarantined dataset versions before release"
        hashes={entry["path"]:entry["sha256"] for entry in output["datasets"]}
        assert all(hashes.get(entry["path"])==entry["sha256"] for entry in gate["frozen_final_dataset_hashes"])
        output["development_overlap_release_gate"]={"artifact":str(gate_path),"status":gate["release_status"],
                                                    "development_valid_records":gate["development_valid_records"],
                                                    "final_valid_records":gate["final_valid_records"],
                                                    "matched_final_records":len(gate["matched_final_records_requiring_quarantine"])}
    else:
        output["development_overlap_release_gate"]={"status":"not_run"}
    Path("artifacts/final_data_verification.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({"status":"verified","datasets":len(output["datasets"]),"checks":output["checks"]},indent=2))


if __name__=="__main__":main()
