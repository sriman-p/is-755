"""Release gate: screen final raw records against pilot/design source records.

Exact Scenario IDs and shared moving trajectories are checked. Only development
records are indexed during this additional screen; the existing final-to-final
audit remains separate. No prediction error or model performance is read.
"""

import argparse
import hashlib
import json
from pathlib import Path

from is755_motion.data import iter_tfrecord, parse_scenario
from is755_motion.overlap import TrajectoryOverlapAudit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path,default=Path("data/registered"))
    parser.add_argument("--fixtures-dir",type=Path,default=Path("data/raw"))
    parser.add_argument("--final-source-manifest",type=Path,default=Path("artifacts/final_sources_download.json"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/development_overlap_release_gate.json"))
    args=parser.parse_args()
    paths=[]
    for i in range(4):
        paths.append((args.raw_dir/"training_20s"/f"training_20s.tfrecord-{i:05d}-of-01000","development","development"))
    for name in ["motion_data_one_scenario.tfrecord","womd_scenario_input.tfrecord"]:
        paths.append((args.fixtures_dir/name,"development_fixture","development"))
    manifest=json.loads(args.final_source_manifest.read_text())
    for source in manifest["files"]:
        paths.append((args.raw_dir/"training_20s"/Path(source["object"]).name,"final_train20s",None))
    paths.append((args.raw_dir/"validation"/"validation.tfrecord-00000-of-00150","final_external9s","test"))
    audit=TrajectoryOverlapAudit()
    dev_ids={}
    sources=[];excluded=[];exact=[]
    for path,cohort,fixed_split in paths:
        with path.open("rb") as stream:sha=hashlib.file_digest(stream,"sha256").hexdigest()
        development=fixed_split=="development"
        scanned=valid=0
        for scanned,payload in enumerate(iter_tfrecord(path),start=1):
            try:scene=parse_scenario(payload,include_map=False)
            except ValueError as error:
                if "timestamp/track length mismatch" not in str(error):raise
                excluded.append({"source":str(path),"record_index":scanned-1,"reason":str(error)});continue
            sid=scene["scenario_id"]
            split=fixed_split
            if split is None:
                draw=int(hashlib.sha256(f"7552026:split:{sid}".encode()).hexdigest()[:16],16)/16**16
                split="train" if draw<.8 else "val"
            index=audit.add(scene,cohort,split,register=development)
            if development:dev_ids.setdefault(sid,[]).append(index)
            elif sid in dev_ids:
                for dev_index in dev_ids[sid]:
                    audit.union(index,dev_index)
                    exact.append({"development":audit.records[dev_index],"final":audit.records[index]})
            valid+=1
        sources.append({"path":str(path),"cohort":cohort,"sha256":sha,"records_scanned":scanned,"valid_records":valid,"all_tfrecord_crc32c_verified":True})
        print(f"Screened {path.name}: {valid} valid records ({cohort})",flush=True)
    groups,quarantined,summary=audit.finish()
    # Existing final-to-final edges are covered by the frozen base audit. This
    # release gate quarantines only components touching a development record.
    development_components={audit.find(i) for i,r in enumerate(audit.records) if r["split"]=="development"}
    final_matches=[r for i,r in enumerate(audit.records) if r["split"]!="development" and audit.find(i) in development_components]
    development_matches=[r for i,r in enumerate(audit.records) if r["split"]=="development" and any(audit.find(i)==audit.find(j) for j,v in enumerate(audit.records) if v["split"]!="development")]
    final_evidence=[edge for edge in summary["evidence"] if edge["left"]["split"]=="development" and edge["right"]["split"]!="development"]
    dataset_hashes=[]
    for name in ["womd_final_train.npz","womd_final_external.npz"]:
        path=Path("data/processed")/name
        with path.open("rb") as stream:sha=hashlib.file_digest(stream,"sha256").hexdigest()
        dataset_hashes.append({"path":str(path),"sha256":sha})
    output={"release_status":"cleared" if not final_matches else "quarantine_required_new_version",
            "model_performance_read":False,"source_files":sources,"excluded_malformed_records":excluded,
            "development_valid_records":sum(s["valid_records"] for s in sources if s["cohort"].startswith("development")),
            "final_valid_records":sum(s["valid_records"] for s in sources if s["cohort"].startswith("final")),
            "exact_scenario_id_matches":exact,"trajectory_matches_against_development":final_evidence,
            "matched_final_records_requiring_quarantine":final_matches,"matched_development_records":development_matches,
            "screening_method":summary["method"],"signature_keys":summary["signature_keys"],
            "frozen_final_dataset_hashes":dataset_hashes,
            "existing_final_to_final_audit":"data/processed/womd_final.overlap.json",
            "scope":"All four old training_20s pilot shards and both official fixtures versus all new fit/tune and reserved external sources",
            "limitations":summary["limitations"]+[
                "Negative screening is not proof of independent source provenance.",
                "Initial first-record counts/duration metadata from a regular training record and the reserved external file was inspected before the pilot; no external prediction errors or model-selection scores were used.",
                "Unseen external refers to exclusion from model fitting/model selection, not absence of necessary preprocessing or provenance inspection."]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({key:output[key] for key in ["release_status","development_valid_records","final_valid_records","exact_scenario_id_matches","matched_final_records_requiring_quarantine"]},indent=2))


if __name__=="__main__":main()
