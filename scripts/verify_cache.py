"""Verify cached registered WOMD against official MD5 metadata and record CRCs."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

import google.auth
from google.auth.transport.requests import Request

from is755_motion.data import iter_tfrecord


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    args = parser.parse_args()
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
    credentials.refresh(Request())
    metadata = {}
    for prefix in ["uncompressed/scenario/training/", "uncompressed/scenario/validation/", "uncompressed/scenario/training_20s/"]:
        page_token = None
        while True:
            query = {"prefix": prefix, "maxResults": "1000", "fields": "items(name,size,md5Hash,generation),nextPageToken"}
            if page_token:
                query["pageToken"] = page_token
            url = "https://storage.googleapis.com/storage/v1/b/waymo_open_dataset_motion_v_1_3_1/o?" + urllib.parse.urlencode(query)
            request = urllib.request.Request(url, headers={"Authorization": "Bearer " + credentials.token})
            with urllib.request.urlopen(request, timeout=60) as response:
                page = json.load(response)
            metadata.update({obj["name"]: obj for obj in page.get("items", [])})
            page_token = page.get("nextPageToken")
            if not page_token:
                break
    all_files, all_records, all_bytes = 0, 0, 0
    for manifest_path in args.manifests:
        manifest = json.loads(manifest_path.read_text())
        for entry in manifest["files"]:
            path = Path(entry["local_path"])
            remote = metadata[entry["object"]]
            with path.open("rb") as stream:
                actual_md5 = base64.b64encode(hashlib.file_digest(stream, "md5").digest()).decode()
            if path.stat().st_size != int(remote["size"]) or actual_md5 != remote["md5Hash"]:
                raise ValueError(f"Remote size/MD5 mismatch: {path}")
            count = sum(1 for _ in iter_tfrecord(path))
            entry.update(server_md5_verified=True, md5Hash=actual_md5, generation=remote["generation"],
                         tfrecord_all_records_crc32c_verified=True, records=count)
            all_files += 1
            all_records += count
            all_bytes += path.stat().st_size
            if all_files % 5 == 0:
                print(f"Verified {all_files} files / {all_records:,} TFRecord payloads", flush=True)
        manifest["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["records_total"] = sum(entry["records"] for entry in manifest["files"])
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {"files": all_files, "records": all_records, "bytes": all_bytes,
               "gib": all_bytes / 1024**3, "all_remote_md5_verified": True,
               "all_tfrecord_length_and_payload_crc32c_verified": True,
               "verified_at_utc": datetime.now(timezone.utc).isoformat()}
    Path("artifacts/womd_cache_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
