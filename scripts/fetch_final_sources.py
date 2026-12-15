"""Cache and pin new official training_20s sources for the final experiment.

Defaults to shards 00004 through 00019, excluding the four development-pilot
shards. Approved access and existing ADC are required for first-time metadata
and downloads. A saved manifest freezes object generations and checksums.
"""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import urllib.parse
import urllib.request


BUCKET = "waymo_open_dataset_motion_v_1_3_1"
PREFIX = "uncompressed/scenario/training_20s/"
CAP = 2 * 1024**3
EXTERNAL = {"object": "uncompressed/scenario/validation/validation.tfrecord-00000-of-00150",
            "bytes": 262636608, "md5Hash": "xwE3mLaWOlP26Jd5Hhr8Ow==",
            "sha256": "272260d9e724f429fd41ede3bbbb4776a6eb08aa419486317f6a2896205d3e18",
            "generation": "1760568030494990"}


def checksums(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            sha.update(chunk); md5.update(chunk)
    return sha.hexdigest(), base64.b64encode(md5.digest()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/registered/training_20s"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/final_sources_download.json"))
    args = parser.parse_args()
    credentials = None
    def request(url):
        nonlocal credentials
        if credentials is None:
            import google.auth
            from google.auth.transport.requests import Request
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
            credentials.refresh(Request())
        return urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer " + credentials.token}), timeout=60)
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text())
    else:
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode({"prefix": PREFIX, "maxResults": "20", "fields": "items(name,size,md5Hash,generation)"})
        with request(url) as response:
            objects = {item["name"]: item for item in json.load(response)["items"]}
        files = []
        for index in range(4, 20):
            name = PREFIX + f"training_20s.tfrecord-{index:05d}-of-01000"
            obj = objects[name]
            files.append({"object": name, "bytes": int(obj["size"]), "md5Hash": obj["md5Hash"],
                          "generation": obj["generation"]})
        manifest = {"bucket": BUCKET, "purpose": "new final-experiment source cohort; pilot shards00000-00003 excluded",
                    "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "files": files}
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest.setdefault("external_source", dict(EXTERNAL))
    download_items = manifest["files"] + [manifest["external_source"]]
    if len(manifest["files"]) != 16 or sum(item["bytes"] for item in download_items) > CAP:
        raise ValueError("Expected sixteen frozen official sources plus reserved external file within 2 GiB")
    args.output.mkdir(parents=True, exist_ok=True)
    transferred = 0
    for item in download_items:
        directory = args.output.parent / "validation" if "/validation/" in item["object"] else args.output
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / Path(item["object"]).name
        if path.is_file() and path.stat().st_size == item["bytes"]:
            sha, md5 = checksums(path)
            if md5 == item["md5Hash"] and ("sha256" not in item or sha == item["sha256"]):
                item.update(local_path=str(path.resolve()), sha256=sha, server_md5_verified=True)
                print(json.dumps({"file": path.name, "status": "cached_verified"}), flush=True)
                continue
        if shutil.disk_usage(args.output).free < item["bytes"] + 5 * 1024**3:
            raise RuntimeError("Keep at least 5 GiB free after downloading")
        url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(item['object'], safe='/')}?generation={item['generation']}"
        temporary = path.with_name(path.name + ".download")
        size = 0
        try:
            with request(url) as response, temporary.open("wb") as stream:
                while chunk := response.read(4 * 1024 * 1024):
                    size += len(chunk)
                    if size > item["bytes"] or transferred + size > CAP:
                        raise ValueError("Response exceeded frozen download cap")
                    stream.write(chunk)
            sha, md5 = checksums(temporary)
            if size != item["bytes"] or md5 != item["md5Hash"] or ("sha256" in item and sha != item["sha256"]):
                raise ValueError("Official frozen object failed size/checksum verification")
            temporary.replace(path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        transferred += size
        item.update(local_path=str(path.resolve()), sha256=sha, server_md5_verified=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"file": path.name, "status": "downloaded_verified", "bytes": size}), flush=True)
    manifest.update(status="download_complete", bytes=sum(item["bytes"] for item in manifest["files"]),
                    bytes_including_external=sum(item["bytes"] for item in download_items),
                    verified_at_utc=datetime.now(timezone.utc).isoformat())
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "final_sources_ready", "files": len(download_items), "bytes_including_external": manifest["bytes_including_external"], "bytes_transferred_this_run": transferred}))


if __name__ == "__main__":
    main()
