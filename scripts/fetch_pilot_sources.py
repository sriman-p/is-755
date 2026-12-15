"""Fetch the exact four registered WOMD sources used by the real pilot.

Approved Waymo access and existing Google ADC are needed only for missing or
invalid inputs. Frozen object generations, lengths, MD5, and SHA-256 values are
checked. The script does not log in, accept terms, or store credentials.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import urllib.error
import urllib.parse
import urllib.request


BUCKET = "waymo_open_dataset_motion_v_1_3_1"
PREFIX = "uncompressed/scenario/training_20s/"
SOURCES = (
    {"name": "training_20s.tfrecord-00000-of-01000", "bytes": 94580752,
     "md5": "HMuWFRWmcyPWg1jtA6+SGA==",
     "sha256": "7e4162b2eff3e597124e13405d3a783976453865aba0021dc1416ea904432a6f",
     "generation": "1760568188013947"},
    {"name": "training_20s.tfrecord-00001-of-01000", "bytes": 98219608,
     "md5": "8i1lH1aRjeOAWCKIdMQLpg==",
     "sha256": "37868a008a384aa70172be3521035b33051f5dfafa0ebd0b56305a1685ee29dc",
     "generation": "1760568192941259"},
    {"name": "training_20s.tfrecord-00002-of-01000", "bytes": 83271546,
     "md5": "Ki36h4hrsOYCvlDN8+J6Tw==",
     "sha256": "b2a9b9cf333223940d2e416f8c466659b124e18affac08bac90c51373c8c93b4",
     "generation": "1760568199282391"},
    {"name": "training_20s.tfrecord-00003-of-01000", "bytes": 101010883,
     "md5": "4+Hs49Ip350qlREBo8v6Pg==",
     "sha256": "faae7830ec3dcef6553b4cae94c3060de5de49179bb0d02141ed449f6c150f99",
     "generation": "1760568191738221"},
)
MAX_BYTES = 400_000_000


def file_matches(path, source):
    if not path.is_file() or path.stat().st_size != source["bytes"]:
        return False
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest() == source["sha256"] and base64.b64encode(md5.digest()).decode() == source["md5"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/registered/training_20s")
    args = parser.parse_args()
    if sum(source["bytes"] for source in SOURCES) > MAX_BYTES:
        raise ValueError("Frozen source list exceeds the 400 MB transfer cap")
    args.output.mkdir(parents=True, exist_ok=True)
    credentials = None
    cached, downloaded, transferred = 0, 0, 0
    for source in SOURCES:
        path = args.output / source["name"]
        if file_matches(path, source):
            cached += 1
            print(json.dumps({"file": source["name"], "status": "cached_verified"}), flush=True)
            continue
        if shutil.disk_usage(args.output).free < source["bytes"] + 1024**3:
            raise RuntimeError("Insufficient disk: keep at least 1 GiB free after downloading")
        if credentials is None:
            try:
                import google.auth
                from google.auth.transport.requests import Request
                credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
                credentials.refresh(Request())
            except Exception:
                raise RuntimeError("Authorized Google ADC is required for uncached sources. Complete normal Google Cloud authorization with the account approved for WOMD. No credentials were printed or saved by this script.") from None
        object_name = PREFIX + source["name"]
        url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(object_name, safe='/')}?generation={source['generation']}"
        partial = path.with_name(path.name + ".download")
        request = urllib.request.Request(url, headers={"Authorization": "Bearer " + credentials.token})
        size = 0
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as stream:
                while chunk := response.read(4 * 1024 * 1024):
                    size += len(chunk)
                    if size > source["bytes"] or transferred + size > MAX_BYTES:
                        raise ValueError("Response exceeded the frozen size/transfer cap")
                    stream.write(chunk)
            if not file_matches(partial, source):
                raise ValueError("Downloaded source failed frozen size, MD5, or SHA-256 verification")
            partial.replace(path)
        except urllib.error.HTTPError as error:
            partial.unlink(missing_ok=True)
            if error.code in (401, 403):
                raise RuntimeError(f"Official GCS returned HTTP {error.code}: use an account already authorized for WOMD. This script does not bypass restrictions or accept dataset terms.") from None
            raise RuntimeError(f"Official frozen object request failed with HTTP {error.code}; existing cached inputs were retained") from None
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        downloaded += 1
        transferred += size
        print(json.dumps({"file": source["name"], "status": "downloaded_verified", "bytes": size}), flush=True)
    print(json.dumps({"status": "pilot_sources_ready", "cached_files": cached,
                      "downloaded_files": downloaded, "bytes_downloaded": transferred,
                      "total_source_bytes": sum(source["bytes"] for source in SOURCES)}))


if __name__ == "__main__":
    main()
