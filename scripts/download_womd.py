"""Probe/download a size-capped vector-Scenario subset from official WOMD GCS.

Anonymous access is attempted by default. --adc uses an already authorized
Google Application Default Credentials session, never a pasted access token.
This tool cannot register an account, accept dataset terms, or bypass an access
denial. It writes an access/download manifest even when the bucket is gated.
"""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="waymo_open_dataset_motion_v_1_3_1")
    parser.add_argument("--output", type=Path, default=Path("data/registered"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/womd_access_status.json"))
    parser.add_argument("--max-gib", type=float, default=15, help="Total cap across training and validation files")
    parser.add_argument("--max-files", type=int, default=1000)
    parser.add_argument("--download", action="store_true", help="Actually download listed files; otherwise probe only")
    parser.add_argument("--adc", action="store_true", help="Use already authorized Google ADC; requires google-auth")
    args = parser.parse_args()
    if not args.bucket.startswith("waymo_open_dataset_motion_v_") or "/" in args.bucket:
        raise ValueError("Only official Waymo motion dataset bucket names are supported")
    if not 0 < args.max_gib <= 15 or args.max_files < 1:
        raise ValueError("Choose a positive size cap <=15 GiB and at least one file")
    status = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "bucket": args.bucket, "authentication": "existing ADC" if args.adc else "anonymous",
              "download_requested": args.download, "max_bytes": int(args.max_gib * 1024**3),
              "bytes_downloaded": 0, "probes": [], "files": [],
              "status": "checking", "dataset_terms_accepted_by_tool": False}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.manifest.write_text(json.dumps(status, indent=2) + "\n")

    credentials = None
    if args.adc:
        try:
            import google.auth
            from google.auth.transport.requests import Request
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
            credentials.refresh(Request())
        except Exception as error:
            status.update(status="blocked_authentication", error=f"Existing ADC unavailable: {type(error).__name__}",
                          required_action="Use official Waymo registration and an authorized Google account, then configure ADC. No token was requested or saved.")
            save()
            print(json.dumps(status, indent=2))
            return

    def open_url(url):
        headers = {"User-Agent": "is755-motion-vector-subset/0.1"}
        if credentials is not None:
            headers["Authorization"] = "Bearer " + credentials.token
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)

    def list_objects(split):
        prefix, marker, objects = f"uncompressed/scenario/{split}/", None, []
        while True:
            query = {"prefix": prefix, "max-keys": "1000"}
            if marker:
                query["marker"] = marker
            url = f"https://storage.googleapis.com/{args.bucket}?{urllib.parse.urlencode(query)}"
            try:
                with open_url(url) as response:
                    root = ET.fromstring(response.read(16 * 1024 * 1024))
                    status["probes"].append({"url": url, "http_status": response.status, "operation": "list"})
            except urllib.error.HTTPError as error:
                body = error.read(2048).decode(errors="replace")
                status["probes"].append({"url": url, "http_status": error.code, "operation": "list", "response": body})
                raise
            ns = {"s": "http://doc.s3.amazonaws.com/2006-03-01"}
            contents = root.findall("s:Contents", ns) if root.tag.startswith("{") else root.findall("Contents")
            def value(node, name):
                return node.findtext("s:" + name, namespaces=ns) if root.tag.startswith("{") else node.findtext(name)
            for content in contents:
                name, size = value(content, "Key"), int(value(content, "Size"))
                if name.startswith(prefix) and ".tfrecord" in name and size > 0:
                    objects.append({"object": name, "bytes": size, "etag": value(content, "ETag"), "split": split})
            truncated = value(root, "IsTruncated") == "true"
            if not truncated:
                break
            marker = value(root, "NextMarker") or value(contents[-1], "Key")
        return sorted(objects, key=lambda obj: obj["object"])

    try:
        training = list_objects("training")
        validation = list_objects("validation")
    except urllib.error.HTTPError as error:
        status.update(status="blocked_access" if error.code in (401, 403) else "listing_failed",
                      required_action="Sign in/register through https://waymo.com/open/download/ using an account authorized for this dataset. A 401/403 means current credentials cannot list this bucket; object existence is not established by this denial.")
        save()
        print(json.dumps(status, indent=2))
        return
    except Exception as error:
        status.update(status="listing_failed", error=f"{type(error).__name__}: {error}")
        save()
        print(json.dumps(status, indent=2))
        return
    status["listed_objects"] = {"training": len(training), "validation": len(validation)}
    if not training or not validation:
        status.update(status="no_vector_scenario_objects", required_action="Verify the official release's Scenario prefixes before downloading. Do not substitute unverified mirrors.")
        save()
        print(json.dumps(status, indent=2))
        return
    # Preserve one labeled validation file, then fill the remaining byte cap.
    selected, total = [], 0
    for obj in validation[:1] + training:
        if total + obj["bytes"] <= status["max_bytes"] and len(selected) < args.max_files:
            selected.append(obj)
            total += obj["bytes"]
    status["selected"] = selected
    status["selected_bytes"] = total
    if not args.download:
        status["status"] = "accessible_probe_only"
        save()
        print(json.dumps(status, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < total + 5 * 1024**3:
        status.update(status="insufficient_disk", required_free_bytes=total + 5 * 1024**3)
        save()
        print(json.dumps(status, indent=2))
        return
    try:
        for obj in selected:
            path = args.output / obj["split"] / Path(obj["object"]).name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                # Never silently trust or overwrite a prior partial/unverified file.
                raise FileExistsError(f"Destination exists: {path}; inspect or move it before downloading")
            partial = path.with_suffix(path.suffix + ".partial")
            url = f"https://storage.googleapis.com/{args.bucket}/{urllib.parse.quote(obj['object'], safe='/')}"
            sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
            with open_url(url) as response, partial.open("wb") as stream:
                while chunk := response.read(4 * 1024 * 1024):
                    size += len(chunk)
                    if size > obj["bytes"] or status["bytes_downloaded"] + size > status["max_bytes"]:
                        raise ValueError("Server size exceeded frozen download cap")
                    stream.write(chunk)
                    sha.update(chunk)
                    md5.update(chunk)
                server_hash = response.headers.get("x-goog-hash", "")
            if size != obj["bytes"]:
                raise ValueError("Incomplete object download")
            server_md5 = next((item.strip()[4:] for item in server_hash.split(",") if item.strip().startswith("md5=")), None)
            if server_md5 and server_md5 != base64.b64encode(md5.digest()).decode():
                raise ValueError("GCS object MD5 mismatch")
            partial.replace(path)
            status["bytes_downloaded"] += size
            status["files"].append({**obj, "local_path": str(path.resolve()), "sha256": sha.hexdigest(), "server_md5_verified": bool(server_md5)})
            status["status"] = "downloading"
            save()
            print(f"Verified {obj['object']}: {size} bytes", flush=True)
        status["status"] = "download_complete"
    except Exception as error:
        status.update(status="download_failed", error=f"{type(error).__name__}: {error}")
    save()
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
