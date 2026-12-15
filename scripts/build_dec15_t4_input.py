"""Build the December 15 T4 input from the original evaluation ZIP and pinned Git tree."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = "b4011d0a581c9bd1092d6ac96e471d8aa9780790"
SOURCE_SHA256 = "4d9de816e1b470bfce33e81be1fbb2f909f76024d606aed40f88f9caccb0731a"
RUNNERS = ("evaluate_collectible_recovery.py", "dec15_t4.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(source, destination):
    source_bytes = source.read_bytes()
    if digest(source_bytes) != SOURCE_SHA256:
        raise ValueError("The source ZIP does not match the reviewed December 15 regression bundle.")
    with ZipFile(io.BytesIO(source_bytes)) as original:
        records = json.loads(original.read("manifest.json"))
        files = {"recordings/manifest.json": original.read("manifest.json")}
        for row in records["cases"]:
            payload = original.read(row["image"])
            if digest(payload) != row["sha256"]:
                raise ValueError(f"Frame digest mismatch for {row['id']}")
            files[f"recordings/{row['image']}"] = payload

    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", IMPLEMENTATION, "src", "pyproject.toml", "README.md"], cwd=ROOT,
    )
    with ZipFile(io.BytesIO(archive)) as runtime:
        files.update({f"runtime/{item.filename}": runtime.read(item) for item in runtime.infolist() if not item.is_dir()})
    files.update({f"evaluation/{runner}": (ROOT / "scripts" / runner).read_text(encoding="utf-8").encode("utf-8")
                  for runner in RUNNERS})
    manifest = {
        "version": 1,
        "implementation_commit": IMPLEMENTATION,
        "source_zip_sha256": SOURCE_SHA256,
        "files": {path: digest(payload) for path, payload in files.items()},
    }
    files["bundle_manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    # Exclusive creation protects the input and any earlier bundle. Fixed ZIP metadata makes reruns reproducible.
    with ZipFile(destination, "x") as bundle:
        for path, payload in sorted(files.items()):
            bundle.writestr(ZipInfo(path), payload, compress_type=ZIP_DEFLATED, compresslevel=1)
    return digest(destination.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(build(args.source, args.destination))
