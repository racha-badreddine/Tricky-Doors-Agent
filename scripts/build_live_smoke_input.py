"""Copy two genuine images from the phone recording into a small Colab smoke upload."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

RUN = "eval_phone_b1-20261216-155853"
FRAMES = {"key.png": "obs_0007", "puzzle.png": "obs_0009"}


def build(source: Path, output: Path) -> str:
    with ZipFile(source) as old:
        files = {name: old.read(f"{RUN}/frames/{frame}.png") for name, frame in FRAMES.items()}
    with ZipFile(output, "x") as new:
        for name, payload in files.items():
            new.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED, compresslevel=1)
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build(args.source, args.output))
