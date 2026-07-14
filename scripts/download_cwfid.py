#!/usr/bin/env python
"""Download the public CWFID dataset and arrange it under data.cwfid_dir.

Fetches the cwfid/dataset repository archive from GitHub and lays out:
    <cwfid_dir>/images/  masks/  annotations/  train_test_split.yaml
"""
import io
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rowguard.cli import bootstrap, build_parser  # noqa: E402

CWFID_URL = "https://github.com/cwfid/dataset/archive/refs/heads/master.zip"


def main():
    args = build_parser(__doc__).parse_args()
    cfg = bootstrap(args)
    dest = Path(cfg.data.cwfid_dir)
    if (dest / "train_test_split.yaml").exists():
        print(f"CWFID already present at {dest}")
        return

    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CWFID from {CWFID_URL} ...")
    with urllib.request.urlopen(CWFID_URL) as resp:  # noqa: S310 (trusted public dataset)
        blob = resp.read()

    tmp = dest.parent / "_cwfid_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(tmp)

    src = next(tmp.glob("dataset-*"))
    for item in ("images", "masks", "annotations", "train_test_split.yaml"):
        s = src / item
        d = dest / item
        if d.exists():
            shutil.rmtree(d) if d.is_dir() else d.unlink()
        shutil.move(str(s), str(d))
    shutil.rmtree(tmp)
    print(f"CWFID ready at {dest}")


if __name__ == "__main__":
    main()
