"""Read a small, named road-label CSV from the official SpaceNet sample prefix."""

import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import Request, urlopen


URL = "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/tarballs/SN3_roads_sample.tar.gz"
MEMBER = "SpaceNet_Roads_Sample/AOI_5_Khartoum_Roads_Sample/summaryData/AOI_5_Khartoum_Roads_Sample.csv"
PREFIX_SIZE = 131072


def main():
    root = Path("data/spacenet")
    root.mkdir(parents=True, exist_ok=True)
    existing = root / "SN3_roads_sample.tar.gz"
    if existing.exists() and existing.stat().st_size >= PREFIX_SIZE:
        with existing.open("rb") as stream:
            prefix = stream.read(PREFIX_SIZE)
    else:
        request = Request(URL, headers={"Range": f"bytes=0-{PREFIX_SIZE - 1}"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise RuntimeError("Server must honor the bounded byte-range request")
            prefix = response.read(PREFIX_SIZE)
    content = None
    with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|gz") as archive:
        for member in archive:
            if member.name == MEMBER:
                content = archive.extractfile(member).read()
                break
    if content is None:
        raise ValueError("Expected named CSV was not found in the bounded sample prefix")
    rows = list(csv.DictReader(content.decode("utf-8").splitlines()))
    destination = root / "khartoum_sample_roads.csv"
    temporary = destination.with_suffix(".csv.part")
    temporary.write_bytes(content)
    temporary.replace(destination)
    manifest = {"url": URL, "byte_range": [0, PREFIX_SIZE - 1], "archive_member": MEMBER,
                "prefix_sha256": hashlib.sha256(prefix).hexdigest(),
                "csv_sha256": hashlib.sha256(content).hexdigest(),
                "rows": len(rows), "images": sorted({row["ImageId"] for row in rows}),
                "note": "A bounded gzip prefix is used to read one complete named member; full archive is not downloaded"}
    (root / "vector_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} road rows from {len(manifest['images'])} sample images")


if __name__ == "__main__":
    main()
