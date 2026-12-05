"""Fetch a pinned validation archive and inspect plain coordinate graphs safely."""

import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import pickle
import shutil
import tarfile
import time
from urllib.request import Request, urlopen

from PIL import Image


REVISION = "0aec5ce421b833e62e0df0079e297e31cc757d8e"
URL = f"https://huggingface.co/datasets/guanxiaofei/WildRoad/resolve/{REVISION}/val.tar.gz"
SIZE = 624122533
SHA256 = "bee0a7bbc59447083c370683fe6ca503afa73934fb67582a61f909f83a56cc8e"
ROOT = Path("data/wildroad_validation")


class PlainGraphUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"External class loading is disabled: {module}.{name}")


def plain_graph(content):
    if len(content) > 8 * 1024**2:
        raise ValueError("Graph annotation exceeds inspection size limit")
    graph = PlainGraphUnpickler(io.BytesIO(content)).load()
    if not isinstance(graph, dict) or len(graph) > 200000:
        raise ValueError("Expected a bounded coordinate adjacency dictionary")

    def coordinate(point):
        if not isinstance(point, tuple) or len(point) != 2:
            raise ValueError("Expected two-dimensional tuple coordinates")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in point):
            raise ValueError("Coordinates must be finite plain numbers")
        return tuple(float(value) for value in point)

    nodes = sorted(coordinate(point) for point in graph)
    indices = {point: index for index, point in enumerate(nodes)}
    edges = set()
    for point, neighbors in graph.items():
        if not isinstance(neighbors, (list, tuple, set)) or len(neighbors) > 100:
            raise ValueError("Expected a bounded neighbor collection")
        first = indices[coordinate(point)]
        for neighbor in neighbors:
            other = coordinate(neighbor)
            if other not in indices:
                raise ValueError("Neighbor coordinate is absent from graph keys")
            second = indices[other]
            if first == second:
                raise ValueError("Zero-length self-loop annotations require separate inspection")
            reverse = graph[other]
            if not isinstance(reverse, (list, tuple, set)) or len(reverse) > 100 or coordinate(point) not in reverse:
                raise ValueError("Expected symmetric undirected adjacency")
            edges.add(tuple(sorted((first, second))))
            if len(edges) > 1000000:
                raise ValueError("Graph exceeds inspection edge limit")
    return {"nodes": nodes, "edges": sorted(edges), "coordinate_order": "raw; not yet assumed x/y or row/column"}


def fetch():
    archive = ROOT / "val.tar.gz"
    partial = ROOT / "val.tar.gz.part"
    if not archive.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > SIZE:
            raise ValueError("Cached partial archive exceeds declared size")
        if offset < SIZE:
            started = time.monotonic()
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with urlopen(Request(URL, headers=headers), timeout=30) as response:
                if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise ValueError("Server did not honor the requested continuation range")
                with partial.open("ab") as stream:
                    while offset < SIZE:
                        if time.monotonic() - started > 600:
                            raise TimeoutError("Validation download budget reached; partial archive retained")
                        chunk = response.read(min(1024**2, SIZE - offset))
                        if not chunk:
                            raise EOFError("Validation archive response ended early")
                        stream.write(chunk)
                        offset += len(chunk)
                        if offset // (32 * 1024**2) != (offset - len(chunk)) // (32 * 1024**2):
                            print(f"validation archive: {offset}/{SIZE} bytes", flush=True)
        if partial.stat().st_size != SIZE or file_sha256(partial) != SHA256:
            raise ValueError("Archive size or SHA-256 mismatch")
        partial.replace(archive)
    if archive.stat().st_size != SIZE or file_sha256(archive) != SHA256:
        raise ValueError("Cached validation archive failed verification")
    return archive


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = fetch()
    raw = ROOT / "raw"
    raw.mkdir(exist_ok=True)
    names = set()
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or "\\" in member.name or ":" in member.name:
                raise ValueError("Unsafe archive member path")
            if member.issym() or member.islnk():
                raise ValueError("Archive links are not accepted")
            if not member.isfile() or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".pickle") or path.name.startswith("."):
                continue
            if path.name in names or member.size > 64 * 1024**2 or len(names) >= 200:
                raise ValueError("Unexpected archive contents")
            names.add(path.name)
            with bundle.extractfile(member) as source, (raw / (path.name + ".part")).open("wb") as output:
                shutil.copyfileobj(source, output)
            (raw / (path.name + ".part")).replace(raw / path.name)
    images = {path.stem: path for path in raw.iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png")}
    graphs = {path.stem: path for path in raw.glob("*.pickle")}
    if set(images) != set(graphs) or len(images) != 33:
        raise ValueError(f"Expected 33 matched validation images and graphs, found {len(images)} images/{len(graphs)} graphs")
    converted = ROOT / "graphs_json"
    converted.mkdir(exist_ok=True)
    records = []
    for stem in sorted(images):
        with Image.open(images[stem]) as image:
            image.load()
            width, height = image.size
        graph = plain_graph(graphs[stem].read_bytes())
        graph["coordinate_order"] = "row, column"
        nodes = graph["nodes"]
        record = {"source": stem, "width": width, "height": height,
                  "nodes": len(nodes), "edges": len(graph["edges"]),
                  "fits_row_column": all(0 <= a < height and 0 <= b < width for a, b in nodes),
                  "fits_xy": all(0 <= a < width and 0 <= b < height for a, b in nodes)}
        (converted / f"{stem}.json").write_text(json.dumps(graph), encoding="utf-8")
        records.append(record)
    manifest = {"url": URL, "revision": REVISION, "archive_sha256": SHA256, "archive_bytes": SIZE,
                "split": "validation", "sources": records,
                "coordinate_order": "row, column",
                "coordinate_reference_git_blob": "4593d7d335d50b476bf9ccb25aaf01df08ef3e20",
                "scope": "Data preparation only; no test data, model predictions or graph benchmark scores"}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"verified_validation_sources": len(records), "coordinate_order": "row, column, checked against author preprocessing"}), flush=True)


if __name__ == "__main__":
    main()
