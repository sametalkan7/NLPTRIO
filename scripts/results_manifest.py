#!/usr/bin/env python3
"""Create or verify SHA-256 checksums for committed result artifacts."""

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "nlptrio_results"
MANIFEST_NAME = "manifest.sha256"
ARTIFACT_SUFFIXES = {".csv", ".json"}


def artifact_paths(results_dir):
    results_dir = Path(results_dir)
    return sorted(
        path
        for path in results_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in ARTIFACT_SUFFIXES
    )


def sha256(path):
    data = Path(path).read_bytes()
    # Git may check text artifacts out as CRLF on Windows and LF on Linux.
    # Hash the canonical LF representation so verification is portable.
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def current_hashes(results_dir):
    results_dir = Path(results_dir)
    return {
        path.relative_to(results_dir).as_posix(): sha256(path)
        for path in artifact_paths(results_dir)
    }


def update_manifest(results_dir=DEFAULT_RESULTS, manifest_path=None):
    results_dir = Path(results_dir)
    manifest_path = Path(manifest_path or results_dir / MANIFEST_NAME)
    hashes = current_hashes(results_dir)
    manifest_path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in hashes.items()),
        encoding="utf-8",
    )
    return hashes


def read_manifest(manifest_path):
    recorded = {}
    for line_number, line in enumerate(
        Path(manifest_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Invalid manifest entry on line {line_number}")
        digest, name = parts
        if name in recorded:
            raise ValueError(f"Duplicate manifest entry: {name}")
        recorded[name] = digest
    return recorded


def verify_manifest(results_dir=DEFAULT_RESULTS, manifest_path=None):
    results_dir = Path(results_dir)
    manifest_path = Path(manifest_path or results_dir / MANIFEST_NAME)
    if not manifest_path.exists():
        return [f"missing manifest: {manifest_path}"]

    recorded = read_manifest(manifest_path)
    current = current_hashes(results_dir)
    issues = []
    for name in sorted(recorded.keys() - current.keys()):
        issues.append(f"missing artifact: {name}")
    for name in sorted(current.keys() - recorded.keys()):
        issues.append(f"unrecorded artifact: {name}")
    for name in sorted(recorded.keys() & current.keys()):
        if recorded[name] != current[name]:
            issues.append(f"checksum mismatch: {name}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--update",
        action="store_true",
        help="Rewrite the manifest from the current CSV and JSON artifacts.",
    )
    args = parser.parse_args()
    manifest = args.manifest or args.results / MANIFEST_NAME

    if args.update:
        hashes = update_manifest(args.results, manifest)
        print(f"Recorded {len(hashes)} result artifacts in {manifest}.")
        return

    issues = verify_manifest(args.results, manifest)
    if issues:
        parser.exit(1, "Result manifest verification failed:\n- " + "\n- ".join(issues) + "\n")
    print(f"Result manifest verified: {len(current_hashes(args.results))} artifacts.")


if __name__ == "__main__":
    main()
