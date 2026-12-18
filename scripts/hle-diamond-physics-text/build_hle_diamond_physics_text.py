#!/usr/bin/env python3
"""Extract the text-only Physics subset of HLE-Diamond and build Penguin-HLE/Harbor tasks."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def build_subset(
    source_parquet: Path,
    source_split_csv: Path,
    out_dir: Path,
    target_image: str,
    penguin_hle_root: Path,
    copy_split_to: Path | None = None,
) -> dict:
    source_dir = out_dir / "source"
    tasks_dir = out_dir / "tasks"
    if tasks_dir.exists():
        raise FileExistsError(f"Tasks directory already exists: {tasks_dir}")
    source_dir.mkdir(parents=True, exist_ok=True)

    with source_split_csv.open(encoding="utf-8-sig", newline="") as fh:
        split_map = {row["id"]: row["split"] for row in csv.DictReader(fh)}

    table = pq.read_table(source_parquet)
    rows = table.to_pylist()
    keep_indices = []
    split_records = []
    for idx, row in enumerate(rows):
        item_id = row["id"]
        if item_id not in split_map:
            continue
        if row["category"] == "Physics" and not row["image"]:
            keep_indices.append(idx)
            split_records.append(
                {
                    "id": item_id,
                    "split": split_map[item_id],
                    "answer_type": row["answer_type"],
                    "has_image": "false",
                    "category": row["category"],
                    "raw_subject": row["raw_subject"],
                }
            )

    if not keep_indices:
        raise ValueError("No text-only Physics rows matched")

    subset_table = table.take(pa.array(keep_indices, type=pa.int64()))
    out_parquet = source_dir / "hle-diamond-physics-text.parquet"
    pq.write_table(subset_table, out_parquet)

    out_split_csv = source_dir / "hle-diamond-physics-text-split.csv"
    fieldnames = ["id", "split", "answer_type", "has_image", "category", "raw_subject"]
    with out_split_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(split_records)

    if copy_split_to is not None:
        copy_split_to.parent.mkdir(parents=True, exist_ok=True)
        copy_split_to.write_bytes(out_split_csv.read_bytes())

    cmd = [
        sys.executable,
        "-m",
        "hle_diamond.data.prepare",
        "--source",
        str(out_parquet),
        "--split-csv",
        str(out_split_csv),
        "--output",
        str(tasks_dir),
        "--target-image",
        target_image,
    ]
    subprocess.run(cmd, cwd=str(penguin_hle_root), check=True)

    manifest = json.loads((tasks_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["tasks"]) == len(split_records)
    assert all(not t["has_image"] for t in manifest["tasks"])

    summary = {
        "total": len(split_records),
        "by_split": dict(Counter(r["split"] for r in split_records)),
        "by_answer_type": dict(Counter(r["answer_type"] for r in split_records)),
        "by_split_and_answer_type": {
            f"{sp}:{at}": cnt
            for (sp, at), cnt in sorted(Counter((r["split"], r["answer_type"]) for r in split_records).items())
        },
        "by_raw_subject": dict(Counter(r["raw_subject"] for r in split_records).most_common()),
        "source_parquet_sha256": sha256_file(source_parquet),
        "subset_parquet_sha256": sha256_file(out_parquet),
        "subset_split_csv_sha256": sha256_file(out_split_csv),
        "manifest_sha256": sha256_file(tasks_dir / "manifest.json"),
        "tasks_dir": str(tasks_dir),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-parquet",
        type=Path,
        default=Path("/home/moyer/penguinharness-env/data/test-00000-of-00001.parquet"),
    )
    parser.add_argument(
        "--source-split-csv",
        type=Path,
        default=Path("/home/moyer/penguinharness-env/Penguin-HLE/hle_diamond/data/hle-diamond-split.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/moyer/penguinharness-env/Penguin-HLE/jobs/hle-diamond-physics-text"),
    )
    parser.add_argument("--target-image", default="penguin-hle-diamond:local")
    parser.add_argument(
        "--penguin-hle-root",
        type=Path,
        default=Path("/home/moyer/penguinharness-env/Penguin-HLE"),
    )
    parser.add_argument("--copy-split-to", type=Path, default=None)
    args = parser.parse_args()
    summary = build_subset(
        args.source_parquet,
        args.source_split_csv,
        args.out_dir,
        args.target_image,
        args.penguin_hle_root,
        args.copy_split_to,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
