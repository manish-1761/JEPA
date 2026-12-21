#!/usr/bin/env python3
"""Copy pretrained encoders into durable Phase 2 storage and verify their hashes."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
SOURCES = {
    "jepa": Path("/tmp/jepa_phase1_full_run_20261030_1227/checkpoints/reusable_encoder"),
    "mlm": Path("/tmp/mlm_full_run_20261030_134221/checkpoints/reusable_encoder"),
}
DEFAULT_DESTINATION = PROJECT / "experiments" / "phase2_seed123_2026" / "backups" / "pretrained_encoders"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(directory: Path) -> dict[str, dict[str, int | str]]:
    return {
        str(path.relative_to(directory)): {
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def atomic_json(path: Path, payload: dict) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    destination = args.destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    marker = destination.parent / ".pretrained_encoders_backup_in_progress"
    if marker.exists():
        raise RuntimeError(f"Backup already marked in progress: {marker}")

    stage = None
    try:
        marker.write_text(f"pid={os.getpid()}\n")
        source_inventory = {}
        if destination.exists():
            for name, source in SOURCES.items():
                if not source.is_dir():
                    raise FileNotFoundError(f"Encoder source is missing: {source}")
                source_inventory[name] = inventory(source)
            for name, records in source_inventory.items():
                target = destination / name
                if not target.is_dir() or inventory(target) != records:
                    raise FileExistsError(f"Refusing to overwrite or accept mismatched encoder backup: {target}")
        else:
            stage = Path(tempfile.mkdtemp(prefix=".pretrained_encoders.", dir=destination.parent))
            for name, source in SOURCES.items():
                if not source.is_dir():
                    raise FileNotFoundError(f"Encoder source is missing: {source}")
                source_inventory[name] = inventory(source)
                target = stage / name
                shutil.copytree(source, target)
                if inventory(target) != source_inventory[name]:
                    raise IOError(f"Encoder copy verification failed: {name}")
            os.replace(stage, destination)
            stage = None

        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "destination": str(destination),
            "encoders": {
                name: {
                    "source": str(SOURCES[name]),
                    "path": str(destination / name),
                    "files": records,
                }
                for name, records in source_inventory.items()
            },
        }
        atomic_json(destination.parent / "pretrained_encoders_manifest.json", payload)
        print(json.dumps({
            "destination": str(destination),
            "files": sum(len(records) for records in source_inventory.values()),
            "bytes": sum(record["size_bytes"] for records in source_inventory.values() for record in records.values()),
            "verified": True,
        }, indent=2))
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        marker.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
