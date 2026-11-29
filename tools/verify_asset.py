"""Verify one downloaded Track C evidence ZIP against the committed catalog."""
import argparse
import json
from hashlib import file_digest
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def verify(archive_path, catalog_path):
    parts = json.loads(catalog_path.read_bytes())["assets"]
    part = next((entry for entry in parts if entry["asset_name"] == archive_path.name), None)
    if part is None:
        raise ValueError(f"Archive is absent from the release catalog: {archive_path.name}")
    if archive_path.stat().st_size != part["bytes"]:
        raise ValueError(f"ZIP size mismatch: {archive_path.name}")
    with archive_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != part["sha256"]:
            raise ValueError(f"ZIP digest mismatch: {archive_path.name}")
    expected = {member["zip_member"]: member for member in part["members"]}
    with ZipFile(archive_path) as archive:
        members = archive.infolist()
        if len(expected) != part["member_count"] or len(members) != len(expected) or set(archive.namelist()) != set(expected):
            raise ValueError(f"ZIP member list mismatch: {archive_path.name}")
        for item in members:
            spec = expected[item.filename]
            if item.file_size != spec["bytes"]:
                raise ValueError(f"Member size mismatch: {item.filename}")
            with archive.open(item) as stream:
                if file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                    raise ValueError(f"Member digest mismatch: {item.filename}")
    return len(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    catalog = Path(__file__).resolve().parents[1] / "catalog" / "RELEASES.json"
    try:
        count = verify(args.archive, catalog)
    except (OSError, KeyError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(f"Verified {args.archive.name} and all {count} cataloged members.")
