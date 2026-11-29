"""Publish a targeted ZIP from explicitly named, sealed Track C reports."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
DEEP = LANE / "market_math_deep_20261129"
ARCHIVE = Path("E:/Python 3.12/gptpro_targeted_fxi_track_c_after_hold_20261129.zip")
SOURCES = [
    ("latest", "ustech_5m_recalibration_and_hold_20261129", "62cca8af7c86741260ece2d40d472da6a2cb3867567e0c0bc8e586da9c1f6d0f",
     ["REPORT.md", "audit/AUDIT.md", "PROTOCOL.md", "calibration/ADVERSE_INTERVALS.csv"]),
    ("agenda", "market_math_deep_20261129", "75435827524ff91227a0f34a7b68104787eb277c75c33a303ba1273674ade498",
     ["RESULTS_20.csv", "REPORT.md", "SOURCE_MAP.md"]),
    ("historical/taylor", "ustech_5m_discrete_taylor_nomination_20261129", "1523e43b8e0dbbf880d7c2f0d7a294372dede313113ccc25b45eabde510eabff", ["REPORT.md"]),
    ("historical/reward_risk", "ustech_5m_reward_risk_search_20261129", "ff2afd67f444ee6ae9961ac405e24bcd5ef6b568df31e0601b75305931127ac1", ["REPORT.md"]),
    ("historical/terminal", "ustech_5m_move_confirmation_2022_2023_run_20261129", "2f1e6bdf86e62f79933458a904f4637fa1c66a83802f41f68eab77b2a13d2236", ["REPORT.md"]),
    ("historical/grouped", "ustech_5m_grouped_alerts_20261129", "32a33ab44f5b4c010bb48b6681b1b12eeb5428f9efe1cb01a02baa1552cd8028", ["REPORT.md"]),
    ("historical/adr_leg", "adr_leg_experiment_20261129_r2", "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a", ["REPORT.md"]),
    ("historical/replication", "five_minute_replication", "562ddf36716d3c60080f385bb4c95348be7b09b2a0f608e3a23eefa48c35a2e8", ["REPORT.md"]),
    ("historical/calendar", "market_math_deep_20261129/event_calendar_review", "b7886e9ddae09c6c774059903575e058525e4ecf3ac0377fba1991237c5320b7", ["REPORT.md"]),
    ("historical/native_timing", "market_math_deep_20261129/native_timing", "f27b045a28b326ea96cb7f58368f25a7a0493b9436ddee752600f894892b71eb", ["REPORT.md"]),
]
SECRET = re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|(?:sk-proj-|ghp_|github_pat_|xox[bp]-)[A-Za-z0-9_-]{18,}|AKIA[A-Z0-9]{16}")


def stable(path):
    data = path.read_bytes()
    assert data == path.read_bytes(), path
    return data


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()


def put(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def build():
    blobs = {}
    members = []
    sources = {}

    def member(key, path, expected=None):
        data = stable(path)
        actual = digest(data)
        assert path.suffix in (".md", ".csv") and len(data) < 200_000
        assert not SECRET.search(data) and key not in blobs
        assert expected is None or actual == expected, path
        members.append(dict(path=key, source=path.relative_to(LANE).as_posix(), bytes=len(data), sha256=actual))
        blobs[key] = data

    for name in ("README_GPTPRO_CONTEXT.md", "COMMON_BRIEF.md"):
        member(name, HERE / name)
    agenda = json.loads(stable(DEEP / "DELIVERY.json"))
    extra = []
    for number in (1, 2, 3, 4, 7, 8, 16, 17, 18, 19):
        item = agenda["experiments"][str(number)]
        folder = item["directory"]
        extra.append(("agenda/" + folder, DEEP.name + "/" + folder, item["delivery_sha256"], ["REPORT.md"]))
    for prefix, directory, receipt_sha, names in SOURCES + extra:
        root = LANE / directory
        receipt = stable(root / "DELIVERY.json")
        assert digest(receipt) == receipt_sha, directory
        sources[directory] = receipt_sha
        catalog = json.loads(receipt)["files"]
        for name in names:
            member(prefix + "/" + name, root / name, catalog[name])
    manifest = encode(dict(scope="Next research priority after the completed USTech holding and calibration tests",
                           members=members, source_deliveries=sources))
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for key, data in [*list(blobs.items())[:2], ("MANIFEST.json", manifest), *list(blobs.items())[2:]]:
            item = ZipInfo(key, date_time=(2026, 11, 29, 0, 0, 0))
            item.compress_type = ZIP_DEFLATED
            archive.writestr(item, data)
    packed = buffer.getvalue()
    with ZipFile(BytesIO(packed)) as archive:
        assert archive.testzip() is None and archive.read("MANIFEST.json") == manifest
        assert len(archive.namelist()) == len(members) + 1
        assert max(map(len, archive.namelist())) < 180
        for item in members:
            assert digest(archive.read(item["path"])) == item["sha256"]
    side = ARCHIVE.with_suffix(".manifest.json")
    checksum = ARCHIVE.with_suffix(".sha256.txt")
    assert not any(path.exists() for path in (ARCHIVE, side, checksum, HERE / "PACKAGE.json"))
    put(ARCHIVE, packed)
    put(side, manifest)
    put(checksum, (digest(packed) + "  " + ARCHIVE.name + "\n").encode())
    receipt = dict(utc=datetime.now(timezone.utc).isoformat(), zip=str(ARCHIVE), manifest=str(side),
                   zip_sha256=digest(packed), manifest_sha256=digest(manifest), archive_entries=len(members) + 1,
                   bytes=len(packed), common_brief_sha256=digest(blobs["COMMON_BRIEF.md"]))
    put(HERE / "PACKAGE.json", encode(receipt))
    print(json.dumps(receipt))


if __name__ == "__main__":
    build()
