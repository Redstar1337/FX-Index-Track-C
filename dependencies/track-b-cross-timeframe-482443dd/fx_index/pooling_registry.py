"""Enumerate the development-only pooling campaign and its persistent trial ledger."""

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path


FRAMES = ("1m", "3m", "5m", "15m", "30m", "1h")
YEARS = (2018, 2019, 2020, 2021)
MARKETS = {"index": ("NQ", "ES"), "fx": ("EURUSD", "GBPUSD")}
MENUS = ("compact", "broad")
INTERACTION = ("interaction_neither", "interaction_depth", "interaction_momentum",
               "interaction_both", "interaction_product")
TOPOLOGIES = ("standalone", "same_clock", "market_all", "class_all")
REFERENCES = {"hma": ("ridge20", "hgb"), "shopster": ("EN_A", "HGB_A")}
OPTIONAL = "fx_binary/IMBLEARN_SYNTHETIC_RESAMPLING"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def signature(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Batch:
    stage: str
    strategy: str
    variant: str
    asset_class: str
    topology: str
    train_cells: tuple[str, ...]
    target_cells: tuple[str, ...]
    year: int
    menu: str
    cap: int | None = None
    matched_target: str | None = None

    @property
    def key(self):
        return signature(asdict(self))[:28]

    def paths(self, root):
        return {c: root / "panels" / self.strategy / self.variant / c for c in self.train_cells}


def populations(markets):
    cells = tuple(f"{m}/{f}" for m in markets for f in FRAMES)
    for cell in cells:
        yield "standalone", (cell,)
    for frame in FRAMES:
        yield "same_clock", tuple(f"{m}/{frame}" for m in markets)
    for m in markets:
        yield "market_all", tuple(f"{m}/{frame}" for frame in FRAMES)
    yield "class_all", cells


def batches():
    variants = ("H007", "response", *(f"H{i:03d}" for i in range(1, 19) if i != 7))
    for variant in variants:
        strategy = "shopster" if variant == "response" else "hma"
        for asset, markets in MARKETS.items():
            for topology, members in populations(markets):
                for year in YEARS:
                    for menu in MENUS:
                        def batch(stage, targets=members, cap=None, matched=None):
                            return Batch(stage, strategy, variant, asset, topology, members, targets,
                                         year, menu, cap, matched)
                        yield batch("reference")
                        yield batch("catalogue")
                        if topology != "standalone":
                            for target in members:
                                yield batch("matched", (target,), matched=target)
                        elif asset == "fx" and members[0].endswith("/5m"):
                            for cap in (3_000, 6_000, 12_000):
                                yield batch("curve", cap=cap)
                    if strategy == "shopster" and topology == "standalone" and members[0].endswith("/5m"):
                        for menu in INTERACTION:
                            yield Batch("interaction", strategy, variant, asset, topology, members, members, year, menu)


def order(batch):
    anchors = {"NQ/5m", "ES/1h"}
    reference = batch.variant in ("H007", "response")
    primary = reference and batch.asset_class == "index" and bool(anchors.intersection(batch.target_cells))
    stages = ("reference", "curve", "interaction", "matched", "catalogue")
    phase = stages.index(batch.stage)
    if batch.stage == "reference" and primary:
        phase = -3 if batch.topology == "standalone" else -1
    elif batch.stage == "reference" and reference:
        phase = -2 if batch.topology == "standalone" else 0
    return (phase + 4) * 1000 + (0 if reference else 100) + TOPOLOGIES.index(batch.topology) * 10 + (batch.year - 2018)


def database(root, *, readonly=False):
    path = Path(root) / "CAMPAIGN.sqlite"
    connection = (sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=60)
                  if readonly else sqlite3.connect(path, timeout=60))
    connection.row_factory = sqlite3.Row
    if not readonly:
        connection.execute("pragma journal_mode=WAL")
        connection.execute("pragma foreign_keys=ON")
    return connection


def catalog_ids(bound):
    """Read the same pinned inventories used by the fitter, preserving source order."""
    from .hma_campaign_zoo import _catalogues
    specs, _, _, sha = _catalogues(bound)
    ids = tuple(f"{group}/{v['preset_id']}" for group, entries in specs.items() for v in entries)
    if len(ids) != 118 or len(set(ids)) != 118 or OPTIONAL not in ids:
        raise ValueError("Source catalogue identities differ from the approved inventory")
    return ids, sha


def register_plan(root, plan, policy, rank, admission):
    """Register a fixed design without replacing an existing campaign's policy."""
    root.mkdir(parents=True, exist_ok=True)
    with database(root) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS batches (
                id INTEGER PRIMARY KEY, batch_key TEXT UNIQUE NOT NULL,
                stage TEXT NOT NULL, strategy TEXT NOT NULL, variant TEXT NOT NULL,
                asset_class TEXT NOT NULL, topology TEXT NOT NULL, year INTEGER NOT NULL,
                menu TEXT NOT NULL, priority INTEGER NOT NULL, spec TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS trials (
                batch_id INTEGER NOT NULL REFERENCES batches(id), learner TEXT NOT NULL,
                status TEXT NOT NULL, case_path TEXT, case_sha256 TEXT, attempts INTEGER NOT NULL DEFAULT 0,
                message TEXT, PRIMARY KEY(batch_id,learner)) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS batch_order ON batches(priority,id);
            CREATE INDEX IF NOT EXISTS job_status ON trials(status,batch_id);
        """)
        text = canonical(policy)
        old = db.execute("SELECT value FROM meta WHERE name='policy'").fetchone()
        if old and text != old[0]:
            raise ValueError("Use a new evidence generation for a changed registered design")
        db.execute("INSERT OR IGNORE INTO meta VALUES ('policy',?)", (text,))
        n = 0
        for b in plan:
            spec = canonical(asdict(b))
            cur = db.execute("""INSERT OR IGNORE INTO batches(batch_key,stage,strategy,variant,asset_class,
                                topology,year,menu,priority,spec) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                             (b.key, b.stage, b.strategy, b.variant, b.asset_class, b.topology, b.year,
                              b.menu, rank(b), spec))
            if not cur.rowcount:
                existing = db.execute("SELECT spec FROM batches WHERE batch_key=?", (b.key,)).fetchone()
                if existing[0] != spec:
                    raise ValueError("A registered batch key has different axes")
                continue
            batch_id = cur.lastrowid
            db.executemany("INSERT INTO trials(batch_id,learner,status) VALUES (?,?,?)",
                           ((batch_id, name, state) for name, state in admission(b)))
            n += 1
    return n


def register(root, bound):
    ids, catalogue_sha = catalog_ids(bound)
    policy = {"schema": 1, "markets": MARKETS, "frames": FRAMES, "score_years": YEARS,
                  "model_catalogue_sha256": catalogue_sha, "catalogue": ids, "normal_costs": True,
                  "assessed_through_exclusive": "2022-01-01", "paper": "development",
                  "payoffs": {"hma": "histogram_floating_net_bps", "shopster": "observed_native_net_r"},
                  "reference_models": REFERENCES, "menus": MENUS, "topologies": TOPOLOGIES,
                  "primary": {"variants": ["H007", "response"], "menu": "broad",
                              "learners": ["hgb", "HGB_A"], "rule": "two_part",
                              "contrasts": ["same_clock", "class_all"], "against": "standalone",
                              "selector": "prior_year", "holm_family": 8},
                  "donor_extension": "Separate admitted FX source and source-matched panel required"}
    def admission(batch):
        learners = ids if batch.stage == "catalogue" else REFERENCES[batch.strategy]
        return ((name, "pending_design" if name == OPTIONAL else "queued") for name in learners)
    return register_plan(root, batches(), policy, order, admission)


def counts(root):
    with database(root, readonly=True) as db:
        return [dict(r) for r in db.execute("""SELECT b.stage, t.status, count(*) AS count FROM trials t
            JOIN batches b ON b.id=t.batch_id GROUP BY b.stage,t.status ORDER BY b.stage,t.status""")]
