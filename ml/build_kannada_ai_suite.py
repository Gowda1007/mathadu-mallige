"""Build unified SQLite knowledge base (`ml/data/kannada_ai_suite.db`) from
redistributable Kannada datasets in `ml/data/external/`.

Streams `alar.yml` line-by-line (<30 MB RAM) so it runs safely alongside
background GPU alignment.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

EXT_DIR = Path("ml/data/external")
OUT_DB = Path("ml/data/kannada_ai_suite.db")


def stream_alar_entries(yml_path: Path):
    """Fast streaming parser for alar.yml (~1.84M lines) without loading into RAM."""
    entry = ""
    phone = ""
    origin = ""
    pos = ""
    gloss = ""
    in_defs = False

    def flush():
        if entry and gloss:
            return (entry, phone, origin, pos, gloss, "ODbL-1.0")
        return None

    with yml_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.startswith("- id:"):
                item = flush()
                if item:
                    yield item
                entry = phone = origin = pos = gloss = ""
                in_defs = False
            elif line.startswith("  entry: "):
                entry = line[9:].strip().strip("'\"")
            elif line.startswith("  phone: "):
                phone = line[9:].strip().strip("'\"")
            elif line.startswith("  origin: "):
                origin = line[10:].strip().strip("'\"")
            elif line.startswith("  defs:"):
                in_defs = True
            elif in_defs and line.startswith("    entry: ") and not gloss:
                gloss = line[11:].strip().strip("'\"")
            elif in_defs and line.startswith("    type: ") and not pos:
                pos = line[10:].strip().strip("'\"")
    item = flush()
    if item:
        yield item


def main() -> None:
    if OUT_DB.exists():
        OUT_DB.unlink()
    OUT_DB.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(OUT_DB))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE alar_entries (
            entry TEXT NOT NULL,
            phone TEXT,
            origin TEXT,
            pos TEXT,
            gloss TEXT NOT NULL,
            license TEXT NOT NULL
        );
        CREATE TABLE kannada_roots (
            root TEXT NOT NULL,
            meaning_sa TEXT,
            meaning TEXT NOT NULL,
            root_class TEXT,
            source_note TEXT
        );
        CREATE TABLE halegannada_pairs (
            old_text TEXT NOT NULL,
            modern_text TEXT NOT NULL,
            license TEXT NOT NULL
        );
        CREATE INDEX idx_alar_entry ON alar_entries(entry);
        CREATE INDEX idx_roots_root ON kannada_roots(root);
        CREATE INDEX idx_hale_old ON halegannada_pairs(old_text);
        """
    )

    # 1. Alar (ODbL-1.0)
    alar_yml = EXT_DIR / "alar-dict" / "alar.yml"
    alar_cnt = 0
    if alar_yml.exists():
        batch = []
        for row in stream_alar_entries(alar_yml):
            batch.append(row)
            if len(batch) >= 5000:
                conn.executemany("INSERT INTO alar_entries VALUES (?, ?, ?, ?, ?, ?)", batch)
                alar_cnt += len(batch)
                batch.clear()
        if batch:
            conn.executemany("INSERT INTO alar_entries VALUES (?, ?, ?, ?, ?, ?)", batch)
            alar_cnt += len(batch)

    # 2. KannadaRoots (MIT)
    roots_csv = EXT_DIR / "kannadaroots" / "kannadaroots.csv"
    roots_cnt = 0
    if roots_csv.exists():
        with roots_csv.open("r", encoding="utf-8") as f:
            next(f, None)  # skip attribution comment line
            reader = csv.DictReader(f)
            rows = []
            for r in reader:
                root = (r.get("Root") or "").strip()
                if not root:
                    continue
                rows.append((
                    root,
                    (r.get("Meaning (Sanskrit)") or "").strip(),
                    (r.get("Meaning (English)") or "").strip(),
                    (r.get("Class") or "").strip(),
                    "Śabdamaṇidarpaṇa / aso2101/kannadaroots (MIT)",
                ))
            conn.executemany("INSERT INTO kannada_roots VALUES (?, ?, ?, ?, ?)", rows)
            roots_cnt = len(rows)

    # 3. Halegannada-Hosakannada (CC BY 4.0)
    hale_cnt = 0
    hale_dir = EXT_DIR / "halegannada-hosakannada" / "data" / "splits" / "lexical_pairs_silver"
    if hale_dir.exists():
        rows = []
        for csv_path in sorted(hale_dir.glob("*.csv")):
            with csv_path.open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    old_t = (r.get("halegannada") or "").strip()
                    mod_t = (r.get("hosakannada_gloss") or "").strip()
                    if old_t and mod_t:
                        rows.append((old_t, mod_t, (r.get("release_license") or "CC BY 4.0").strip()))
        conn.executemany("INSERT INTO halegannada_pairs VALUES (?, ?, ?)", rows)
        hale_cnt = len(rows)

    conn.commit()
    conn.close()

    (EXT_DIR / "ATTRIBUTION.md").write_text(
        "# External Kannada Knowledge Sources & Licenses\n\n"
        "- `alar-dict` (`https://github.com/alar-dict/data`): **ODbL-1.0** (Open Database License), V. Krishna / Alar.\n"
        "- `kannadaroots` (`https://github.com/aso2101/kannadaroots`): **MIT License**, based on Kēśirāja's Śabdamaṇidarpaṇa.\n"
        "- `halegannada-hosakannada` (`https://huggingface.co/datasets/kishanpb/halegannada-hosakannada`): **CC BY 4.0**.\n",
        encoding="utf-8",
    )
    print(f"Built {OUT_DB} | alar={alar_cnt} | kannada_roots={roots_cnt} | halegannada_pairs={hale_cnt}")


if __name__ == "__main__":
    main()
