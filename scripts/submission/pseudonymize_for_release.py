#!/usr/bin/env python3
"""Pseudonymize annotation parquets for public release.

Reads `data/annotations/*.parquet` and writes scrubbed copies to
`data/annotations/_release/`. The local raw files keep real annotator
names for build provenance and stay gitignored under
`data/annotations/private/`.

Run before pushing to a public dataset host (HuggingFace, anonymous mirror, etc.):
    python scripts/submission/pseudonymize_for_release.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "annotations"
DST = SRC / "_release"
PRIVATE_MAP = SRC / "private" / "annotator_id_map.csv"

# Short-form / hyphenation variants discovered in the raw parquets that don't
# match the canonical name in private/annotator_id_map.csv. Only co-author
# aliases are inlined here; the remainder loads from a private CSV at runtime.
ALIASES = {
    "Berke": "Berke Arda",
    "Joan Giner Miguelez": "Joan Giner-Miguelez",
}
_PRIVATE_ALIASES = SRC / "private" / "annotator_aliases.csv"
if _PRIVATE_ALIASES.exists():
    ALIASES.update(
        dict(pd.read_csv(_PRIVATE_ALIASES).itertuples(index=False, name=None))
    )

# Calibration-pilot contributors not in the main 22-annotator roster.
# Mapping populated at runtime from a private CSV; never embedded in source.
CALIB_ONLY: dict[str, str] = {}
_PRIVATE_CALIB = SRC / "private" / "calib_aliases.csv"
if _PRIVATE_CALIB.exists():
    CALIB_ONLY = dict(pd.read_csv(_PRIVATE_CALIB).itertuples(index=False, name=None))

# Senior adjudicator IDs in gold.parquet that embed real names.
SENIOR_ID_MAP = {
    "A_Mubashara": "A_senior_01",
    "A_Berke": "A_senior_02",
}


def load_name_map() -> dict[str, str]:
    if not PRIVATE_MAP.exists():
        raise FileNotFoundError(
            f"{PRIVATE_MAP} not found. Re-run scripts/annotations/build_gold_iaa.py "
            "to regenerate the gitignored name map."
        )
    m = pd.read_csv(PRIVATE_MAP)
    return dict(zip(m["real_name"], m["annotator_id"]))


def make_pseudonymizer(name_to_id: dict[str, str]):
    def to_pseudonym(name):
        if pd.isna(name):
            return name
        if name in name_to_id:
            return name_to_id[name]
        if name in ALIASES:
            return name_to_id[ALIASES[name]]
        if name in CALIB_ONLY:
            return CALIB_ONLY[name]
        raise ValueError(f"Unmapped annotator name: {name!r}")
    return to_pseudonym


def make_source_file_scrubber(name_to_id: dict[str, str]):
    """Scrub real names from `source_file` strings.

    Examples:
      'Ahmetcan_Yavuz_redistribution.xlsx' -> 'A01_redistribution.xlsx'
      'CroissantMiner_orphan_topup_2026-04-25_Berke.xlsx' -> 'CroissantMiner_orphan_topup_2026-04-25_A06.xlsx'
    """
    all_names = list(name_to_id) + list(ALIASES) + list(CALIB_ONLY)

    def replace_in(path):
        if not isinstance(path, str):
            return path
        out = path
        for name in all_names:
            pid = name_to_id.get(name) or name_to_id.get(ALIASES.get(name, "")) or CALIB_ONLY.get(name)
            for variant in {
                name.replace(" ", "_").replace("-", "_"),
                name.replace(" ", "_"),
            }:
                if variant in out:
                    out = out.replace(variant, pid)
        return out
    return replace_in


def main() -> None:
    name_to_id = load_name_map()
    to_pseudo = make_pseudonymizer(name_to_id)
    scrub_source = make_source_file_scrubber(name_to_id)

    DST.mkdir(parents=True, exist_ok=True)

    for fn in ["ratings.parquet", "calibration.parquet"]:
        df = pd.read_parquet(SRC / fn)
        df["annotator"] = df["annotator"].map(to_pseudo)
        df["source_file"] = df["source_file"].map(scrub_source)
        # Scrub free-text notes for first-name mentions of authors
        if "notes" in df.columns:
            import re as _re
            for nm in ["Berke", "Arda", "Mubashara", "Akhtar", "Kongtao"]:
                df["notes"] = df["notes"].apply(
                    lambda v, _n=nm: _re.sub(rf"\b{_n}\b", "the lead author", str(v), flags=_re.IGNORECASE)
                    if isinstance(v, str) else v
                )
        out = DST / fn
        df.to_parquet(out, index=False)
        names_remaining = set()
        for col in ["annotator", "source_file", "notes"]:
            if col in df.columns:
                for v in df[col].dropna().astype(str).unique():
                    for n in name_to_id:
                        if n.lower() in v.lower():
                            names_remaining.add((col, n))
        if names_remaining:
            raise AssertionError(f"Names still present after scrub in {fn}: {names_remaining}")
        print(f"  {fn}: {len(df):,} rows, {df['annotator'].nunique()} pseudonymous annotators")

    g = pd.read_parquet(SRC / "gold.parquet")
    g["adjudicator_id"] = g["adjudicator_id"].map(lambda x: SENIOR_ID_MAP.get(x, x))
    # Scrub name-embedded gold_method values (e.g., 'adjudicated_berke')
    g["gold_method"] = g["gold_method"].replace({"adjudicated_berke": "adjudicated_senior_02"})
    leaks = []
    for col in ["adjudicator_id", "adjudication_notes"]:
        for v in g[col].dropna().astype(str).unique():
            for n in name_to_id:
                if n.lower() in v.lower():
                    leaks.append((col, n, v[:120]))
    if leaks:
        raise AssertionError(f"Names still present in gold.parquet: {leaks[:3]}")
    g.to_parquet(DST / "gold.parquet", index=False)
    print(f"  gold.parquet: {len(g):,} rows, adjudicator IDs scrubbed")

    for fn in ["annotators.parquet", "iaa.parquet"]:
        shutil.copy2(SRC / fn, DST / fn)
        print(f"  {fn}: copied (already pseudonymous)")

    silver_src = ROOT / "data" / "analysis" / "silver_paper_metadata.parquet"
    if silver_src.exists():
        shutil.copy2(silver_src, DST / "silver.parquet")
        n_rows = len(pd.read_parquet(DST / "silver.parquet"))
        print(f"  silver.parquet: copied from data/analysis/ ({n_rows:,} rows, paper-level only)")

    print(f"\nWrote release-ready parquets to {DST.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
