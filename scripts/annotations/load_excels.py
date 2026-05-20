"""
Phase A — Excel → Parquet ETL for the human-rating dataset.

Reads two folders:
  CALIB_DIR  — pilot/calibration ratings (separate release artifact)
  MAIN_DIR   — Phase 2 + redistribution + round 3 + final sweeps

Writes:
  data/annotations/ratings.parquet      — main long-format matrix
  data/annotations/calibration.parquet  — pilot ratings
  data/annotations/_audit.json          — coverage histogram, dropped rows, name diffs
  data/annotations/_audit_orphans.csv   — cells in main set with <3 distinct annotators

Pure read-only on the source Excels. Hardcoded attribution rules for the two
unattributed `remaining_*` files come from project memory
(memory/project_annotation_attribution.md).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_paths():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-dir", type=Path, default=os.environ.get("CM_CALIB_DIR"),
                        help="Folder with calibration / pilot Excel ratings.")
    parser.add_argument("--main-dir", type=Path, default=os.environ.get("CM_MAIN_DIR"),
                        help="Folder with Phase 2 + redistribution + sweep Excel ratings.")
    parser.add_argument("--orphan-dir", type=Path, default=os.environ.get("CM_ORPHAN_DIR"),
                        help="Folder containing orphan top-up Excel files (defaults to --main-dir parent).")
    args = parser.parse_args()
    if args.calib_dir is None or args.main_dir is None:
        parser.error("Both --calib-dir and --main-dir are required "
                     "(or set CM_CALIB_DIR and CM_MAIN_DIR env vars).")
    return args


_ARGS = _resolve_paths()
CALIB_DIR = _ARGS.calib_dir
MAIN_DIR = _ARGS.main_dir
DOWNLOADS = _ARGS.orphan_dir or MAIN_DIR.parent
# Orphan top-up files: <Downloads>/CroissantMiner_orphan_topup_<date>_<Name>.xlsx
ORPHAN_GLOB = "CroissantMiner_orphan_topup_*_*.xlsx"
OUT_DIR = REPO_ROOT / "data" / "annotations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Canonical field set (30) per CLAUDE.md ────────────────────────────────
CANONICAL_FIELDS = [
    "sc:name", "sc:description", "sc:url", "sc:license", "sc:creator",
    "sc:publisher", "sc:datePublished", "sc:inLanguage",
    "cr:citeAs", "cr:isLiveDataset",
    "rai:dataCollection", "rai:dataCollectionType", "rai:dataCollectionMissingData",
    "rai:dataCollectionRawData", "rai:dataCollectionTimeframe",
    "rai:dataImputationProtocol", "rai:dataManipulationProtocol",
    "rai:dataPreprocessingProtocol", "rai:dataAnnotationProtocol",
    "rai:dataAnnotationPlatform", "rai:dataAnnotationAnalysis",
    "rai:annotationsPerItem", "rai:annotatorDemographics",
    "rai:machineAnnotationTools", "rai:dataReleaseMaintenancePlan",
    "rai:personalSensitiveInformation", "rai:dataSocialImpact",
    "rai:dataBiases", "rai:dataLimitations", "rai:dataUseCases",
]
assert len(CANONICAL_FIELDS) == 30
CANONICAL_FIELDS_SET = set(CANONICAL_FIELDS)

UNPREFIXED_TO_PREFIXED = {
    "name": "sc:name", "description": "sc:description", "url": "sc:url",
    "license": "sc:license", "creator": "sc:creator", "publisher": "sc:publisher",
    "datePublished": "sc:datePublished", "inLanguage": "sc:inLanguage",
    "citeAs": "cr:citeAs", "isLiveDataset": "cr:isLiveDataset",
}

# ── Load 102-paper canonical set ─────────────────────────────────────────
with open(REPO_ROOT / "data" / "agentic" / "dev_test_split.json") as f:
    split = json.load(f)
CANONICAL_PAPERS = set()
for k in ("dev", "test"):
    CANONICAL_PAPERS.update(split.get(k, []))
assert len(CANONICAL_PAPERS) == 102, f"expected 102 papers, got {len(CANONICAL_PAPERS)}"


# ── Filename → (annotator, phase) ────────────────────────────────────────
def parse_filename(filename: str, folder_kind: str):
    """
    folder_kind ∈ {"calibration", "main"}
    Returns dict with keys: annotator | "_PER_ROW_", phase, source_file
    Returns None if file should be skipped (e.g. matrix, field-defs).
    """
    if folder_kind == "calibration":
        stem = filename[:-len(".xlsx")]
        # Joan_Giner-Miguelez has a real hyphen we keep; underscores → spaces
        annotator = stem.replace("_", " ")
        return {"annotator": annotator, "phase": "calibration", "source_file": filename}

    # Main folder cases
    if filename in {"annotation_completion_matrix.xlsx",
                    "field_definitions_for_annotators_2026-04-20.xlsx"}:
        return None
    if filename.startswith("Phase2_"):
        stem = filename[len("Phase2_"):-len(".xlsx")]
        return {"annotator": stem.replace("_", " "), "phase": "phase2",
                "source_file": filename}
    if filename.endswith("_redistribution.xlsx"):
        stem = filename[:-len("_redistribution.xlsx")]
        return {"annotator": stem.replace("_", " "), "phase": "redistribution",
                "source_file": filename}
    if filename.endswith("_round3.xlsx"):
        stem = filename[:-len("_round3.xlsx")]
        return {"annotator": stem.replace("_", " "), "phase": "round3",
                "source_file": filename}
    if filename == "Paul_Gerry_dataCollectionType.xlsx":
        return {"annotator": "Paul Gerry", "phase": "dataCollectionType_pass",
                "source_file": filename}
    if filename.startswith("remaining_28_extras"):
        return {"annotator": "Anwai Archit", "phase": "final_sweep_28",
                "source_file": filename}
    if filename.startswith("remaining_208_ratings"):
        return {"annotator": "_PER_ROW_", "phase": "final_sweep_208",
                "source_file": filename}
    return None  # unknown → skip with warning


# ── Cell-value canonicalizers ─────────────────────────────────────────────
_RATING_RE = re.compile(r"^\s*([123])\b")


def canon_rating(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        if pd.isna(v):
            return None
        i = int(v)
        return i if i in (1, 2, 3) else None
    s = str(v).strip()
    m = _RATING_RE.match(s)
    return int(m.group(1)) if m else None


def canon_confidence(v):
    if v is None:
        return None
    s = str(v).strip()
    if s.lower() in ("high", "medium", "low"):
        return s.title()
    return None


def canon_field(v):
    if v is None:
        return None
    s = str(v).strip()
    if s in CANONICAL_FIELDS_SET:
        return s
    if s in UNPREFIXED_TO_PREFIXED:
        return UNPREFIXED_TO_PREFIXED[s]
    return None  # unmapped


def canon_str(v):
    if v is None:
        return None
    if isinstance(v, float) and pd.isna(v):
        return None
    s = str(v).strip()
    return s if s else None


# ── Per-file extractor ────────────────────────────────────────────────────
def find_header_row(path: Path, sheet: str, max_scan: int = 5) -> int:
    """Scan first `max_scan` rows for one that contains 'Dataset ID' + 'Field Name'."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None, engine="openpyxl",
                        nrows=max_scan, dtype=object)
    for i, row in raw.iterrows():
        vals = [str(v).strip() for v in row.tolist()]
        if "Dataset ID" in vals and "Field Name" in vals:
            return int(i)
    return 0


def load_one_file(path: Path, file_meta: dict, audit: dict):
    """Read the Annotations sheet; return list of canonical row-dicts."""
    is_calibration = file_meta["phase"] == "calibration"
    try:
        header_row = find_header_row(path, "Annotations")
        df = pd.read_excel(path, sheet_name="Annotations", header=header_row,
                           engine="openpyxl", dtype=object)
    except Exception as e:
        audit["read_errors"].append({"file": file_meta["source_file"], "error": str(e)})
        return []

    if df.empty:
        return []

    # Calibration files use binary Verdict (TRUE/FALSE) rubric — older pilot schema.
    # Main files use 1/2/3 Rating.
    if is_calibration:
        rating_col = next((c for c in df.columns
                           if "Verdict" in str(c) and "TRUE" in str(c).upper()),
                          None)
        if rating_col is None:
            audit["schema_drift"].append({"file": file_meta["source_file"],
                                           "missing_cols": ["Verdict (TRUE/FALSE)"],
                                           "found_cols": list(df.columns)})
            return []
        # Calibration files don't have Paper URL or Failure Mode columns.
    else:
        rating_col = "Rating (1=Correct, 2=Partially Correct, 3=Incorrect)"
        expected = {"#", "Dataset ID", "Field Name", "AI-Extracted Value",
                    rating_col, "Corrected Value", "Confidence", "Notes"}
        missing = expected - set(df.columns)
        if missing:
            audit["schema_drift"].append({"file": file_meta["source_file"],
                                           "missing_cols": sorted(missing),
                                           "found_cols": list(df.columns)})
            return []

    rows_out = []
    for _, r in df.iterrows():
        paper_id = canon_str(r.get("Dataset ID"))
        field_raw = canon_str(r.get("Field Name"))
        if not paper_id or not field_raw:
            continue
        # Drop SuperGPQA early
        if paper_id == "m-a-p_SuperGPQA":
            audit["dropped_supergpqa"] += 1
            continue
        if paper_id not in CANONICAL_PAPERS:
            audit["unknown_paper"][paper_id] += 1
            continue

        field_id = canon_field(field_raw)
        if field_id is None:
            audit["unmapped_field"][field_raw] += 1
            continue

        if is_calibration:
            v = r.get(rating_col)
            if isinstance(v, bool):
                rating = 1 if v else 3
            elif v is None or (isinstance(v, float) and pd.isna(v)):
                rating = None
            else:
                s = str(v).strip().upper()
                rating = 1 if s == "TRUE" else (3 if s == "FALSE" else None)
        else:
            rating = canon_rating(r.get(rating_col))
        if rating is None:
            audit["null_rating_skipped"] += 1
            continue

        rows_out.append({
            "paper_id": paper_id,
            "field_id": field_id,
            "annotator": file_meta["annotator"],  # may be _PER_ROW_; resolved later
            "phase": file_meta["phase"],
            "rating": rating,
            "extracted_value": canon_str(r.get("AI-Extracted Value")),
            "corrected_value": canon_str(r.get("Corrected Value")),
            "failure_mode": canon_str(r.get("Failure Mode")) if not is_calibration else None,
            "confidence": canon_confidence(r.get("Confidence")),
            "notes": canon_str(r.get("Notes")),
            "source_file": file_meta["source_file"],
        })

    # Per-row attribution for remaining_208_ratings: rows 1..148 → Ahmetcan,
    # last 60 → Berke (per project memory).
    if file_meta["annotator"] == "_PER_ROW_":
        n = len(rows_out)
        if n != 208:
            audit["remaining_208_count_mismatch"] = n
        # First (n-60) → Ahmetcan; last 60 → Berke. n must be ≥60.
        cutoff = max(0, n - 60)
        for i, row in enumerate(rows_out):
            row["annotator"] = "Ahmetcan Yavuz" if i < cutoff else "Berke Arda"

    return rows_out


# ── Drive ─────────────────────────────────────────────────────────────────
def main():
    audit = {
        "read_errors": [],
        "schema_drift": [],
        "dropped_supergpqa": 0,
        "unknown_paper": Counter(),
        "unmapped_field": Counter(),
        "null_rating_skipped": 0,
        "files_processed": [],
        "files_skipped": [],
    }

    all_main_rows = []
    all_calib_rows = []

    for fp in sorted(MAIN_DIR.glob("*.xlsx")):
        meta = parse_filename(fp.name, "main")
        if meta is None:
            audit["files_skipped"].append(fp.name)
            continue
        rows = load_one_file(fp, meta, audit)
        audit["files_processed"].append({"file": fp.name, "phase": meta["phase"],
                                          "annotator": meta["annotator"],
                                          "rows_kept": len(rows)})
        all_main_rows.extend(rows)

    for fp in sorted(CALIB_DIR.glob("*.xlsx")):
        meta = parse_filename(fp.name, "calibration")
        if meta is None:
            audit["files_skipped"].append(fp.name)
            continue
        rows = load_one_file(fp, meta, audit)
        audit["files_processed"].append({"file": fp.name, "phase": meta["phase"],
                                          "annotator": meta["annotator"],
                                          "rows_kept": len(rows)})
        all_calib_rows.extend(rows)

    # Orphan top-up files (one per annotator) live in Downloads/.
    for fp in sorted(DOWNLOADS.glob(ORPHAN_GLOB)):
        # Filename: CroissantMiner_orphan_topup_<YYYY-MM-DD>_<Name>.xlsx
        stem = fp.stem  # without .xlsx
        m = re.match(r"CroissantMiner_orphan_topup_\d{4}-\d{2}-\d{2}_(.+)$", stem)
        if not m:
            audit["files_skipped"].append(fp.name)
            continue
        annotator = m.group(1).replace("_", " ")
        meta = {"annotator": annotator, "phase": "orphan_topup", "source_file": fp.name}
        rows = load_one_file(fp, meta, audit)
        audit["files_processed"].append({"file": fp.name, "phase": meta["phase"],
                                          "annotator": meta["annotator"],
                                          "rows_kept": len(rows)})
        all_main_rows.extend(rows)

    df_main = pd.DataFrame(all_main_rows)
    df_calib = pd.DataFrame(all_calib_rows)

    # Coverage: distinct annotators per (paper, field) in main
    if not df_main.empty:
        cov = (df_main
               .groupby(["paper_id", "field_id"])["annotator"]
               .nunique()
               .reset_index(name="n_distinct_annotators"))
        hist = cov["n_distinct_annotators"].value_counts().sort_index().to_dict()
        orphans = cov[cov["n_distinct_annotators"] < 3].sort_values(
            ["n_distinct_annotators", "paper_id", "field_id"])
        orphans.to_csv(OUT_DIR / "_audit_orphans.csv", index=False)

        # Annotator name canonicalization audit
        annotator_counts = df_main["annotator"].value_counts().to_dict()
    else:
        hist, orphans, annotator_counts = {}, pd.DataFrame(), {}

    df_main.to_parquet(OUT_DIR / "ratings.parquet", index=False)
    df_calib.to_parquet(OUT_DIR / "calibration.parquet", index=False)

    audit_out = {
        "main_rows": len(df_main),
        "calib_rows": len(df_calib),
        "main_distinct_papers": int(df_main["paper_id"].nunique()) if len(df_main) else 0,
        "main_distinct_fields": int(df_main["field_id"].nunique()) if len(df_main) else 0,
        "main_distinct_annotators": int(df_main["annotator"].nunique()) if len(df_main) else 0,
        "calib_distinct_annotators": int(df_calib["annotator"].nunique()) if len(df_calib) else 0,
        "coverage_hist_main": {int(k): int(v) for k, v in hist.items()},
        "main_cells_with_rating": int(len(df_main.drop_duplicates(["paper_id", "field_id"]))) if len(df_main) else 0,
        "main_cells_target": 102 * 30,
        "annotator_row_counts_main": annotator_counts,
        "annotator_row_counts_calib": df_calib["annotator"].value_counts().to_dict() if len(df_calib) else {},
        "phase_row_counts_main": df_main["phase"].value_counts().to_dict() if len(df_main) else {},
        "dropped_supergpqa": audit["dropped_supergpqa"],
        "null_rating_skipped": audit["null_rating_skipped"],
        "unknown_paper_top": dict(audit["unknown_paper"].most_common(20)),
        "unmapped_field_top": dict(audit["unmapped_field"].most_common(20)),
        "schema_drift": audit["schema_drift"],
        "read_errors": audit["read_errors"],
        "files_processed": audit["files_processed"],
        "files_skipped": audit["files_skipped"],
    }
    with open(OUT_DIR / "_audit.json", "w") as f:
        json.dump(audit_out, f, indent=2, default=str)

    # ── Console summary ──
    print("\n=== Phase A ETL — summary ===")
    print(f"Main ratings:        {len(df_main):>6} rows  ({len(df_main.drop_duplicates(['paper_id','field_id'])) if len(df_main) else 0} cells)")
    print(f"Calibration ratings: {len(df_calib):>6} rows")
    print(f"Distinct annotators (main / calib): {audit_out['main_distinct_annotators']} / {audit_out['calib_distinct_annotators']}")
    print(f"Distinct papers in main:    {audit_out['main_distinct_papers']} / 102")
    print(f"Distinct fields in main:    {audit_out['main_distinct_fields']} / 30")
    print(f"\nCoverage histogram (cells × distinct-annotators in main):")
    for k in sorted(hist):
        bar = "█" * min(60, int(hist[k] / 50)) if hist[k] > 50 else "█" * max(1, hist[k] // 5)
        flag = "  ← UNDER TARGET" if k < 3 else ""
        print(f"  {k} annotators: {hist[k]:>5} cells {bar}{flag}")
    print(f"\nDropped: SuperGPQA rows {audit['dropped_supergpqa']}, null-rating rows {audit['null_rating_skipped']}")
    print(f"Unknown paper-IDs encountered: {sum(audit['unknown_paper'].values())}")
    print(f"Unmapped field strings: {sum(audit['unmapped_field'].values())}")
    print(f"\nWrote:")
    print(f"  {OUT_DIR/'ratings.parquet'}")
    print(f"  {OUT_DIR/'calibration.parquet'}")
    print(f"  {OUT_DIR/'_audit.json'}")
    print(f"  {OUT_DIR/'_audit_orphans.csv'}  ({len(orphans) if isinstance(orphans, pd.DataFrame) else 0} cells under 3 raters)")


if __name__ == "__main__":
    main()
