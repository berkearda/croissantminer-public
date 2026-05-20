"""
Phase B — Gold derivation, annotator demographics, and inter-annotator agreement.

Inputs:
  data/annotations/ratings.parquet          — Phase A output (raw names)
  data/annotations/calibration.parquet      — pilot ratings
  <Downloads>/CroissantMiner Annotation Study - Register Your Interest (Yanıtlar) (5).xlsx

Outputs:
  data/annotations/gold.parquet             — one row per (paper_id, field_id)
  data/annotations/annotators.parquet       — pseudonymized roster + demographics
  data/annotations/iaa.parquet              — per-field Krippendorff α + bootstrap CI
  data/annotations/_adjudication_queue.csv  — tie/contested cells for senior review
  data/annotations/_phase_b_audit.json      — summary stats
  data/annotations/private/annotator_id_map.csv — name → integer-ID (NEVER released)
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import krippendorff

REPO_ROOT = Path(__file__).resolve().parents[2]
ANNOT_DIR = REPO_ROOT / "data" / "annotations"
PRIVATE_DIR = ANNOT_DIR / "private"
PRIVATE_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_paths():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-file", type=Path,
                        default=os.environ.get("CM_REGISTER_FILE"),
                        help="Path to the annotator registration spreadsheet "
                             "(Excel export of the Google Form).")
    args = parser.parse_args()
    if args.register_file is None:
        parser.error("--register-file is required (or set CM_REGISTER_FILE env var).")
    return args


_ARGS = _resolve_paths()
REG_FILE = _ARGS.register_file

RATINGS_FP = ANNOT_DIR / "ratings.parquet"
CALIB_FP = ANNOT_DIR / "calibration.parquet"

# Phase priority for dedup: keep the latest rating per (annotator, paper, field).
PHASE_PRIORITY = {
    "phase2": 1,
    "redistribution": 2,
    "round3": 3,
    "final_sweep_208": 4,
    "final_sweep_28": 4,
    "dataCollectionType_pass": 4,
    "orphan_topup": 5,
}

# Canonicalize annotator names: ratings.parquet name → registration-form canonical.
# Only co-author entries are kept here in the public release. The remainder of the
# mapping for non-co-author annotators is loaded at runtime from a private CSV
# (data/annotations/private/annotator_aliases.csv, NEVER released).
NAME_CANONICAL = {
    "Berke": "Berke Arda",
    "Berke Arda": "Berke Arda",
    "Joan Giner Miguelez": "Joan Giner-Miguelez",
    "Joan Giner-Miguelez": "Joan Giner-Miguelez",
}
_PRIVATE_ALIASES = PRIVATE_DIR / "annotator_aliases.csv"
if _PRIVATE_ALIASES.exists():
    NAME_CANONICAL.update(
        dict(pd.read_csv(_PRIVATE_ALIASES).itertuples(index=False, name=None))
    )

# Stubs for organizers / late additions not in the registration form.
NON_REGISTERED_STUBS = {
    "Berke Arda": {
        "role": "PhD Student",
        "affiliation": "ETH Zurich",
        "ml_familiarity": "Very familiar - I regularly work with ML datasets and their metadata",
        "paper_experience": "Yes, frequently",
        "hours_dedicated": "10+",
        "registered": False,
    },
    "Paul Gerry": {
        "role": "ML Researcher",
        "affiliation": "Unknown / late addition",
        "ml_familiarity": None,
        "paper_experience": None,
        "hours_dedicated": None,
        "registered": False,
    },
}


# ── Load registration ─────────────────────────────────────────────────────
def load_registration() -> dict:
    """Return canonical_name → demographics dict (one row per person)."""
    df = pd.read_excel(REG_FILE, engine="openpyxl", dtype=object)
    df.columns = [c.strip() for c in df.columns]

    out = {}
    for _, r in df.iterrows():
        name = str(r.get("Full Name", "")).strip()
        if not name:
            continue
        canon = NAME_CANONICAL.get(name, name)
        # Skip duplicate registrations (some annotators submitted the form twice)
        if canon in out:
            continue
        out[canon] = {
            "role": str(r.get("Current Role", "")).strip() or None,
            "affiliation": str(r.get("Affiliation", "")).strip() or None,
            "ml_familiarity": str(r.get(
                "How familiar are you with ML datasets and their documentation?", "")
            ).strip() or None,
            "paper_experience": str(r.get(
                "Have you read or worked with academic papers describing ML datasets?", "")
            ).strip() or None,
            "hours_dedicated": str(r.get(
                "How many hours can you dedicate to this task over the next ~7-10 days?", "")
            ).strip() or None,
            "registered": True,
        }
    # Add non-registered stubs (Berke, Paul)
    for name, stub in NON_REGISTERED_STUBS.items():
        if name not in out:
            out[name] = stub
    return out


# ── Canonicalize ratings & dedup ──────────────────────────────────────────
def canonicalize_and_dedup(ratings: pd.DataFrame) -> pd.DataFrame:
    """Apply NAME_CANONICAL mapping and keep latest-phase row per (annotator, paper, field)."""
    df = ratings.copy()
    df["annotator"] = df["annotator"].map(lambda n: NAME_CANONICAL.get(n, n))
    df["_priority"] = df["phase"].map(PHASE_PRIORITY).fillna(0)
    df = df.sort_values(["annotator", "paper_id", "field_id", "_priority"])
    df = df.drop_duplicates(["annotator", "paper_id", "field_id"], keep="last")
    df = df.drop(columns=["_priority"])
    return df


# ── Build annotators table ────────────────────────────────────────────────
def build_annotators(ratings: pd.DataFrame, registration: dict) -> pd.DataFrame:
    """Pseudonymize annotators with deterministic A01..AN integer IDs."""
    counts = ratings["annotator"].value_counts()
    phases = ratings.groupby("annotator")["phase"].apply(
        lambda s: ",".join(sorted(set(s)))).to_dict()

    rows = []
    for i, name in enumerate(sorted(counts.index), start=1):
        demo = registration.get(name, {})
        rows.append({
            "annotator_id": f"A{i:02d}",
            "n_ratings": int(counts[name]),
            "phases_active": phases.get(name, ""),
            "role": demo.get("role"),
            "affiliation": demo.get("affiliation"),
            "ml_familiarity": demo.get("ml_familiarity"),
            "paper_experience": demo.get("paper_experience"),
            "hours_dedicated": demo.get("hours_dedicated"),
            "registered": demo.get("registered", False),
        })
    df = pd.DataFrame(rows)
    # Private name → ID map (gitignored)
    map_df = pd.DataFrame([{"annotator_id": r["annotator_id"], "real_name": n}
                           for n, r in zip(sorted(counts.index), rows)])
    return df, map_df


# ── Build gold ────────────────────────────────────────────────────────────
def build_gold(ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per (paper_id, field_id) with majority-vote gold + agreement metadata."""
    out = []
    for (pid, fid), grp in ratings.groupby(["paper_id", "field_id"]):
        n = len(grp)
        rating_counts = Counter(grp["rating"].astype(int).tolist())
        mode_rating, mode_count = rating_counts.most_common(1)[0]
        # Unanimous, majority, or tie?
        if mode_count == n:
            method = f"unanimous_{n}of{n}"
        elif mode_count > n / 2:
            method = f"majority_{mode_count}of{n}"
        else:
            method = "tie_split"

        # Gold value: if mode = 1 (Correct), use the AI extraction; otherwise use the
        # most-common corrected_value among raters who voted for the mode.
        if mode_rating == 1:
            non_null = grp["extracted_value"].dropna()
            gold_value = non_null.iloc[0] if len(non_null) else None
        else:
            mode_rows = grp[grp["rating"].astype(int) == mode_rating]
            corr_counts = Counter(c for c in mode_rows["corrected_value"].dropna() if c)
            gold_value = corr_counts.most_common(1)[0][0] if corr_counts else None

        # If tie, defer gold value to adjudication
        if method == "tie_split":
            gold_value_final = None
        else:
            gold_value_final = gold_value

        out.append({
            "paper_id": pid,
            "field_id": fid,
            "gold_value": gold_value_final,
            "gold_rating": int(mode_rating) if method != "tie_split" else None,
            "gold_method": method,
            "n_raters": n,
            "n_agree": mode_count,
            "consensus_pct": round(100 * mode_count / n, 1),
            "adjudicator_id": None,
            "adjudication_notes": None,
        })
    return pd.DataFrame(out).sort_values(["paper_id", "field_id"]).reset_index(drop=True)


# ── Agreement helpers (raw %, Gwet's AC1) ─────────────────────────────────
def _pairwise_agreement_per_paper(col: np.ndarray) -> float | None:
    """For a single paper's rating column (one value per rater, NaN if absent),
    return fraction of rater-pairs that agree. None if <2 raters."""
    vals = col[~np.isnan(col)]
    n = len(vals)
    if n < 2:
        return None
    counts = Counter(vals.tolist())
    agreeing_pairs = sum(c * (c - 1) // 2 for c in counts.values())
    total_pairs = n * (n - 1) // 2
    return agreeing_pairs / total_pairs if total_pairs > 0 else None


def compute_agreement_metrics(mat: np.ndarray) -> dict:
    """Compute raw % agreement (pairwise + unanimous) + Gwet's AC1 from
    a [n_raters × n_papers] matrix with NaN for missing.
    """
    n_papers = mat.shape[1]
    pairwise = [_pairwise_agreement_per_paper(mat[:, j]) for j in range(n_papers)]
    pairwise = [x for x in pairwise if x is not None]
    pct_pairwise = float(np.mean(pairwise)) if pairwise else None

    # Unanimous: all raters who voted on this paper agreed
    n_unanimous = 0
    n_papers_with_2plus = 0
    for j in range(n_papers):
        col = mat[:, j]
        vals = col[~np.isnan(col)]
        if len(vals) >= 2:
            n_papers_with_2plus += 1
            if len(set(vals.tolist())) == 1:
                n_unanimous += 1
    pct_unanimous = (n_unanimous / n_papers_with_2plus) if n_papers_with_2plus else None

    # Gwet's AC1: Pa - Pe(γ) / 1 - Pe(γ)
    # π_k = proportion of all ratings in category k (across raters & papers)
    # Pe(γ) = (1/(q-1)) * Σ_k π_k (1 - π_k), q = number of categories observed
    all_ratings = mat[~np.isnan(mat)].tolist()
    if len(all_ratings) < 2:
        ac1 = None
    else:
        cat_counts = Counter(all_ratings)
        total = sum(cat_counts.values())
        q = len(cat_counts)
        if q < 2:
            ac1 = 1.0  # only one category seen → perfect agreement, Pe=0
        else:
            pi = {k: c / total for k, c in cat_counts.items()}
            pe = (1.0 / (q - 1)) * sum(p * (1 - p) for p in pi.values())
            pa = pct_pairwise if pct_pairwise is not None else 0.0
            ac1 = (pa - pe) / (1 - pe) if pe < 1 else None

    return {
        "pct_pairwise_agreement": (round(pct_pairwise, 4) if pct_pairwise is not None else None),
        "pct_unanimous": (round(pct_unanimous, 4) if pct_unanimous is not None else None),
        "n_unanimous_cells": n_unanimous,
        "n_cells_with_2plus_raters": n_papers_with_2plus,
        "gwet_ac1": (round(ac1, 4) if ac1 is not None else None),
    }


# ── Krippendorff's alpha per field with bootstrap CI ──────────────────────
def compute_iaa(ratings: pd.DataFrame, level: str = "ordinal",
                n_bootstrap: int = 1000, seed: int = 42) -> pd.DataFrame:
    """For each field, build [annotators × papers] matrix and compute α + 95% CI."""
    rng = np.random.default_rng(seed)
    rows = []

    annotator_to_idx = {a: i for i, a in enumerate(sorted(ratings["annotator"].unique()))}
    n_annotators = len(annotator_to_idx)

    for fid in sorted(ratings["field_id"].unique()):
        sub = ratings[ratings["field_id"] == fid]
        papers = sorted(sub["paper_id"].unique())
        paper_to_idx = {p: i for i, p in enumerate(papers)}

        # Build NaN-padded matrix [annotators × papers]
        mat = np.full((n_annotators, len(papers)), np.nan)
        for _, r in sub.iterrows():
            mat[annotator_to_idx[r["annotator"]], paper_to_idx[r["paper_id"]]] = r["rating"]

        # Drop annotator rows that are all-NaN for this field
        keep_rows = ~np.all(np.isnan(mat), axis=1)
        mat_active = mat[keep_rows]
        if mat_active.shape[0] < 2 or mat_active.shape[1] < 2:
            rows.append({"field_id": fid, "level": level,
                         "alpha": None, "ci_low": None, "ci_high": None,
                         "n_papers": int(mat_active.shape[1]),
                         "n_active_annotators": int(mat_active.shape[0]),
                         "note": "insufficient data"})
            continue

        try:
            alpha = krippendorff.alpha(reliability_data=mat_active,
                                        level_of_measurement=level)
        except Exception as e:
            rows.append({"field_id": fid, "level": level,
                         "alpha": None, "ci_low": None, "ci_high": None,
                         "n_papers": int(mat_active.shape[1]),
                         "n_active_annotators": int(mat_active.shape[0]),
                         "note": f"alpha-error: {e}"})
            continue

        # Bootstrap over papers (clustered): resample columns with replacement
        boot_alphas = []
        n_papers = mat_active.shape[1]
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_papers, size=n_papers)
            boot_mat = mat_active[:, idx]
            try:
                a = krippendorff.alpha(reliability_data=boot_mat,
                                        level_of_measurement=level)
                if not np.isnan(a):
                    boot_alphas.append(a)
            except Exception:
                pass

        ci_low, ci_high = (np.percentile(boot_alphas, [2.5, 97.5]).tolist()
                           if boot_alphas else (None, None))

        # Raw % agreement + Gwet's AC1 (chance-corrected, robust to prevalence skew)
        agree = compute_agreement_metrics(mat_active)

        # Bootstrap CI for AC1 too (same column-resample as α)
        boot_ac1 = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_papers, size=n_papers)
            boot_mat = mat_active[:, idx]
            try:
                a = compute_agreement_metrics(boot_mat).get("gwet_ac1")
                if a is not None and not np.isnan(a):
                    boot_ac1.append(a)
            except Exception:
                pass
        ac1_lo, ac1_hi = (np.percentile(boot_ac1, [2.5, 97.5]).tolist()
                          if boot_ac1 else (None, None))

        rows.append({
            "field_id": fid,
            "level": level,
            "alpha": round(float(alpha), 4),
            "alpha_ci_low": round(float(ci_low), 4) if ci_low is not None else None,
            "alpha_ci_high": round(float(ci_high), 4) if ci_high is not None else None,
            "gwet_ac1": agree["gwet_ac1"],
            "gwet_ac1_ci_low": round(float(ac1_lo), 4) if ac1_lo is not None else None,
            "gwet_ac1_ci_high": round(float(ac1_hi), 4) if ac1_hi is not None else None,
            "pct_pairwise_agreement": agree["pct_pairwise_agreement"],
            "pct_unanimous": agree["pct_unanimous"],
            "n_unanimous_cells": agree["n_unanimous_cells"],
            "n_cells_with_2plus_raters": agree["n_cells_with_2plus_raters"],
            "n_papers": int(mat_active.shape[1]),
            "n_active_annotators": int(mat_active.shape[0]),
            "n_total_ratings": int(np.count_nonzero(~np.isnan(mat_active))),
            "note": None,
        })

    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    print("Loading inputs...")
    registration = load_registration()
    ratings = pd.read_parquet(RATINGS_FP)
    print(f"  {len(ratings)} raw ratings; {ratings['annotator'].nunique()} raw names")

    ratings_canon = canonicalize_and_dedup(ratings)
    print(f"  After canonicalize+dedup: {len(ratings_canon)} ratings; "
          f"{ratings_canon['annotator'].nunique()} canonical annotators")

    annotators_df, name_map = build_annotators(ratings_canon, registration)
    print(f"  Annotators: {len(annotators_df)}")

    print("\nBuilding gold...")
    gold_df = build_gold(ratings_canon)
    method_counts = gold_df["gold_method"].value_counts().to_dict()
    print(f"  Gold cells: {len(gold_df)}")
    print(f"  Method distribution: {method_counts}")

    print("\nComputing Krippendorff α (ordinal, 1000-bootstrap)...")
    iaa_df = compute_iaa(ratings_canon, level="ordinal", n_bootstrap=1000)
    print(f"  Field α range: "
          f"min={iaa_df['alpha'].min():.3f}, "
          f"max={iaa_df['alpha'].max():.3f}, "
          f"median={iaa_df['alpha'].median():.3f}")

    # Adjudication queue: tie cells + low-consensus majority cells
    adj_q = gold_df[
        (gold_df["gold_method"] == "tie_split")
        | (gold_df["consensus_pct"] < 60.0)
    ].copy()
    print(f"\nAdjudication queue (tie or <60% consensus): {len(adj_q)} cells")

    # Write outputs
    annotators_df.to_parquet(ANNOT_DIR / "annotators.parquet", index=False)
    gold_df.to_parquet(ANNOT_DIR / "gold.parquet", index=False)
    iaa_df.to_parquet(ANNOT_DIR / "iaa.parquet", index=False)
    adj_q.to_csv(ANNOT_DIR / "_adjudication_queue.csv", index=False)
    name_map.to_csv(PRIVATE_DIR / "annotator_id_map.csv", index=False)

    # Console summary
    print("\n=== Phase B summary ===")
    print(f"Annotators (pseudonymized): {len(annotators_df)}")
    print(f"  Registered: {annotators_df['registered'].sum()}/{len(annotators_df)}")
    print(f"\nGold cells: {len(gold_df)} (target 3060)")
    for k, v in sorted(method_counts.items()):
        print(f"  {k:>22}: {v:>4}")

    print("\nIAA per field (sorted by α):")
    print(iaa_df.sort_values("alpha", na_position="last")[
        ["field_id", "alpha", "gwet_ac1", "pct_pairwise_agreement", "pct_unanimous",
         "n_active_annotators"]
    ].to_string(index=False))

    audit = {
        "n_ratings_after_dedup": len(ratings_canon),
        "n_annotators_canonical": int(ratings_canon["annotator"].nunique()),
        "n_gold_cells": len(gold_df),
        "gold_method_distribution": method_counts,
        "n_adjudication_needed": len(adj_q),
        "iaa_summary": {
            "alpha_min": float(iaa_df["alpha"].min()),
            "alpha_max": float(iaa_df["alpha"].max()),
            "alpha_median": float(iaa_df["alpha"].median()),
            "gwet_ac1_min": float(iaa_df["gwet_ac1"].min()),
            "gwet_ac1_max": float(iaa_df["gwet_ac1"].max()),
            "gwet_ac1_median": float(iaa_df["gwet_ac1"].median()),
            "pct_pairwise_min": float(iaa_df["pct_pairwise_agreement"].min()),
            "pct_pairwise_max": float(iaa_df["pct_pairwise_agreement"].max()),
            "pct_pairwise_median": float(iaa_df["pct_pairwise_agreement"].median()),
        },
    }
    with open(ANNOT_DIR / "_phase_b_audit.json", "w") as f:
        json.dump(audit, f, indent=2, default=str)

    print(f"\nWrote:")
    print(f"  {ANNOT_DIR/'gold.parquet'}")
    print(f"  {ANNOT_DIR/'annotators.parquet'}")
    print(f"  {ANNOT_DIR/'iaa.parquet'}")
    print(f"  {ANNOT_DIR/'_adjudication_queue.csv'}  ({len(adj_q)} cells)")
    print(f"  {ANNOT_DIR/'_phase_b_audit.json'}")
    print(f"  {PRIVATE_DIR/'annotator_id_map.csv'}  (gitignore me)")


if __name__ == "__main__":
    main()
