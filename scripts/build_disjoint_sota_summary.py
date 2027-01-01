#!/usr/bin/env python3
"""Generate the living strictly-0%-overlap % SoTA summary & Step-1500 comparison report.

Outputs:
  - ``experiments/reports/disjoint_sota_summary.md``
  - ``experiments/reports/disjoint_sota_summary.json``

Scientific hygiene:
  - Headline leaderboard keeps ONLY strictly 0%-overlap panels (0% overlap with BOTH
    Presto training/embargo AND the compared external predictors' training sets,
    ``test_accessed = False``).
  - Retires legacy/overlapping in-loop panels (Dec-10 IC50-I/II, Dec-2 Part B 1:99/1:999,
    tiny clean74 HL-I / n=28 HL-II, legacy CD8/CD4, Cattle/Pig, unverified RT/IM) from the
    canonical leaderboard.
  - Keeps Hitlist training corpus version (``Data``) strictly distinct from ``Wave`` and
    ``Model`` architecture.
  - Auto-discovers newly completed Wave G2 (and future) ``disjoint_14panel_eval*.json`` and
    ``val_trajectory.jsonl`` files on re-run.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
DEFAULT_MD_OUT = EXPERIMENTS_DIR / "reports" / "disjoint_sota_summary.md"
DEFAULT_JSON_OUT = EXPERIMENTS_DIR / "reports" / "disjoint_sota_summary.json"

# Strictly 0%-overlap External SoTA denominators (2026-12-29 verified disjoint benchmark)
DISJOINT_SOTA: dict[str, float] = {
    "i_sa": 0.3818,  # Class I Single-Allele Elution 1:99 PPV (BigMHC_EL)
    "i_ma": 0.2458,  # Class I Multi-Allele Diploid Elution 1:99 PPV (BigMHC_EL)
    "ii_sa": 0.1500,  # Class II Single-Allele Elution 1:99 PPV (NetMHCIIpan 4.3 EL)
    "ii_ma": 0.1200,  # Class II Multi-Allele Diploid Elution 1:99 PPV (NetMHCIIpan 4.3 EL)
    "ii_rad": 0.6936,  # Class II Competitive Radiometric IC50 Spearman (NetMHCIIpan 4.3 BA)
    "ii_flu": 0.2677,  # Class II Competitive Fluorescence IC50 Spearman (NetMHCIIpan 4.3 BA)
    "i_td50": 0.3519,  # Class I Post-2016 Thermal Stability Td50 Spearman (NetMHCstabpan 1.0)
    "cd8_cyt": 0.6324,  # CD8+ Cytokine / Soluble Factor AUROC (NetMHCpan 4.2 EL)
    "cd8_hum": 0.6542,  # CD8+ Human 8-15mer Macro AUROC (NetMHCpan 4.2 EL proxy)
    "cd4_cyt": 0.6945,  # CD4+ Cytokine / Soluble Factor AUROC (NetMHCIIpan 4.3 BA)
    "cd4_act": 0.6263,  # CD4+ Activation / Proliferation AUROC (NetMHCIIpan 4.3 EL)
    "cd4_mul": 0.7691,  # CD4+ pMHC Multimer AUROC (NetMHCIIpan 4.3 EL)
    # Supplemental 0%-overlap diagnostics (excluded from Mean-12 to avoid double-counting)
    "ii_fam": 0.2743,  # Class II Peptide-Family-Balanced BA (#289) Spearman (NetMHCIIpan 4.3 BA)
    "ii_wa": 0.3817,  # Class II Codex-676 Within-Allele BA Spearman (NetMHCIIpan 4.3e BA)
    "ii_chk": 0.6029,  # Zero-Shot Chicken MHC-II BLB*02:01 Zero-Flank AUROC (NetMHCIIpan 4.3 BA)
}

CORE12_KEYS: tuple[str, ...] = (
    "i_sa",
    "i_ma",
    "ii_sa",
    "ii_ma",
    "ii_rad",
    "ii_flu",
    "i_td50",
    "cd8_cyt",
    "cd8_hum",
    "cd4_cyt",
    "cd4_act",
    "cd4_mul",
)

LEGACY_S14_MAP: dict[str, str] = {
    "i_sa": "sa_i",
    "i_ma": "ma_i",
    "ii_sa": "sa_ii",
    "ii_ma": "ma_ii",
    "ii_rad": "ba2_radio",
    "ii_flu": "ba2_fluor",
    "i_td50": "td50",
    "cd8_cyt": "tc1_sf",
    "cd8_hum": "tc1_human",
    "cd4_cyt": "tc2_sf",
    "cd4_act": "tc2_act",
    "cd4_mul": "tc2_mult",
}

# Legacy in-loop denominators (used ONLY in Section 2 historical Step-1500 bridge table)
INLOOP_SOTA: dict[str, float] = {
    "ppv_1to99_I_pres": 0.5550,
    "ppv_1to99_II_pres": 0.4333,
    "ic50_i": 0.7584,
    "ic50_ii": 0.7779,
    "hl_clean74_rho": 0.2903,
    "cd8_macro_auc": 0.6735,
    "cd4_macro_auc": 0.6454,
    "rt_unseen_study": 0.9211,
    "im_within_run": 0.9529,
}

M6_KEYS: tuple[str, ...] = (
    "ppv_1to99_I_pres",
    "ppv_1to99_II_pres",
    "ic50_i",
    "ic50_ii",
    "hl_clean74_rho",
    "cd8_macro_auc",
)

GLOSSARY_ROWS: tuple[tuple[str, str, str, str], ...] = (
    (
        "**`Data`**",
        "Hitlist training corpus version (`v16`, `v17`, `v19`, `v20`, `v21`)",
        "Release",
        "Distinct from model architecture",
    ),
    (
        "**`Mean` / `Med`**",
        "Unweighted **mean** / **median** across the 12 core disjoint panels (`I-SA`..`CD4Mu`)",
        "`% SoTA`",
        "`100.0%`",
    ),
    (
        "**`I-SA`**",
        "Class I Single-Allele Elution (`4` alleles, `197` pos + `19,503` decoys, 1:99)",
        "Macro PPV@1:99",
        "BigMHC_EL (`0.3818`)",
    ),
    (
        "**`I-MA`**",
        "Class I Multi-Allele Diploid Elution (`6` bags, `240` pos + `23,760` decoys, 1:99)",
        "Macro PPV@1:99",
        "BigMHC_EL (`0.2458`)",
    ),
    (
        "**`II-SA`**",
        "Class II Single-Allele Elution (`4` alleles, `198` pos + `19,602` decoys, 1:99)",
        "Macro PPV@1:99",
        "NetMHCIIpan 4.3 EL (`0.1500`)",
    ),
    (
        "**`II-MA`**",
        "Class II Multi-Allele Diploid Elution (`1` bag, `150` pos + `14,850` decoys, 1:99)",
        "PPV@1:99",
        "NetMHCIIpan 4.3 EL (`0.1200`)",
    ),
    (
        "**`II-Rad`**",
        "Class II Binding Affinity — Radiometric IC50 (`n=374`, `30` alleles)",
        "Spearman ρ",
        "NetMHCIIpan 4.3 BA (`0.6936`)",
    ),
    (
        "**`II-Flu`**",
        "Class II Binding Affinity — Fluorescence IC50 (`n=555`, `14` alleles)",
        "Spearman ρ",
        "NetMHCIIpan 4.3 BA (`0.2677`)",
    ),
    (
        "**`I-Td50`**",
        "Class I Thermal Stability ($T_{d50}$, Jappe 2020 post-2016, `n=394`)",
        "Spearman ρ",
        "NetMHCstabpan 1.0 (`0.3519`)",
    ),
    (
        "**`CD8Cy`**",
        "CD8+ T-Cell Cytokine / Soluble Factor (`n=1,053`, `427` pos)",
        "AUROC",
        "NetMHCpan 4.2 EL (`0.6324`)",
    ),
    (
        "**`CD8Hu`**",
        "CD8+ Human 8–15mer Macro (`n=287`, `148` peptides)",
        "Macro AUROC",
        "NetMHCpan 4.2 EL proxy (`0.6542`)",
    ),
    (
        "**`CD4Cy`**",
        "CD4+ T-Cell Cytokine / Soluble Factor (`n=3,491`, `2,165` pos)",
        "AUROC",
        "NetMHCIIpan 4.3 BA (`0.6945`)",
    ),
    (
        "**`CD4Ac`**",
        "CD4+ T-Cell Activation / Proliferation (`n=3,053`, `1,292` pos)",
        "AUROC",
        "NetMHCIIpan 4.3 EL (`0.6263`)",
    ),
    (
        "**`CD4Mu`**",
        "CD4+ T-Cell pMHC Multimer (`n=490`, `289` pos)",
        "AUROC",
        "NetMHCIIpan 4.3 EL (`0.7691`)",
    ),
    (
        "**`II-Fam`** *(diag)*",
        "Class II Peptide-Family BA (`#289`, `208` families, `n=1,363`; excluded from `Mean`)",
        "Fam-bal ρ",
        "NetMHCIIpan 4.3 BA (`0.2743`)",
    ),
    (
        "**`II-WA`** *(diag)*",
        "Class II Codex-676 Within-Allele BA (`13` alleles, `n=676`; excluded from `Mean`)",
        "Within-allele ρ",
        "NetMHCIIpan 4.3e BA (`0.3817`)",
    ),
    (
        "**`II-Chk`** *(diag)*",
        "Zero-Shot Chicken MHC-II `BLB*02:01` Zero-Flank (`n_pos=200`; excluded from `Mean`)",
        "AUROC",
        "NetMHCIIpan 4.3 BA (`0.6029`)",
    ),
)


@dataclass(frozen=True)
class DisjointRow:
    """One evaluated checkpoint in the canonical 0%-overlap leaderboard."""

    data: str
    wave: str
    model: str
    step: int
    schedule_note: str
    metrics: dict[str, float | None]
    source: str


@dataclass(frozen=True)
class Step1500Row:
    """One V9 checkpoint evaluated at Step 1,500 (or closest >=1,500 for eval_every=800)."""

    data: str
    wave: str
    model: str
    eval_step: int
    max_step: int
    phase: str
    metrics: dict[str, float | None]
    source: str


def _pct(val: float | None, denom: float) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return 100.0 * f / denom


def _fmt(val: float | None, bold: bool = False) -> str:
    if val is None:
        return "—"
    s = f"{val:.1f}"
    return f"**{s}**" if bold else s


def extract_disjoint_metrics(ck: dict[str, Any]) -> dict[str, float | None]:
    """Extract all 12 core + 2 BA supplemental strictly-disjoint % SoTA metrics."""
    out: dict[str, float | None] = {}
    s14 = (ck.get("sota_14panel_summary") or {}).get("panels") or {}
    if isinstance(s14, dict):
        for new_k, old_k in LEGACY_S14_MAP.items():
            panel = s14.get(old_k)
            if isinstance(panel, dict):
                if panel.get("pct_sota") is not None:
                    out[new_k] = float(panel["pct_sota"])
                elif panel.get("raw") is not None:
                    out[new_k] = _pct(panel["raw"], DISJOINT_SOTA[new_k])

    el1 = ck.get("v16_disjoint_elution_i_val") or {}
    ma1 = ck.get("v16_disjoint_multiallele_elution_i_val") or {}
    el2 = ck.get("v16_disjoint_elution_ii_val") or {}
    ma2 = ck.get("v16_disjoint_multiallele_elution_ii_val") or {}
    ba2 = ck.get("v16_nonoverlap_cls2_ba_val") or {}
    ba2_by = ba2.get("by_assay") or {}
    pf = ck.get("v16_peptide_family_289_disjoint_cls2") or {}
    c6 = ck.get("codex_676_cls2") or {}
    st = ck.get("oos_stability") or {}
    tc1 = ck.get("v16_disjoint_tcell_i_val") or {}
    tc1_by = tc1.get("by_family") or {}
    tc1h = ck.get("v16_disjoint_tcell_i_human_8_15_val") or {}
    tc2 = ck.get("v16_disjoint_tcell_ii_val") or {}
    tc2_by = tc2.get("by_family") or {}

    def _fill(key: str, raw: Any) -> None:
        if out.get(key) is None and raw is not None:
            out[key] = _pct(raw, DISJOINT_SOTA[key])

    _fill("i_sa", el1.get("ppv_1to99_pres"))
    _fill("i_ma", ma1.get("ppv_1to99_pres"))
    _fill("ii_sa", el2.get("ppv_1to99_pres"))
    _fill("ii_ma", ma2.get("ppv_1to99_pres"))
    _fill("ii_rad", (ba2_by.get("ic50__competitive__radioactivity") or {}).get("spearman"))
    _fill(
        "ii_flu",
        (ba2_by.get("ic50__competitive__fluorescence_or_luminescence") or {}).get("spearman"),
    )
    _fill("i_td50", (st.get("jappe_td50_disjoint") or {}).get("spearman"))
    _fill(
        "cd8_cyt",
        (tc1_by.get("soluble_factor_release") or tc1_by.get("soluble_factor") or {}).get("auroc"),
    )
    _fill("cd8_hum", tc1h.get("macro_auroc"))
    _fill(
        "cd4_cyt",
        (tc2_by.get("soluble_factor_release") or tc2_by.get("soluble_factor") or {}).get("auroc"),
    )
    _fill(
        "cd4_act",
        (tc2_by.get("activation_or_proliferation") or tc2_by.get("activation") or {}).get("auroc"),
    )
    _fill("cd4_mul", (tc2_by.get("pmhc_multimer") or tc2_by.get("multimer") or {}).get("auroc"))

    _fill("ii_fam", pf.get("fam_balanced_spearman"))
    if c6.get("pct_sota_within_allele") is not None:
        out["ii_wa"] = float(c6["pct_sota_within_allele"])
    else:
        _fill("ii_wa", c6.get("within_allele_spearman"))

    vals12: list[float] = [v for k in CORE12_KEYS if (v := out.get(k)) is not None]
    out["mean12"] = sum(vals12) / len(vals12) if len(vals12) == len(CORE12_KEYS) else None
    out["med12"] = statistics.median(vals12) if len(vals12) == len(CORE12_KEYS) else None
    return out


def _extract_chicken_from_summary(summary_path: Path) -> float | None:
    if not summary_path.exists():
        return None
    try:
        s = _as_dict(json.loads(summary_path.read_text(encoding="utf-8")))
    except Exception:
        return None
    fv = _as_dict(s.get("final_val"))
    sb = _as_dict(fv.get("sota_scoreboard"))
    ext = _as_dict(sb.get("extended_pct_sota"))
    ch = _as_dict(ext.get("chicken_clsII_zero_flank"))
    if ch.get("pct_of_sota") is not None:
        return float(ch["pct_of_sota"])
    return None


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _load_json(path: Path) -> dict[str, Any]:
    return _as_dict(json.loads(path.read_text(encoding="utf-8")))


def _new_provenance_tracker() -> dict[str, list[str]]:
    return {
        "attested_test_free_sources": [],
        "unknown_provenance_sources": [],
        "excluded_test_accessed_sources": [],
    }


def _load_disjoint_envelope(
    path: Path,
    *,
    exp_root: Path,
    provenance: dict[str, list[str]] | None = None,
) -> dict[str, Any] | None:
    """Validate input envelope ``test_accessed`` provenance before admitting rows (#338).

    - ``test_accessed is True`` -> reject rows and record in ``excluded_test_accessed_sources``.
    - ``test_accessed is False`` -> record in ``attested_test_free_sources``.
    - Missing / non-bool -> record in ``unknown_provenance_sources`` (legacy metadata).
    """
    env = _load_json(path)
    rel = str(path.relative_to(exp_root))
    ta = env.get("test_accessed")
    if ta is True:
        if provenance is not None and rel not in provenance["excluded_test_accessed_sources"]:
            provenance["excluded_test_accessed_sources"].append(rel)
        return None
    if ta is False:
        if provenance is not None and rel not in provenance["attested_test_free_sources"]:
            provenance["attested_test_free_sources"].append(rel)
        return env
    if provenance is not None and rel not in provenance["unknown_provenance_sources"]:
        provenance["unknown_provenance_sources"].append(rel)
    return env


def _summarize_provenance(provenance: dict[str, list[str]]) -> dict[str, Any]:
    excl = sorted(set(provenance["excluded_test_accessed_sources"]))
    unk = sorted(set(provenance["unknown_provenance_sources"]))
    att = sorted(set(provenance["attested_test_free_sources"]))
    if excl and unk:
        status = "excluded_flagged_and_unknown_legacy"
    elif excl:
        status = "excluded_flagged_inputs"
    elif unk:
        status = "contains_unknown_legacy"
    else:
        status = "all_false"
    admitted_test_accessed: bool | str = False if not unk else "unknown"
    return {
        "generator_test_accessed": False,
        "test_accessed": admitted_test_accessed,
        "inputs_test_accessed_status": status,
        "attested_test_free_count": len(att),
        "unknown_provenance_sources": unk,
        "excluded_test_accessed_sources": excl,
    }


def collect_disjoint_rows(
    exp_root: Path,
    *,
    provenance: dict[str, list[str]] | None = None,
) -> list[DisjointRow]:
    """Collect all strictly 0%-overlap evaluated checkpoints across v16/v17/v19/v20+."""
    rows: list[DisjointRow] = []

    # 1. Hitlist v16 historical references (G1@1000, G1@2972, L0@1000)
    v16_dir = exp_root / "2026-12-29_1745_antigravity_pos-enc-core-rel-250step"
    v16_path = v16_dir / "results" / "v16_disjoint_11ckpt_eval.json"
    m1_dir = exp_root / "2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp"
    c676_m1_path = m1_dir / "results" / "codex_676_eval_7arms.json"
    c676_m1 = _load_json(c676_m1_path) if c676_m1_path.exists() else {}
    l0_sum = (
        exp_root
        / "2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp"
        / "results"
        / "L0"
        / "result"
        / "summary.json"
    )
    if v16_path.exists():
        v16_env = _load_disjoint_envelope(v16_path, exp_root=exp_root, provenance=provenance)
        v16 = (v16_env.get("checkpoints") or {}) if v16_env is not None else {}
        for ck_key, wave, label, step, note, sum_p in (
            ("G1_1ep_step2972", "1ep-ref", "G1@2972 (1ep)", 2972, "post-decay", None),
            ("G1_1ep_step1000", "1ep-ref", "G1@1000", 1000, "peak-LR", None),
            ("L0_step1000", "Wave L", "L0 (50:1)", 1000, "post-decay", l0_sum),
        ):
            if ck_key in v16:
                m = extract_disjoint_metrics(v16[ck_key])
                if ck_key == "G1_1ep_step2972" and "G1_2972" in c676_m1:
                    m["ii_wa"] = _pct(
                        c676_m1["G1_2972"].get("within_al_rho"), DISJOINT_SOTA["ii_wa"]
                    )
                if sum_p is not None:
                    m["ii_chk"] = _extract_chicken_from_summary(sum_p)
                rel_src = str(v16_path.relative_to(exp_root))
                rows.append(DisjointRow("v16", wave, label, step, note, m, rel_src))

    # 2. Wave M1 (Hitlist v17, 7 arms @ 1000)
    m1_path = m1_dir / "results" / "disjoint_v16_eval_7arms.json"
    if m1_path.exists():
        m1_env = _load_disjoint_envelope(m1_path, exp_root=exp_root, provenance=provenance)
        m1_disj = (m1_env.get("checkpoints") or {}) if m1_env is not None else {}
        m1_labels = {
            "M0": "M0 (sin)",
            "M0a": "M0a (mix disp)",
            "M0b": "M0b (+band)",
            "M1a": "M1a (+RoPE)",
            "M1b": "M1b (RoPE SA)",
            "M2a": "M2a (naive LSE)",
            "M2b": "M2b (naive loc)",
        }
        for arm, lbl in m1_labels.items():
            ck = m1_disj.get(f"{arm}_1000")
            if isinstance(ck, dict):
                m = extract_disjoint_metrics(ck)
                if arm in c676_m1:
                    m["ii_wa"] = _pct(c676_m1[arm].get("within_al_rho"), DISJOINT_SOTA["ii_wa"])
                m["ii_chk"] = _extract_chicken_from_summary(
                    m1_dir / "results" / "arms" / arm / "summary.json"
                )
                rel_src = str(m1_path.relative_to(exp_root))
                rows.append(DisjointRow("v17", "M1", lbl, 1000, "post-decay", m, rel_src))

    # 3. Wave M2 (Hitlist v17, 7 arms @ 1000)
    m2_dir = exp_root / "2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp"
    m2_labels = {
        "M_star": "M_star",
        "M2a_bag": "M2a_bag",
        "M2b_bag": "M2b_bag",
        "M3a": "M3a (disc PFR)",
        "M3b": "M3b (exp H-b)",
        "M4a": "M4a (eq 0.0)",
        "M4b": "M4b (eq ±.5)",
    }
    for arm, lbl in m2_labels.items():
        df = m2_dir / "results" / "arms" / arm / "result" / "disjoint_14panel_eval.json"
        if df.exists():
            env = _load_disjoint_envelope(df, exp_root=exp_root, provenance=provenance)
            ck = ((env.get("checkpoints") or {}) if env is not None else {}).get(arm)
            if isinstance(ck, dict):
                m = extract_disjoint_metrics(ck)
                m["ii_chk"] = _extract_chicken_from_summary(df.parent / "summary.json")
                rel_src = str(df.relative_to(exp_root))
                rows.append(DisjointRow("v17", "M2", lbl, 1000, "post-decay", m, rel_src))

    # 4. Wave D (Hitlist v17, 12 arms @ 1000)
    d_dir = exp_root / "2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp"
    d_labels = {
        "D0": "D0 (M1a anc)",
        "D_A1": "D_A1 (dTermI)",
        "D_A2": "D_A2 (dTermIM)",
        "D_B1": "D_B1 (L dedMS)",
        "D_B2": "D_B2 (L shAll)",
        "D_B3": "D_B3 (L shDfl)",
        "D_C1a": "D_C1a (3DCb1)",
        "D_C1b": "D_C1b (3DCb2)",
        "D_C2a": "D_C2a (QK+RMS)",
        "D_C2b": "D_C2b (+Conv3)",
        "D_D1": "D_D1 (coreSf)",
        "D_D2": "D_D2 (+physSf)",
    }
    for arm, lbl in d_labels.items():
        df = d_dir / "results" / arm / "disjoint_14panel_eval.json"
        if df.exists():
            env = _load_disjoint_envelope(df, exp_root=exp_root, provenance=provenance)
            ck = ((env.get("checkpoints") or {}) if env is not None else {}).get(arm)
            if isinstance(ck, dict):
                m = extract_disjoint_metrics(ck)
                m["ii_chk"] = _extract_chicken_from_summary(df.parent / "summary.json")
                rel_src = str(df.relative_to(exp_root))
                rows.append(DisjointRow("v17", "D", lbl, 1000, "post-decay", m, rel_src))

    # 5. Wave F (Hitlist v19, 8 arms @ 1000)
    f_dir = exp_root / "2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp"
    f_labels = {
        "F0": "F0 (M1a)",
        "F1": "F1 (+M3b)",
        "F2": "F2 (+M2b_bag)",
        "F3": "F3 (M+3b+2b)",
        "F4": "F4 (F3+Therm)",
        "F5": "F5 (F3+C2b)",
        "F6": "F6 (L+F3+B3)",
        "F7": "F7 (F6+all+T)",
    }
    for arm, lbl in f_labels.items():
        df = f_dir / "results" / "arms" / arm / "result" / "disjoint_14panel_eval.json"
        if df.exists():
            env = _load_disjoint_envelope(df, exp_root=exp_root, provenance=provenance)
            ck = ((env.get("checkpoints") or {}) if env is not None else {}).get(arm)
            if isinstance(ck, dict):
                m = extract_disjoint_metrics(ck)
                m["ii_chk"] = _extract_chicken_from_summary(df.parent / "summary.json")
                rel_src = str(df.relative_to(exp_root))
                rows.append(DisjointRow("v19", "F", lbl, 1000, "post-decay", m, rel_src))

    # 6. Wave G2 (Hitlist v20: mid_eval @1000/@1200/@1500 + auto-discovered final @2400)
    g2_root = exp_root / "2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp" / "results"
    g2_labels = {
        "G0": "G0 (M F3)",
        "G1": "G1 (M+B3+C2b)",
        "G2": "G2 (L F6)",
        "G3": "G3 (L synth)",
    }
    seen_g2: set[tuple[str, int]] = set()
    mid_dir = g2_root / "mid_eval"
    mid_files = sorted(mid_dir.glob("eval_step*.json")) if mid_dir.is_dir() else []
    for mid_file in mid_files:
        env = _load_disjoint_envelope(mid_file, exp_root=exp_root, provenance=provenance)
        ckpts = (env.get("checkpoints") or {}) if env is not None else {}
        for ck_name, ck in ckpts.items():
            if not isinstance(ck, dict) or "_s" not in ck_name:
                continue
            arm, step_s = ck_name.rsplit("_s", 1)
            if arm not in g2_labels or not step_s.isdigit():
                continue
            st = int(step_s)
            if (arm, st) in seen_g2:
                continue
            seen_g2.add((arm, st))
            note = "peak-LR" if st < 1680 else "decay"
            rel_src = str(mid_file.relative_to(exp_root))
            rows.append(
                DisjointRow(
                    "v20",
                    "G2",
                    f"{g2_labels[arm]}@{st}*",
                    st,
                    note,
                    extract_disjoint_metrics(ck),
                    rel_src,
                )
            )
    for arm, lbl in g2_labels.items():
        fin_df = g2_root / "final" / arm / "disjoint_14panel_eval.json"
        if fin_df.exists():
            env = _load_disjoint_envelope(fin_df, exp_root=exp_root, provenance=provenance)
            ck = ((env.get("checkpoints") or {}) if env is not None else {}).get(arm)
            if isinstance(ck, dict):
                m = extract_disjoint_metrics(ck)
                m["ii_chk"] = _extract_chicken_from_summary(fin_df.parent / "summary.json")
                st = int((ck.get("meta") or {}).get("step") or 2400)
                rel_src = str(fin_df.relative_to(exp_root))
                rows.append(DisjointRow("v20", "G2", f"{lbl}@{st}", st, "post-decay", m, rel_src))

    rows.sort(
        key=lambda r: (r.metrics.get("mean12") is not None, r.metrics.get("mean12") or -1.0),
        reverse=True,
    )
    return rows


def _infer_v9_experiment_meta(rel_path: str) -> tuple[str, str, str]:
    """Map an experiment directory + run folder to (Hitlist Data, Wave, short Model label)."""
    parts = Path(rel_path).parts
    exp = parts[0]
    run_part = parts[2] if len(parts) > 2 else parts[-1]
    if run_part in ("arms", "runs", "mid_eval", "final") and len(parts) > 3:
        run_part = parts[3]

    v13_prefixes = ("2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24")
    v16_prefixes = ("2026-12-28", "2026-12-29_0", "2026-12-29_17")
    if "v13" in exp or exp.startswith(v13_prefixes):
        data_v = "v13"
    elif "wave-h" in exp or exp.startswith("2026-12-26"):
        data_v = "v14b"
    elif "v14" in exp or exp.startswith("2026-12-25"):
        data_v = "v14"
    elif "v15" in exp:
        data_v = "v15"
    elif "v16" in exp or exp.startswith(v16_prefixes):
        data_v = "v16"
    elif "v17" in exp or "wave-d-m1a" in exp:
        data_v = "v17"
    elif "v19" in exp:
        data_v = "v19"
    elif "v20" in exp:
        data_v = "v20"
    elif "v21" in exp:
        data_v = "v21"
    else:
        data_v = "?"

    wave_map = [
        ("2026-12-20_0900", "W1"),
        ("2026-12-20_1905", "W2"),
        ("2026-12-21_1110", "W3"),
        ("2026-12-21_1815", "W4"),
        ("2026-12-22_1115", "W5a"),
        ("2026-12-22_1315", "W5b"),
        ("2026-12-22_2040", "W6a"),
        ("2026-12-22_2325", "W6b"),
        ("2026-12-23_1305", "RegR"),
        ("2026-12-23_2000", "PureP"),
        ("2026-12-24_0105", "Tier2T"),
        ("2026-12-24_0815", "Wave C"),
        ("2026-12-24_1510", "Wave D4k"),
        ("2026-12-25_0115", "Wave E"),
        ("2026-12-25_0820", "Wave F14"),
        ("2026-12-25_1415", "Wave G14"),
        ("2026-12-26_1744", "Wave H"),
        ("2026-12-28_0520", "Wave J"),
        ("2026-12-28_0907", "Codex3k"),
        ("2026-12-28_2035", "1ep-ref"),
        ("2026-12-30_1800", "Wave F"),
        ("2026-12-31_1015", "G2"),
    ]
    wave = next((w for prefix, w in wave_map if exp.startswith(prefix)), exp[:10])
    model = run_part.replace("_val_trajectory.jsonl", "")
    short_overrides = {
        "B1_a1plus_trackreg_cls2_khard": "B1 (V4 warm-start)",
        "B2_a1plus_trackreg_cls2_khard_alleleswap": "B2 (V4 +swap/diff)",
        "B4_a1plus_groove91_alleleswap": "B4 (V4 groove91)",
        "A1_v4_adapted_v13": "A1 (V4 adapted)",
        "G0_anchor_sliding_softpocket_1500_bs1024_s42": "G0 (sliding anchor)",
        "G1_fixed_sliding_rep_pfr_1500_bs1024_s42": "G1 (sliding fixed)",
        "G2_designB_sliding_bidirectional_1500_bs1024_s42": "G2 (bidir induced-fit)",
        "G3_designA_pairformer_monotone_dp_1500_bs1024_s42": "G3 (Pairformer+DP)",
        "G4_designC_pairformer_sinkhorn_1500_bs1024_s42": "G4 (Pairformer+Sinkhorn)",
        "J0_ctrl_10x_G1_v16_2k_bs2048_s42": "J0 (10x G1 2k)",
    }
    if model in short_overrides:
        return data_v, wave, short_overrides[model]
    for suffix in (
        "_s42",
        "_3k",
        "_4k",
        "_1500_bs1024",
        "_2k_bs2048",
        "_6k_bs1024",
    ):
        model = model.replace(suffix, "")
    if len(model) > 30:
        model = model[:30]
    return data_v, wave, model


def _extract_inloop_record(rec: dict[str, Any]) -> dict[str, float | None]:
    """Extract 0%-overlap Step-1500 metrics (Td50, Chicken-zf) + legacy in-loop bridge metrics."""
    inner = _as_dict(rec.get("metrics")) or rec
    sb = _as_dict(inner.get("sota_scoreboard"))
    ext = _as_dict(sb.get("extended_pct_sota"))
    sb_mets = _as_dict(sb.get("metrics"))

    out: dict[str, float | None] = {}
    exp_stab = _as_dict(rec.get("expanded_stability_val"))
    td_entry = _as_dict(exp_stab.get("I__td50"))
    if td_entry.get("spearman") is not None:
        out["i_td50"] = _pct(td_entry["spearman"], DISJOINT_SOTA["i_td50"])
    chk_ext = _as_dict(ext.get("chicken_clsII_zero_flank"))
    if chk_ext.get("pct_of_sota") is not None:
        out["ii_chk"] = float(chk_ext["pct_of_sota"])

    w11 = _as_dict(rec.get("wave11_probes"))
    for k, denom in INLOOP_SOTA.items():
        val_pct: float | None = None
        ext_item = _as_dict(ext.get(k))
        sb_item = _as_dict(sb_mets.get(k))
        if ext_item.get("pct_of_sota") is not None:
            val_pct = float(ext_item["pct_of_sota"])
        elif sb_item.get("pct_of_sota") is not None:
            val_pct = float(sb_item["pct_of_sota"])
        elif rec.get(k) is not None:
            val_pct = _pct(rec.get(k), denom)
        elif k == "rt_unseen_study":
            raw_rt = w11.get("rt_val_within_run_spearman") or rec.get("rt")
            val_pct = _pct(raw_rt, denom)
        elif k == "im_within_run":
            raw_im = w11.get("im_val_within_run_spearman") or rec.get("mobility")
            val_pct = _pct(raw_im, denom)
        out[k] = val_pct

    m6_raw = sb.get("matched_6metric_avg_pct")
    if m6_raw is not None:
        out["m6"] = float(m6_raw)
    else:
        m6_vals: list[float] = [v for k in M6_KEYS if (v := out.get(k)) is not None]
        out["m6"] = sum(m6_vals) / len(m6_vals) if len(m6_vals) == len(M6_KEYS) else None
    return out


def collect_step1500_rows(exp_root: Path) -> list[Step1500Row]:
    """Collect every V9 run (2026-12-20+) reaching Step >= 1,500 once per run identity (#337)."""
    by_run_key: dict[tuple[str, str, int], tuple[tuple[int, int], Step1500Row]] = {}

    for vt in sorted(exp_root.rglob("*val_trajectory.jsonl")):
        rel = str(vt.relative_to(exp_root))
        if "reproduce" in vt.parts or rel < "2026-12-20":
            continue
        recs: list[dict[str, Any]] = []
        for ln in vt.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get("step") is not None:
                recs.append(obj)
        if not recs:
            continue
        steps = [int(r["step"]) for r in recs]
        max_st = max(steps)
        if max_st < 1500:
            continue
        r_pick = next((r for r in recs if int(r["step"]) == 1500), None)
        if r_pick is None:
            r_pick = min((r for r in recs if int(r["step"]) >= 1500), key=lambda r: int(r["step"]))
        eval_st = int(r_pick["step"])
        data_v, wave, model = _infer_v9_experiment_meta(rel)
        if wave == "G2":
            g2_map = {
                "G0": "G0 (M F3)",
                "G1": "G1 (M+B3+C2b)",
                "G2": "G2 (L F6)",
                "G3": "G3 (L synth)",
            }
            model = g2_map.get(model, model)
        phase = "post-decay" if eval_st == max_st else "peak-LR"
        mets = _extract_inloop_record(r_pick)
        if mets.get("m6") is None and mets.get("i_td50") is None:
            continue
        row = Step1500Row(data_v, wave, model, eval_st, max_st, phase, mets, rel)
        exp_dir = Path(rel).parts[0]
        rec_run_id = next(
            (
                str(r["run_id"]).strip()
                for r in (r_pick, *recs)
                if str(r.get("run_id") or "").strip()
            ),
            "",
        )
        run_ident = rec_run_id or model
        dedup_key = (exp_dir, run_ident, eval_st)
        # Prefer the most complete trajectory (higher observed max_step, then final/ over mid_eval/)
        rank_pri = (max_st, 1 if "final" in vt.parts else 0)
        prev = by_run_key.get(dedup_key)
        if prev is None or rank_pri > prev[0]:
            by_run_key[dedup_key] = (rank_pri, row)

    rows: list[Step1500Row] = [item[1] for item in by_run_key.values()]

    g1_curves = exp_root / "2026-12-28_2035_codex_gcp-g1-ligand-epoch" / "results" / "curves.json"
    if g1_curves.exists():
        vals = _load_json(g1_curves).get("validation") or []
        r15 = next((v for v in vals if isinstance(v, dict) and int(v.get("step", 0)) == 1500), None)
        if r15 is not None:
            rows.append(
                Step1500Row(
                    "v16",
                    "1ep-ref",
                    "G1 (1ep-ref)",
                    1500,
                    2972,
                    "peak-LR",
                    _extract_inloop_record(r15),
                    str(g1_curves.relative_to(exp_root)),
                )
            )

    rows.sort(
        key=lambda r: (r.metrics.get("m6") is not None, r.metrics.get("m6") or -1.0),
        reverse=True,
    )
    return rows


def render_markdown(
    disjoint_rows: list[DisjointRow],
    step1500_rows: list[Step1500Row],
    *,
    provenance_summary: dict[str, Any] | None = None,
) -> str:
    """Render the living markdown report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    prov = provenance_summary or _summarize_provenance(_new_provenance_tracker())
    prov_status = str(prov["inputs_test_accessed_status"])
    ta_val = prov["test_accessed"]
    excl_list: list[str] = list(prov.get("excluded_test_accessed_sources") or [])
    unk_list: list[str] = list(prov.get("unknown_provenance_sources") or [])
    prov_bullets: list[str] = []
    if excl_list:
        prov_bullets.append(
            f"- **Excluded `test_accessed=True` inputs ({len(excl_list)}):** "
            + ", ".join(f"`{p}`" for p in excl_list)
        )
    if unk_list:
        prov_bullets.append(
            f"- **Legacy inputs missing `test_accessed` metadata (`unknown`, {len(unk_list)}):** "
            + ", ".join(f"`{p}`" for p in unk_list)
        )
    hygiene_bullets = [
        (
            "- **Canonical leaderboard (`Section 1`) uses ONLY strictly 0%-overlap panels** — "
            "zero peptide overlap with Presto training/embargo **and** zero overlap with the "
            "compared external predictors' training sets (NetMHCpan 4.2, MHCflurry 1/2.0/2.3, "
            "HLApollo, NetMHCIIpan 4.3, NetMHCstabpan 1.0, TLImm)."
        ),
        (
            "- **Retired from headline ranking:** legacy Dec-2 Part B (`1:99`/`1:999`), legacy "
            "Dec-10 `IC50-I` & `IC50-II` (~70% NetMHCIIpan 4.3 training overlap), tiny `clean74 "
            "HL-I` (`n=74`) & `HL-II` (`n=28`), legacy `CD8`/`CD4`, `Cattle`/`Pig`, and "
            "`RT`/`IM` (AlphaPeptDeep overlap unverified)."
        ),
        (
            "- **Training corpus (`Data`) is tracked independently of `Wave` and `Model`** "
            "(`v13`, `v14`, `v14b`, `v16`, `v17`, `v19`, `v20`, `v21`)."
        ),
        (
            "- **Known suite gap:** We do not yet have a 0%-overlap Class I IC50 panel in this "
            "disjoint suite."
        ),
    ]

    disjoint_hdr = (
        "| Rk | Data | Wave | Model | Step | Mean | Med | I-SA | I-MA | II-SA | II-MA | "
        "II-Rad | II-Flu | I-Td50 | CD8Cy | CD8Hu | CD4Cy | CD4Ac | CD4Mu | "
        "II-Fam | II-WA | II-Chk |"
    )
    disjoint_sep = (
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    lines: list[str] = [
        "# Presto Strictly 0%-Overlap `% SoTA` Summary & Step-1,500 Comparison",
        "",
        f"*Auto-generated `{now_utc}` by `scripts/build_disjoint_sota_summary.py` "
        f"(`generator_test_accessed = False`, `inputs_test_accessed = {ta_val!r}`, "
        f"`provenance_status = {prov_status}`).*",
        "",
        "## Benchmark Hygiene Policy",
        "",
        *hygiene_bullets,
        *prov_bullets,
        "",
        "---",
        "",
        "## Section 1: Strictly 0%-Overlap 12-Panel Disjoint Leaderboard (Sorted by `Mean % SoTA`)",
        "",
        "### Column Definitions",
        "",
        "| Column | Biological Task & Sample Size (0% Overlap) | Metric | "
        "`100%` External SoTA Reference |",
        "|---|---|---|---|",
        *[f"| {c} | {desc} | {met} | {ref} |" for c, desc, met, ref in GLOSSARY_ROWS],
        "",
        "### Full Leaderboard (`*` = mid-epoch peak-LR snapshot before WSD cosine decay)",
        "",
        disjoint_hdr,
        disjoint_sep,
    ]

    for i, r in enumerate(disjoint_rows, 1):
        m = r.metrics
        row_s = (
            f"| {i} | `{r.data}` | {r.wave} | {r.model} | {r.step} | "
            f"{_fmt(m.get('mean12'), bold=i <= 3)} | {_fmt(m.get('med12'))} | "
            f"{_fmt(m.get('i_sa'))} | {_fmt(m.get('i_ma'))} | "
            f"{_fmt(m.get('ii_sa'))} | {_fmt(m.get('ii_ma'))} | "
            f"{_fmt(m.get('ii_rad'))} | {_fmt(m.get('ii_flu'))} | {_fmt(m.get('i_td50'))} | "
            f"{_fmt(m.get('cd8_cyt'))} | {_fmt(m.get('cd8_hum'))} | {_fmt(m.get('cd4_cyt'))} | "
            f"{_fmt(m.get('cd4_act'))} | {_fmt(m.get('cd4_mul'))} | "
            f"{_fmt(m.get('ii_fam'))} | {_fmt(m.get('ii_wa'))} | {_fmt(m.get('ii_chk'))} |"
        )
        lines.append(row_s)

    bridge_note = (
        "> **Why legacy columns appear ONLY in this historical bridge table:** The 12-panel "
        "0%-overlap disjoint suite was introduced on Dec 29, so pre-Dec-29 Step-`1,500` runs "
        "(`v13`/`v14`/`v16`) only recorded in-loop validation at Step `1,500` (plus 0%-overlap "
        "**`I-Td50`** and **`II-Chk`** on `v14`+ runs). Wave G2 (`G0`–`G3`, `v20`) evaluates "
        "in-loop every `800` steps (`@1600` shown below for completed arms; all four arms also "
        "saved `step-01500.tar` on GCS for full 12-panel disjoint scoring)."
    )
    s1500_hdr = (
        "| Rk | Data | Wave | Model | Step | Max | Phase | 0%-Ovl `I-Td50` | 0%-Ovl `II-Chk` | "
        "Leg `M6` | Leg `E1:99` | Leg `E2:99` | Leg `IC50-I` | Leg `IC50-II` | "
        "Leg `HL-I` | Leg `CD8-M` | Leg `CD4-M` | `RT` | `IM` |"
    )
    s1500_sep = (
        "|---:|---|---|---|---:|---:|---|---:|---:|"
        "---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Section 2: Every V9 Model That Reached Step `1,500+` — Performance at Step `1,500`",
            "",
            bridge_note,
            "",
            s1500_hdr,
            s1500_sep,
        ]
    )

    for i, r in enumerate(step1500_rows, 1):
        m = r.metrics
        row_s = (
            f"| {i} | `{r.data}` | {r.wave} | {r.model} | {r.eval_step} | {r.max_step} | "
            f"{r.phase} | {_fmt(m.get('i_td50'))} | {_fmt(m.get('ii_chk'))} | "
            f"{_fmt(m.get('m6'), bold=r.wave == 'G2')} | "
            f"{_fmt(m.get('ppv_1to99_I_pres'))} | {_fmt(m.get('ppv_1to99_II_pres'))} | "
            f"{_fmt(m.get('ic50_i'))} | {_fmt(m.get('ic50_ii'))} | "
            f"{_fmt(m.get('hl_clean74_rho'))} | {_fmt(m.get('cd8_macro_auc'))} | "
            f"{_fmt(m.get('cd4_macro_auc'))} | "
            f"{_fmt(m.get('rt_unseen_study'))} | {_fmt(m.get('im_within_run'))} |"
        )
        lines.append(row_s)

    lines.append("")
    return "\n".join(lines)


def build_summary(
    *,
    exp_root: Path = EXPERIMENTS_DIR,
    md_out: Path = DEFAULT_MD_OUT,
    json_out: Path = DEFAULT_JSON_OUT,
) -> tuple[list[DisjointRow], list[Step1500Row]]:
    """Build and write both markdown and JSON summaries."""
    provenance = _new_provenance_tracker()
    disjoint_rows = collect_disjoint_rows(exp_root, provenance=provenance)
    step1500_rows = collect_step1500_rows(exp_root)
    prov_summary = _summarize_provenance(provenance)
    md = render_markdown(disjoint_rows, step1500_rows, provenance_summary=prov_summary)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md, encoding="utf-8")
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator_test_accessed": False,
        "test_accessed": prov_summary["test_accessed"],
        "inputs_test_accessed_status": prov_summary["inputs_test_accessed_status"],
        "excluded_test_accessed_sources": prov_summary["excluded_test_accessed_sources"],
        "unknown_provenance_sources": prov_summary["unknown_provenance_sources"],
        "disjoint_sota_denominators": DISJOINT_SOTA,
        "core12_keys": list(CORE12_KEYS),
        "disjoint_leaderboard": [
            {
                "rank": i,
                "data": r.data,
                "wave": r.wave,
                "model": r.model,
                "step": r.step,
                "schedule_note": r.schedule_note,
                "metrics_pct_sota": r.metrics,
                "source": r.source,
            }
            for i, r in enumerate(disjoint_rows, 1)
        ],
        "step1500_comparison": [
            {
                "rank": i,
                "data": r.data,
                "wave": r.wave,
                "model": r.model,
                "eval_step": r.eval_step,
                "max_step": r.max_step,
                "phase": r.phase,
                "metrics_pct_sota": r.metrics,
                "source": r.source,
            }
            for i, r in enumerate(step1500_rows, 1)
        ],
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return disjoint_rows, step1500_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS_DIR)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    args = parser.parse_args(argv)
    d_rows, s_rows = build_summary(
        exp_root=args.experiments_dir,
        md_out=args.md_out,
        json_out=args.json_out,
    )
    print(
        f"Wrote {args.md_out} and {args.json_out} "
        f"({len(d_rows)} disjoint rows, {len(s_rows)} step-1500+ rows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
