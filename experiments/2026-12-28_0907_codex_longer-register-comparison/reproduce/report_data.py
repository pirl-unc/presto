"""Gather verified, displayable training and validation records without cloud access."""

import csv
import hashlib
import json
import math
from statistics import median

from prepare import HERE, J, PIN, PREVIOUS, ROOT, VARIANTS, git, save

RESULTS = HERE.parent / "results"
SNAPSHOT = RESULTS / "report-data.json"
ARCHIVE = "792b1611"
WAVE_I = "experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results"
EARLY = "experiments/2026-12-28_0818_codex_register-decoding-and-precision/results"
LOSS = ("loss_total", "loss_affinity", "loss_elution", "loss_core_align")
SCORE = (
    "ppv_1to99_I_pres",
    "ppv_1to99_II_pres",
    "ic50_i",
    "ic50_ii",
    "hl_clean74_rho",
    "cd8_macro_auc",
    "cd4_macro_auc",
    "half_life_class_ii_clean17",
    "ppv_1to999_I_pres",
    "ppv_1to999_II_pres",
    "ppv_1to99_I_ms",
    "ppv_1to99_II_ms",
    "hl_rho",
    "cross_species_zero_flank_mean_auroc",
)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def capture():
    sources = {}

    def read(path, historical=False):
        raw = git("show", f"{ARCHIVE}:{path}") if historical else (ROOT / path).read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        if str(path).endswith(".csv"):
            return list(csv.DictReader(raw.decode().splitlines()))
        if str(path).endswith(".jsonl"):
            return [json.loads(r) for r in raw.splitlines()]
        return json.loads(raw)

    def old(path):
        return read(path, True)

    status = read(RESULTS.relative_to(ROOT) / "progress.json")
    timings = read(RESULTS.relative_to(ROOT) / "timing.json")
    runs: dict[str, dict] = {}
    panels = set()
    for arm, variant in VARIANTS.items():
        p = RESULTS.relative_to(ROOT) / "runs" / arm
        a = status["arms"][arm]
        if not a.get("validated"):
            continue
        t = read(p / "telemetry.jsonl")
        v = read(p / "val_trajectory.jsonl")
        assert not a["test_accessed"] and a["revision"] == PIN
        assert all(r["run_id"] == a["run_id"] for r in t + v)
        assert all(r["arch_variant"] == variant and r["seed"] == 42 and r["eval_ema"] for r in v)
        assert all(math.isfinite(r["loss_total"]) for r in t)
        assert [r["step"] for r in v] == list(range(500, a["step"] + 1, 500))
        panels.update(r["ppv_mhc_sha256"] for r in v)
        assert len(panels) == 1
        metrics = []
        for r in v:
            reg = r["v16_structural_registers_val"]
            assert (reg["class1_n"], reg["class2_n"]) == (70, 32)
            cys = r["cysteine_debiasing_gate"]
            metrics.append(
                dict(
                    step=r["step"],
                    **{k: r.get(k) for k in SCORE},
                    mean6=r["sota_scoreboard"]["mean_6_pct_sota"],
                    reg_i=round(70 * reg["class1_exact_acc"]),
                    reg_ii=round(32 * reg["class2_exact_acc"]),
                    rt=r["wave11_probes"]["rt_unseen_study_val_spearman"],
                    im=r["wave11_probes"]["im_val_within_run_spearman"],
                    im_no_charge=r["wave11_probes"]["im_val_no_charge_spearman"],
                    yeast_ii=r["wave10_probes"]["yeast_II_spearman"],
                    nk_a=r["wave10_probes"]["nk_nkg2a_spearman"],
                    nk_c=r["wave10_probes"]["nk_nkg2c_spearman"],
                    ms_intensity=r["indirect_ms_val"]["within_sample"]["median_spearman"],
                    ms_delta=r["indirect_ms_val"]["perturbation_delta"]["spearman"],
                    cdr3=r["paired_tcr_probe"]["cdr3_mut_delta_bind"],
                    cd8_multi=r["cd8_multimer_auc"],
                    cd8_act=r["cd8_act_auc"],
                    tap=r["q1_direct_cleavage_val"]["deeptap_2023_tap_classification__tap"][
                        "auroc"
                    ],
                    digestion=r["q1_direct_cleavage_val"]["soh2024_digestion__c20s"]["auroc"],
                    ko=r["mechanistic_audit"]["ko_counterfactual_probes"],
                    cys=cys["pres_neutrality"]["cys_top25_enrichment_ratio"],
                    cys_invariance=cys["pres_protocol_invariance_max_abs_diff"],
                    binding=r["isolated_binding"],
                    references=r["sota_scoreboard"]["metrics"],
                    counts=r["ppv_eval_counts"],
                    eval_sec=r["eval_sec"],
                )
            )
        telemetry = [
            {
                k: r.get(k)
                for k in ("step", "s_per_step", "vram_gb", "prefetch_wait_ms", "lr", *LOSS)
            }
            for r in t
        ]
        timer = [r for r in timings if r["arm"] == arm]
        speed = median(r["wall_s_per_update"] for r in timer if r.get("steady"))
        elapsed = None
        if a["state"] == "complete":
            s = read(p / "summary.json")
            assert s["run_id"] == a["run_id"]
            elapsed = s["elapsed_sec"]
        runs[arm] = dict(
            telemetry=telemetry,
            validation=metrics,
            params=v[-1]["params"],
            gpu=a["gpu"],
            memory=a["memory_gib"],
            time=timer,
            speed=speed,
            elapsed=elapsed,
            run_id=a["run_id"],
            peak=max(r["vram_gb"] for r in t),
        )
    paired = {}
    for path in sorted(RESULTS.glob("registers-?????.json")):
        row = read(path.relative_to(ROOT))
        assert not row["test_accessed"] and row["revision"] == PIN
        assert all(row["models"][a]["run_id"] == runs[a]["run_id"] for a in VARIANTS)
        paired[str(row["step"])] = row["sections"]
    history = dict(
        five=old(f"{EARLY}/metrics.json")["II_excluding_legacy"],
        one_draw=old(f"{EARLY}/extension_summary.json"),
        repeated=old(f"{PREVIOUS}/results/extensions.csv"),
        prior_intervals=old(f"{PREVIOUS}/results/paired_intervals.csv"),
        wave_i=old(f"{WAVE_I}/summary_wave_i_sota.csv"),
        partial={
            k: v["status"] for k, v in old(f"{J}/partial_matched_step_summary.json")["arms"].items()
        },
        j0=read(RESULTS.relative_to(ROOT) / "J0_ctrl_10x_G1_v16_2k_bs2048_s42_trajectory.json"),
        diagnostics={
            x['tag']: [x["avg_overlapped_step_ms"] / 1000, x['peak_vram_alloc_gb']]
            for suffix in ("", "_v5", "_v6_fused", "_v7_hopper")
            for x in old(f"{J}/h100_diag_v16{suffix}.json")['results']
        },
    )
    data: dict = dict(
        time=status["checked_at"],
        revision=PIN,
        archive=ARCHIVE,
        panels=sorted(panels),
        runs=runs,
        history=history,
        paired=paired,
        sources=sources,
        test_accessed=False,
    )
    audits = []
    for path in sorted(RESULTS.glob("affinity-?????.json")):
        entry = read(path.relative_to(ROOT))
        assert not entry["test_accessed"] and entry["revision"] == PIN
        assert all(m["run_id"] == runs[a]["run_id"] for a, m in entry["models"].items())
        audits.append(entry)
    data["audit"] = max(audits, key=lambda e: (len(e["models"]), e["step"])) if audits else None
    for key in ("learning-audit", "assay-inputs"):
        item = read(RESULTS.relative_to(ROOT) / (key + ".json"))
        assert item["revision"] == PIN and not item["test_accessed"]
        data[key] = item
    summary = read(RESULTS.relative_to(ROOT) / "runs/G1/summary.json")
    assert (
        summary["run_id"] == runs["G1"]["run_id"] == data["learning-audit"]["runs"]["G1"]["run_id"]
    )
    data["exposure"] = summary["stream_coverage_telemetry"]
    save(SNAPSHOT, clean(data))
    print("Snapshot", {a: r["validation"][-1]["step"] for a, r in runs.items()})
