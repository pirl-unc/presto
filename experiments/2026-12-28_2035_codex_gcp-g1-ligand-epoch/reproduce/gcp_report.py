"""Build a validation-only supplement from the private journal and verified replays."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
import tarfile

import numpy as np
from reportlab.pdfgen.canvas import Canvas

from compare_attention import ARGS, RESULTS, check

PRIOR = RESULTS.parents[1] / "2026-12-28_0907_codex_longer-register-comparison"
sys.path.insert(0, str(PRIOR / "reproduce"))

import report as layout  # noqa: E402
from report import B, BLUE, CLAY, GREY, H, INK, R, SEA, T, W, X  # noqa: E402

DEST = RESULTS.parents[2] / "output/pdf/presto-gcp-g1.pdf"
METRICS = RESULTS / "curves.json"


def extract(archive):
    with tarfile.open(archive) as tf:

        def read(name):
            (f,) = [m for m in tf if m.name.endswith("/" + name + ".jsonl")]
            stream = tf.extractfile(f)
            if not stream:
                raise ValueError(name)
            return [json.loads(s) for s in stream]

        val, train, journal = map(read, ["val_trajectory", "telemetry", "ligand_epoch"])
    counts = check(journal)
    n = len(journal)
    if not (n == train[-1]["step"] == val[-1]["step"] and all(v["eval_ema"] for v in val)):
        raise ValueError("Expected an aligned post-eval snapshot")
    out = []
    fields = [
        "step",
        "ic50_i",
        "ic50_ii",
        "cd4_macro_auc",
        "cd8_macro_auc",
        "hl_clean74_rho",
        "ppv_1to99_I_pres",
        "ppv_1to99_II_pres",
        "ppv_1to99_I_ms",
        "ppv_1to99_II_ms",
        "ppv_1to999_I_pres",
        "ppv_1to999_II_pres",
    ]
    for v in val:
        if v["run_name"] != ARGS["run_name"] or v["seed"] != ARGS["seed"]:
            raise ValueError("Unexpected run")
        struct = v["v16_structural_registers_val"]
        ms = v["indirect_ms_val"]
        indirect = v["indirect_assay_val"]
        wave = v["wave11_probes"]
        out.append(
            dict(
                {k: v.get(k) for k in fields},
                class_i=struct["class1_exact_acc"],
                class_ii=struct["class2_exact_acc"],
                apc=v["apc_contrast_val"]["spearman"],
                apc_sign=v["apc_contrast_val"]["sign_accuracy_ge_0_5"],
                rt=wave["rt_val_within_run_spearman"],
                mobility=wave["im_val_within_run_spearman"],
                no_charge=wave["im_val_no_charge_spearman"],
                intensity=ms["within_sample"]["median_spearman"],
                ms_delta=ms["perturbation_delta"]["spearman"],
                nk=indirect["nk_receptor"]["within_sample"]["median_spearman"],
                processing=indirect["processing"]["same_substrate"]["spearman"],
                yeast=indirect["yeast_display"]["within_sample"]["median_spearman"],
                cys=v["cysteine_debiasing_gate"]["pres_neutrality"]["cys_top25_enrichment_ratio"],
            )
        )
    fields = [
        "step",
        "lr",
        "loss_total",
        "loss_affinity",
        "loss_elution",
        "loss_stability",
        "prefetch_wait_ms",
        "vram_gb",
        "micro_batches",
        *(k for k in train[0] if k.startswith("grad_")),
    ]
    chunks = []
    for start in range(25, n, 50):
        batch = journal[start : start + 50]
        chunks.append([batch[-1]["step"], mean(e["seconds"] for e in batch)])
    metrics = dict(
        test_accessed=False,
        run_id=val[-1]["run_id"],
        validation=out,
        training=[{k: r.get(k) for k in fields} for r in train],
        seconds=chunks,
        mean_seconds=mean(r["seconds"] for r in journal[25:]),
        unique=journal[-1]["unique"],
        counts=counts,
        total_step_hours=sum(r["seconds"] for r in journal) / 3600,
    )
    METRICS.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


class GCP(layout.Report):
    def __init__(self):
        layout.fonts()
        self.d = json.loads(METRICS.read_text())
        self.tr = self.d["training"]
        self.rows = self.d["validation"]
        self.x = []
        for r in self.rows:
            doc = json.loads((RESULTS / f"external-{r['step']:05d}.json").read_text())
            if doc["run_id"] != self.d["run_id"] or doc["step"] != r["step"]:
                raise ValueError("External predictions differ from the training run")
            self.x.append(doc)
        self.step = self.rows[-1]["step"]
        self.ticks = (0, 1000, 2000, 2972) if self.step == 2972 else (0, self.step // 2, self.step)
        self.n = 0
        DEST.parent.mkdir(exist_ok=True, parents=True)
        self.c = Canvas(str(DEST), pagesize=(W, H), pageCompression=1)
        self.c.setTitle("Presto G1 | One H100, full-width training")
        self.c.setAuthor("Codex | Presto")

    def page(self, section, title, desc):
        if self.n:
            self.c.showPage()
        self.n += 1
        self.c.bookmarkPage(section)
        self.c.addOutlineEntry(title, section)
        self.rect(X, 31, 7, 12, SEA)
        self.text(X + 14, 41, "PRESTO    /    GCP    /    " + section.upper(), 9.3, B, SEA)
        self.text(R, 41, f"G1    /    STEP {self.step:,} OF 2,972", 8.6, B, GREY, "right")
        self.line(X, 55, R, 55)
        self.text(X, 92, title, 25, T, INK, limit=548)
        self.para(X, 117, desc, stop=151)
        self.line(X, 803, R, 803)
        self.text(
            X,
            822,
            "HITLIST V16     /     SEED 42                       VALIDATION ONLY",
            8,
            B,
            GREY,
        )
        self.text(R, 822, f"{self.n:02d}", 10, B, SEA, "right")

    def curve(self, rows, key):
        return [(r["step"], r[key]) for r in rows]

    def speed(self):
        timing = json.loads((RESULTS / "attention.json").read_text())
        with (RESULTS / "attention.csv").open() as f:
            series = list(csv.DictReader(f))[1:]
        first = self.d["unique"]
        self.page(
            "Runtime",
            "One H100 and the full G1 network",
            f"Checkpoint coverage reached {first[0]:,} Class I and {first[1]:,} Class II "
            "primary observations. "
            "The model uses four layers of width 256 and 13.89 million parameters.",
        )
        self.legend(174, [("Original cuDNN dispatch", CLAY), ("Revised dispatch", SEA)])
        self.chart(
            X,
            192,
            548,
            178,
            "Matched training steps after initial compilation, seconds",
            [
                (c, [(int(r["step"]), float(r[k])) for r in series])
                for c, k in [(CLAY, "r4_s"), (SEA, "r5_s")]
            ],
            (0, 100),
            ".0f",
            xticks=(2, 6, 12, 18, 24),
        )
        self.note(
            388,
            f"{timing['matched_speedup']:.2f}× faster in the matched window",
            "Updates 2–24 fell from 54.24 to 8.65 seconds on average. The previous worker "
            "spent 192 of 220 native samples compiling cuDNN attention. The retry disabled "
            "that backend and set writable cache paths.",
        )
        self.chart(
            X,
            490,
            261,
            152,
            "Mean seconds per step",
            [(SEA, self.d["seconds"])],
            (0, 10),
            ".1f",
            xticks=self.ticks,
            xname="end of window",
        )
        self.chart(
            332,
            490,
            262,
            152,
            "Training loss",
            [
                (
                    color,
                    self.curve(
                        [
                            r
                            for r in self.tr
                            if ((r["step"] - 1) % ARGS["aux_every_k_steps"] == 0) == aux
                        ],
                        "loss_total",
                    ),
                )
                for color, aux in [(CLAY, True), (SEA, False)]
            ],
            (0, 12),
            ".1f",
            xticks=self.ticks,
        )
        self.text(438, 498, "With contrasts", 8.6, B, CLAY)
        self.text(522, 498, "Other steps", 8.6, B, SEA)
        c = self.d["counts"]
        self.section(675, "Coverage and timing checks")
        self.para(
            X,
            699,
            f"Recorded training steps took {self.d['total_step_hours']:.2f} hours in total. "
            f"After step 25 they averaged {self.d['mean_seconds']:.2f} seconds. Timing "
            "includes mining and excludes setup, validation and uploads. "
            "The left plot averages successive groups of up to 50 steps. One hour requires at "
            "most 1.21 seconds per step.",
            size=10.4,
            lead=14,
            stop=744,
        )
        self.para(
            X,
            759,
            f"Each typed positive has six background draws, two same-protein requests and two "
            "mined negatives. "
            f"{c['same_protein_fallback']:,} same-protein requests used a wider background. "
            "The count tracks comparisons. Different requests can yield the same peptide.",
            size=10.4,
            lead=14,
            stop=799,
        )

    def binding(self):
        self.page(
            "Binding",
            "Assay readout and underlying affinity",
            "Spearman correlation on exact IC50 measurements. All predictors use the same "
            "validation rows. The underlying affinity score is compared with IC50 to isolate "
            "the contribution of the assay readout.",
        )
        self.legend(
            173, [("Assay score", SEA), ("Canonical affinity", CLAY), ("External reference", BLUE)]
        )
        top = {"I": "MHCflurry25_BA_neglog10", "II": "NetMHCIIpan43_BA"}
        lines = []
        for i, cls in enumerate(top):
            a = self.x[-1][cls]
            data = [
                (c, [(d["step"], d[cls]["rank"][k]) for d in self.x])
                for c, k in [(SEA, "assay"), (CLAY, "canonical")]
            ]
            self.chart(
                (X, 332)[i],
                190,
                262,
                187,
                f"Class {cls}    /    n = {a['assay']['n']:,}",
                data,
                (0.2, 0.8),
                xticks=self.ticks,
                reference=a["rank"][top[cls]],
            )
            for key, name in [
                (top[cls], ("MHCflurry 2.5", "NetMHCIIpan 4.3")[i]),
                ("previous_g1_final", "Earlier G1 at step 3,000"),
            ]:
                pair = a["paired"]["comparisons"][key]
                low, high = pair["ci95"]
                lines.append(
                    [
                        f"{cls}   /   {name}",
                        fmt(a['rank']['assay']),
                        fmt(a['rank'][key]),
                        f"{pair['delta']:+.3f}",
                        f"[{low:+.3f}, {high:+.3f}]",
                    ]
                )
        self.section(412, "Latest paired differences")
        self.table(
            429,
            ["Class and comparator", "GCP", "Reference", "Gap", "95% interval"],
            [187, 57, 80, 72, 152],
            lines,
            marks=(0, 2),
        )
        self.para(
            X,
            571,
            "Intervals use 4,000 paired resamples of peptide clusters that merge I/L equivalents. "
            "The public Class II archive includes most pairs. Sampling changed from "
            "the earlier G1 run.",
            size=10.3,
            lead=14,
            stop=607,
        )
        self.section(626, "Within each detector group")
        lines = []
        for cls in top:
            for name, group in self.x[-1][cls]["detector"].items():
                lines.append(
                    [
                        f"{cls}   /   {name.capitalize()}",
                        f"{group['n']:,}",
                        fmt(group['assay']),
                        fmt(group['canonical']),
                        fmt(group['previous_g1_final']),
                    ]
                )
        self.table(
            642,
            ["Class and detector", "Rows", "Assay", "Canonical", "Earlier G1 final"],
            [168, 62, 92, 105, 121],
            lines,
            h=23,
        )
        self.para(
            X,
            777,
            "A pooled gain can come from correcting assay offsets even when ranking within a "
            "detector barely changes.",
            size=10.2,
            lead=13,
            stop=801,
        )

    def audit_table(self):
        records = []
        for row in self.rows:
            step = row["step"]
            doc = json.loads((RESULTS / f'novel-{step:05d}.json').read_text())
            reg = json.loads((RESULTS / f'placement-{step:05d}.json').read_text())
            match = doc['symmetric_ic50']
            gap = match['paired']['comparisons']['reference']
            require_match = (
                step == doc["step"] == reg["step"]
                and match['assay']['n'] == 676
                and match['studies'] == 12
                and match['paired']['n_clusters'] == 120
            )
            if not require_match:
                raise ValueError("Class II audit membership changed")
            records.append(
                dict(
                    step=step,
                    structural_ii_correct=round(32 * row['class_ii']),
                    structural_ii_total=32,
                    presentation_ppv_1to99=row['ppv_1to99_II_pres'],
                    canonical_ic50=row['ic50_ii'],
                    median_start_mass=reg['median_start_mass'],
                    start_agreement_with_500=(
                        1 if step == 500 else reg['vs_previous']['500']['start_agreement']
                    ),
                    exact_n=match['assay']['n'],
                    spearman_g1=match['assay']['spearman'],
                    spearman_dtu=match['reference']['spearman'],
                    gap=gap['delta'],
                    gap_lower=gap['ci95'][0],
                    gap_upper=gap['ci95'][1],
                    within_allele_g1=match['assay']['within_allele'],
                    within_allele_dtu=match['reference']['within_allele'],
                )
            )
        with (RESULTS / 'class2-trajectory.csv').open('w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)

    def exposure(self):
        self.page(
            'Class II',
            'How much does the benchmark matter?',
            'The public NetMHCIIpan 4.3 training archive contains 1,160 of the 1,170 '
            'canonical IC50 measurements by peptide and allele. None of the 159 corresponding '
            'peptides occur in the G1 quantitative Class II training pool.',
        )
        rows = []
        for v in self.rows:
            n = v['step']
            new = json.loads((RESULTS / f'novel-{n:05d}.json').read_text())
            reg = json.loads((RESULTS / f'placement-{n:05d}.json').read_text())
            s = new['symmetric_ic50']
            rows.append(
                dict(
                    step=n,
                    clean=s['assay']['spearman'],
                    ref=s['reference']['spearman'],
                    within=s['assay']['within_allele'],
                    ref_within=s['reference']['within_allele'],
                    start=reg['median_start_mass'],
                    new=new,
                    reg=reg,
                )
            )
        last = rows[-1]
        cur = last['new']
        self.legend(169, [('G1 assay readout', SEA), ('NetMHCIIpan 4.3 BA', CLAY)])
        for x, title, k1, k2 in [
            (X, 'Pooled IC50 rank', 'clean', 'ref'),
            (332, 'Rank within alleles', 'within', 'ref_within'),
        ]:
            self.chart(
                x,
                184,
                262,
                150,
                title,
                [(SEA, self.curve(rows, k1)), (CLAY, self.curve(rows, k2))],
                (0.1, 0.7),
                xticks=self.ticks,
            )
        self.para(
            X,
            345,
            'Both charts use 676 exact IC50 rows from 12 studies. No nine-residue substring occurs '
            'in either quantitative affinity pool. Other assay families can still share peptides. '
            'Within-allele values pool centered fractional ranks for groups of three or more.',
            size=10.1,
            lead=13,
            stop=391,
        )
        self.section(414, 'Latest rank correlations on the same rows')
        lines = []
        for name, tag in [
            ('All supported affinities', 'supported'),
            ('Exclude G1 training peptides', 'novel_peptide'),
            ('Exclude G1 nine-residue matches', 'novel_ninemer'),
            ('Same filter, IC50 only', 'novel_ninemer_ic50'),
            ('Both training sets, IC50 only', 'symmetric_ic50'),
        ]:
            d = cur[tag]
            gap = d['paired']['comparisons']['reference']
            lo, hi = gap['ci95']
            lines.append(
                [
                    name,
                    str(d['assay']['n']),
                    fmt(d['assay']['spearman']),
                    fmt(d['reference']['spearman']),
                    f'{gap["delta"]:+.3f}',
                    f'[{lo:+.3f}, {hi:+.3f}]',
                ]
            )
        self.table(
            430,
            ['Validation filter', 'Rows', 'G1', 'DTU', 'Gap', '95% interval'],
            [190, 50, 57, 56, 63, 132],
            lines,
            h=22,
            marks=(4,),
        )
        self.para(
            X,
            585,
            'Hitlist excluded known external overlap. Of 993 exact measurements, 48 restrictions, '
            'four modified rows and three lengths fell outside the comparison. Intervals use 4,000 '
            'paired peptide-cluster draws. They omit study and training-seed variation.',
            size=10.1,
            lead=13,
            stop=629,
        )
        self.section(654, 'Binding placement on the canonical affinity panel')
        start = last['reg']['vs_previous']['500']['start_agreement']
        self.para(
            X,
            679,
            f'At step {self.step:,}, the top start matched step 500 on {start:.1%} of rows. '
            f'The median probability at that start was {last["start"]:.1%}. '
            'We summed probabilities for spans with the same start. These rows have no measured '
            'register, so agreement measures stability across training.',
            size=10.3,
            lead=14,
            stop=741,
        )
        self.para(
            X,
            755,
            'The archive has 128,333 distinct affinity pairs. Hitlist training contains 126,863. '
            'The protection rules remove 35,728 from that set, leaving 91,135 eligible pairs. '
            'Removing a training pair does not assign it to validation.',
            size=10.1,
            lead=13,
            stop=797,
        )

    def final_checks(self):
        """Keep the first evaluation's confidence groups fixed across all later replays."""
        with np.load(RESULTS / "placement-00500.npz", allow_pickle=False) as first:
            ids, starts = first["row_index"], first["start"]
            groups = np.array_split(np.argsort(first["mass"]), 4)
        low, high = groups[0], groups[-1]
        history = []
        for row in self.rows:
            step = row["step"]
            with (
                np.load(RESULTS / f"external-{step:05d}.npz", allow_pickle=False) as scores,
                np.load(RESULTS / f"placement-{step:05d}.npz", allow_pickle=False) as reg,
            ):
                ii = scores["class_id"] == "II"
                np.testing.assert_array_equal(ids, scores["row_index"][ii])
                np.testing.assert_array_equal(ids, reg["row_index"])
                changed = reg["start"] != starts
                errors = np.abs(scores["assay"][ii] - scores["measured_log10_nm"][ii])
            history.append(
                dict(
                    step=step,
                    changes=int(changed.sum()),
                    low_change=float(changed[low].mean()),
                    high_change=float(changed[high].mean()),
                    low_error=float(errors[low].mean()),
                    high_error=float(errors[high].mean()),
                )
            )
        last = history[-1]
        self.page(
            "Class II follow-up",
            "What changed after step 500?",
            f"Group the {len(ids):,} canonical IC50 rows by how much probability G1 assigned "
            "to its top start at step 500. Keep the same rows in each group through the last "
            "checkpoint. The charts show the two outer quartiles.",
        )
        self.legend(
            170, [(f"Lowest confidence  /  {len(low)}", CLAY), (f"Highest  /  {len(high)}", SEA)]
        )
        for x, title, key, ymax, scale in [
            (X, "Start differs from step 500", "change", 0.8, ".0%"),
            (332, "Mean absolute error, log10 nM", "error", 1.8, ".1f"),
        ]:
            self.chart(
                x,
                187,
                262,
                154,
                title,
                [
                    (CLAY, self.curve(history, "low_" + key)),
                    (SEA, self.curve(history, "high_" + key)),
                ],
                (0, ymax),
                scale,
                xticks=self.ticks,
            )
        self.para(
            X,
            363,
            f"Across all four groups, {last['changes']} starts changed. The fraction was "
            f"{last['low_change']:.1%} in the lowest quartile and {last['high_change']:.1%} "
            "in the highest. Absolute errors converged. These rows lack structural labels, "
            "so the direction of a change tells us nothing about its correctness.",
            size=10.2,
            lead=14,
            stop=422,
        )
        self.section(456, "A separate test of the 500 nM cutoff")
        panel = json.loads((RESULTS / f"novel-{self.step:05d}.json").read_text())["symmetric_ic50"]
        g1, ref = panel["assay"], panel["reference"]
        self.para(
            X,
            481,
            f"Of the {g1['n']} exact IC50 measurements without a shared nine-residue sequence "
            f"in either affinity training set, {g1['positive']} were at or below 500 nM. "
            "Both methods use the same threshold without refitting.",
            size=10.2,
            lead=14,
            stop=527,
        )
        lines = []
        for name, d in [("G1", g1), ("NetMHCIIpan 4.3e", ref)]:
            _, fp, fn, tp = d["confusion_tn_fp_fn_tp"]
            lines.append(
                [name, str(tp), str(fp), str(fn), f"{d['precision']:.1%}", f"{d['recall']:.1%}"]
            )
        self.table(
            543,
            ["Method", "Hits", "False calls", "Misses", "Precision", "Recall"],
            [143, 60, 90, 75, 96, 84],
            lines,
            marks=(0,),
        )
        self.note(
            639,
            "Better ranking can still mean fewer recovered binders",
            f"Across thresholds, G1 reached AUPRC {g1['auprc']:.3f} versus {ref['auprc']:.3f}. "
            "At 500 nM, G1 made fewer false calls and missed more measured binders. "
            f"RMSE was {g1['rmse']:.2f} versus {ref['rmse']:.2f} log10 nM.",
        )
        sensitivity = json.loads((RESULTS / "class2-sensitivity.json").read_text())
        gap = sensitivity["paired"]["comparisons"]["midpoint"]
        lower, upper = gap["ci95"]
        omissions = sensitivity["leave_one_study_out"]
        changes = [row["final_minus_midpoint"] for row in omissions]
        self.para(
            X,
            753,
            f"IC50 Spearman improved by {gap['delta']:+.3f} from step 1,500 "
            f"(paired 95% interval [{lower:+.3f}, {upper:+.3f}]). One study supplied "
            f"{max(s['removed'] for s in omissions)} rows. Omitting each study in turn gave "
            f"gains from {min(changes):+.3f} to {max(changes):+.3f}.",
            size=10.2,
            lead=14,
            stop=798,
        )

    def outputs(self):
        self.page(
            "Validation",
            "Which measurements improve with training?",
            "The curves use moving-average weights. Structural accuracy measures core starts "
            "on a small panel. Presentation precision and assay-specific validation measure "
            "different tasks.",
        )
        self.legend(172, [("Class I", SEA), ("Class II", CLAY)])
        for x, title, keys, lo, hi in [
            (X, "Presentation PPV at 1:99", ["ppv_1to99_I_pres", "ppv_1to99_II_pres"], 0, 0.6),
            (332, "Exact starts   /   70 I and 32 II", ["class_i", "class_ii"], 0.8, 1),
        ]:
            self.chart(
                x,
                188,
                262,
                147,
                title,
                [(c, self.curve(self.rows, k)) for c, k in zip([SEA, CLAY], keys)],
                (lo, hi),
                ".0%",
                xticks=self.ticks,
            )
        self.section(370, "Held-out measurements")
        items = [
            ("Class I half-life, 74", "hl_clean74_rho"),
            ("CD8 macro AUROC", "cd8_macro_auc"),
            ("CD4 macro AUROC", "cd4_macro_auc"),
            ("APC contrasts", "apc"),
            ("Processing, same substrate", "processing"),
            ("Yeast display", "yeast"),
            ("NK receptor", "nk"),
            ("MS intensity", "intensity"),
            ("MS perturbations", "ms_delta"),
            ("Retention time", "rt"),
            ("Ion mobility, charge known", "mobility"),
            ("Ion mobility, charge hidden", "no_charge"),
        ]
        rows = []
        for label, k in items:
            values = [r[k] for r in self.rows]
            rows.append(
                [
                    label,
                    fmt(values[0]),
                    fmt(values[-1]),
                    fmt(median(values[-3:])) if len(values) >= 3 else "-",
                ]
            )
        self.table(
            386,
            ["Measurement", "Step 500", "Latest", "Last 3 median"],
            [239, 88, 92, 129],
            rows,
            h=22,
            marks=(3, 7, 10),
        )
        self.para(
            X,
            695,
            "Values are Spearman correlations unless labeled otherwise. MS intensity, NK and "
            "yeast report "
            "medians within samples. The APC panel contains 4,096 pairs. The MS perturbation "
            "panel contains 496 pairs.",
            size=10.3,
            lead=14,
            stop=739,
        )
        self.para(
            X,
            753,
            "The frozen worker had no dedicated DIA-versus-DDA pairs. All evaluations use "
            "validation data. "
            "Neither canonical TEST nor the blind UNC NUT cohort was opened. This single seed "
            "cannot establish a causal effect for each branch fix.",
            size=10.3,
            lead=14,
            stop=797,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", nargs="?", type=Path)
    args = parser.parse_args()
    if args.snapshot:
        extract(args.snapshot)
    report = GCP()
    report.speed()
    report.binding()
    report.audit_table()
    report.exposure()
    report.outputs()
    if report.step == 2972:
        report.final_checks()
    report.c.save()
    print(DEST)
