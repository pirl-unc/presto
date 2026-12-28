"""Rebuild the Presto training report offline, or refresh from collected results."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from prepare import ROOT
from report_data import SNAPSHOT, capture

OUT = ROOT / "output/pdf/presto-register-comparison.pdf"
INK, GREY, GRID = "#142D40", "#466173", "#D2E0E5"
SEA, CLAY, BLUE, LIGHT = "#007364", "#AD481F", "#285A9A", "#ECF5F3"
PALETTE = {"G1": SEA, "G3": CLAY}
W, H, X, R = 640, 850, 46, 594
REG = "Body"
B = "Bold"
T = "Title"


def fonts():
    sys = Path("/System/Library/Fonts/Supplemental")
    base = Path(reportlab.__file__).parent / "fonts"
    for key, name, backup in [
        (REG, "Arial", "Vera"),
        (B, "Arial Bold", "VeraBd"),
        (T, "Georgia", "Vera"),
    ]:
        p = sys / f"{name}.ttf"
        pdfmetrics.registerFont(TTFont(key, str(p if p.is_file() else base / f"{backup}.ttf")))


def num(v, style=".3f"):
    return format(v, style) if v is not None else "-"


def p(v):
    return num(v, ".1%")


def get_median(rows, k):
    vals = [r[k] for r in rows[-3:] if r.get(k) is not None]
    return median(vals) if len(vals) == 3 else None


class Report:
    def __init__(self, data):
        fonts()
        self.data = data
        self.arch = data["history"]
        self.runs = data["runs"]
        self.val = {a: r["validation"] for a, r in self.runs.items()}
        self.steps = {a: v[-1]["step"] for a, v in self.val.items()}
        self.common = min(self.steps.values())
        self.both = len(self.runs) == 2
        self.full = self.both and self.common == 3000 and "3000" in data["paired"]
        self.date = (
            datetime.fromisoformat(data["time"])
            .astimezone(ZoneInfo("America/New_York"))
            .strftime("%d %b %Y  /  %H:%M EST")
        )
        OUT.parent.mkdir(parents=True, exist_ok=True)
        self.c = Canvas(str(OUT), pagesize=(W, H), pageCompression=1)
        self.c.setTitle("Presto | Binding registers, training and validation")
        self.c.setAuthor("Codex | Presto")
        self.n = 0

    def text(self, x, y, s, size=10, f=REG, color=INK, anchor="left", limit=None):
        s = str(s)
        sw = pdfmetrics.stringWidth(s, f, size)
        if limit is not None and sw > limit:
            size *= limit / sw
            if size < 7.3:
                raise ValueError((self.n, s, size))
        c = self.c
        c.setFillColor(HexColor(color))
        c.setFont(f, size)
        fn = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
        fn[anchor](x, H - y, s)

    def para(self, x, y, s, w=548, size=11, color=GREY, lead=15, stop=None):
        lines = simpleSplit(s, REG, size, w)
        end = y + (len(lines) - 1) * lead
        if stop is not None and end > stop:
            raise ValueError((self.n, s, end, stop))
        for i, line in enumerate(lines):
            self.text(x, y + lead * i, line, size, REG, color)
        return end

    def line(self, x, y, z, t, color=GRID, width=0.65):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x, H - y, z, H - t)

    def rect(self, x, y, w, h, color=LIGHT):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def page(self, section, title, desc):
        if self.n:
            self.c.showPage()
        self.n += 1
        self.c.bookmarkPage(section)
        self.c.addOutlineEntry(title, section)
        self.rect(X, 31, 7, 12, SEA)
        self.text(X + 14, 41, "PRESTO    /    " + section.upper(), 9.3, B, SEA)
        state = "MATCHED RUNS" if self.full else "INTERIM"
        self.text(R, 41, state + "   /   " + self.date, 8.6, B, GREY, "right")
        self.line(X, 55, R, 55)
        self.text(X, 92, title, 25, T, INK, limit=548)
        self.para(X, 117, desc, stop=151)
        self.line(X, 803, R, 803)
        self.text(
            X,
            822,
            "PRESTO     /     MODEL RESEARCH                        VALIDATION ONLY",
            8,
            B,
            GREY,
        )
        self.text(R, 822, f"{self.n:02d}", 10, B, SEA, "right")

    def section(self, y, s):
        self.text(X, y, s, 13, B, limit=548)

    def note(self, y, title, body, height=78):
        self.rect(X, y, 548, height)
        self.rect(X, y, 3, height, SEA)
        self.text(X + 14, y + 21, title, 11.7, B, SEA, limit=515)
        self.para(X + 14, y + 40, body, 517, 10.4, INK, 14, y + height - 7)

    def table(self, y, cols, widths, rows, h=24, fs=10, marks=()):
        assert sum(widths) == 548, (cols, sum(widths))
        self.rect(X, y, 548, 23, INK)
        for i, row in enumerate([cols, *rows]):
            x = X
            top = y if not i else y + 23 + (i - 1) * h
            if i:
                if (i - 1) in marks:
                    self.rect(X, top, 548, h, LIGHT)
                self.line(X, top + h, R, top + h)
            for j, (s, w) in enumerate(zip(row, widths, strict=True)):
                color = "#FFFFFF" if not i else INK
                if i and not j and str(s)[:2] in PALETTE:
                    color = PALETTE[str(s)[:2]]
                self.text(
                    x + 7 if not j else x + w - 7,
                    top + ((23 if not i else h) / 2) + 3.2,
                    s,
                    fs if i else 9,
                    B if not i or not j else REG,
                    color,
                    "left" if not j else "right",
                    w - 13,
                )
                x += w
        return y + 23 + len(rows) * h

    def legend(self, y, labels=None):
        x = X
        if labels is None:
            labels = [
                (a + ("   Fixed sliding" if a == "G1" else "   Monotone alignment"), PALETTE[a])
                for a in self.runs
            ]
        for s, color in labels:
            self.line(x, y - 3, x + 17, y - 3, color, 2.6)
            self.text(x + 23, y, s, 9.3, B, color)
            x += pdfmetrics.stringWidth(s, B, 9.3) + 45

    def chart(
        self,
        x,
        y,
        w,
        h,
        title,
        groups,
        bounds,
        style=".2f",
        xticks=(0, 1000, 2000, 3000),
        xname="step",
        dots=True,
        phases=False,
        reference=None,
    ):
        left = x + 38
        right = x + w - 10
        top = y + 26
        bot = y + h - 26
        lo, hi = bounds
        xy = [(a, b) for _, pts in groups for a, b in pts if b is not None]
        lo = min(lo, min(b for a, b in xy))
        hi = max(hi, max(b for a, b in xy))

        def xx(a):
            return left + (a - xticks[0]) * (right - left) / (xticks[-1] - xticks[0])

        def yy(b):
            return bot - (b - lo) * (bot - top) / (hi - lo)

        self.text(x, y + 8, title, 11, B, limit=w - 4)
        if phases:
            self.rect(xx(1200), top, xx(2400) - xx(1200), bot - top, "#F0F5F8")
        for i in range(5):
            v = lo + i * (hi - lo) / 4
            self.line(left, yy(v), right, yy(v))
            self.text(left - 6, yy(v) + 3, num(v, style), 8.2, REG, GREY, "right")
        for v in xticks:
            self.text(xx(v), bot + 13, f"{v:,}", 8.3, REG, GREY, "center")
        if reference is not None:
            assert lo <= reference <= hi
            self.c.saveState()
            self.c.setDash(4, 3)
            self.line(left, yy(reference), right, yy(reference), BLUE, 1.25)
            self.c.restoreState()
        if xname:
            self.text(x + w / 2 + 13, bot + 25, xname, 8, REG, GREY, "center")
        for color, pts in groups:
            prev = None
            for a, b in pts:
                if b is None:
                    prev = None
                    continue
                if prev:
                    self.line(*prev, xx(a), yy(b), color, 1.8)
                if dots:
                    self.c.setFillColor(HexColor(color))
                    self.c.circle(xx(a), H - yy(b), 2.6, fill=1, stroke=0)
                prev = (xx(a), yy(b))

    def curves(self, key):
        return [(PALETTE[a], [(m["step"], m.get(key)) for m in v]) for a, v in self.val.items()]

    def overview(self):
        self.page(
            "01    Decision",
            "Which binding head should Presto use?",
            "The fixed sliding head (G1) and the monotone alignment head (G3) use the same "
            "256-wide encoder design. The experiment varies the binding head at a common seed, "
            "step budget and batch size.",
        )
        v = self.val["G1"]
        last = v[-1]
        self.text(X, 176, "G1   /   STEP " + f"{last['step']:,}", 9, B, SEA)
        items = [
            ("Class II starts", f"{last['reg_ii']} / 32"),
            ("Class I spans", f"{last['reg_i']} / 70"),
            ("Class II PPV, 1:99", p(last['ppv_1to99_II_pres'])),
            ("Class II IC50 rank", num(last['ic50_ii'])),
        ]
        for i, (label, val) in enumerate(items):
            x = X + i * 140
            self.text(x, 210, val, 24, T)
            self.text(x, 228, label, 9.5, B, GREY)
        self.line(X, 245, R, 245)
        self.section(272, "The register task saturates early")
        self.para(
            X,
            294,
            "G1 recovered 31 of 32 Class II starts by step 500 and all 32 at 1,500. From 1,500 "
            "to 3,000, Class II presentation PPV rose from 30.0% to 38.3% and IC50 rank "
            "correlation rose from 0.526 to 0.550. NetMHCIIpan 4.3 scored 0.778 on IC50.",
            stop=327,
        )
        self.legend(352)
        self.chart(
            X, 368, 260, 158, "Class II starts recovered", self.curves("reg_ii"), (20, 32), ".0f"
        )
        self.chart(
            334,
            368,
            260,
            158,
            "Class II presentation PPV, 1:99",
            self.curves("ppv_1to99_II_pres"),
            (0, 0.6),
            ".0%",
        )
        if self.both:
            a, b = [next(x for x in self.val[k] if x["step"] == self.common) for k in ("G1", "G3")]
            detail = (
                f"At step {self.common:,}, G1 and G3 reached {p(a['ppv_1to99_II_pres'])} and "
                f"{p(b['ppv_1to99_II_pres'])} Class II PPV. Their Class I PPVs were "
                f"{p(a['ppv_1to99_I_pres'])} and {p(b['ppv_1to99_I_pres'])}. A single seed "
                "cannot establish a stable advantage."
            )
        else:
            detail = (
                "G3 has no saved validation yet. The two runs use one H100 in sequence. The "
                "earlier checkpoint studies support G1 as the reference while the matched "
                "comparison is pending."
            )
        self.note(553, "Keep G1 as the reference for now", detail, 86)
        self.section(673, "What should change the decision?")
        self.para(
            X,
            696,
            "Audit input coverage before scaling. Both archives omitted the APC protein "
            "catalog. G1 gave identical IC50 and canonical Kd scores at step 3,000. "
            "The paired analysis on page 12 quantifies the affinity gap.",
            stop=731,
        )
        self.para(
            X,
            761,
            "A high structural score alone is weak evidence. Predicting the entire peptide "
            "already recovers 69 of 70 Class I reference spans. TEST and blind cohorts remain "
            "sealed.",
            size=10.3,
            stop=787,
        )

    def losses(self):
        self.page(
            "02    Optimization",
            "How the training losses change",
            "Each line is a trailing median over five logged batches. Logs are 25 updates apart "
            "after step 25. All available points are shown from the first complete window. "
            "Lower values are better within each plot.",
        )
        self.legend(165)
        for i, (key, name, lim) in enumerate(
            [
                ("loss_total", "Total weighted loss", (0, 6)),
                ("loss_core_align", "Core alignment loss", (0, 1.6)),
                ("loss_affinity", "Affinity loss", (0, 2.4)),
                ("loss_elution", "Elution loss", (0, 1.6)),
            ]
        ):
            groups = []
            for a, r in self.runs.items():
                ts = r["telemetry"]
                groups.append(
                    (
                        PALETTE[a],
                        [
                            (t["step"], median(u[key] for u in ts[j - 4 : j + 1]))
                            for j, t in enumerate(ts)
                            if j >= 4 and all(u[key] is not None for u in ts[j - 4 : j + 1])
                        ],
                    )
                )
            self.chart(
                X + (i % 2) * 288,
                187 + (i // 2) * 209,
                260,
                184,
                name,
                groups,
                lim,
                ".1f",
                dots=False,
                phases=True,
            )
        self.section(619, "The training mix shifts during the run")
        self.para(
            X,
            642,
            "Each eligible positive starts with six proteome and two same-protein decoys. One "
            "hard negative is requested in the shaded band, steps 1,201 to 2,399. Two are "
            "requested from 2,400. Actual counts depend on filtering and cache availability.",
            stop=678,
        )
        self.note(
            701,
            "Read the loss alongside validation",
            "Adaptive task weighting, harder decoys and the late learning-rate decay change the "
            "objective. A dip in total loss alone cannot establish better ranking or identify "
            "the effect of any one change.",
            81,
        )

    def outcomes(self):
        self.page(
            "03    Validation",
            "Presentation and binding by class",
            "Dashed lines mark the archived external references named above each plot. "
            "PPV measures recovery in a ranked candidate set. IC50 uses Spearman correlation "
            "on exact measurements. Each dot uses moving-average weights.",
        )
        self.legend(165)
        for i, (key, name, lim, style) in enumerate(
            [
                ("ppv_1to99_I_pres", "I    PPV 1:99   /   BigMHC EL", (0, 0.60), ".0%"),
                ("ppv_1to99_II_pres", "II   PPV 1:99   /   NetMHCIIpan 4.3 EL", (0, 0.60), ".0%"),
                ("ic50_i", "I    IC50   /   NetMHCpan 4.2 BA", (0.2, 0.8), ".2f"),
                ("ic50_ii", "II   IC50   /   NetMHCIIpan 4.3 BA", (0.2, 0.8), ".2f"),
            ]
        ):
            self.chart(
                X + (i % 2) * 288,
                184 + (i // 2) * 194,
                260,
                171,
                name,
                self.curves(key),
                lim,
                style,
                reference=self.val["G1"][-1]["references"][key]["ref_score"],
            )
        self.section(580, "Rare-positive ranking at 1:999")
        rows = []
        for a, v in self.val.items():
            for r in v:
                if r.get("ppv_1to999_I_pres") is not None:
                    rows.append(
                        [
                            f"{a}    /    {r['step']:,}",
                            p(r["ppv_1to999_I_pres"]),
                            p(r["ppv_1to999_II_pres"]),
                            p(r["ppv_1to99_I_pres"]),
                            p(r["ppv_1to99_II_pres"]),
                        ]
                    )
        self.table(
            595,
            ["Head / step", "I    1:999", "II    1:999", "I    1:99", "II    1:99"],
            [128, 105, 105, 105, 105],
            rows,
            h=23,
        )
        self.para(
            X,
            736,
            "At 1:999, MHCflurry presentation reached 23.2% for Class I and NetMHCIIpan "
            "4.3 EL reached 24.2% for Class II. These panels cover 173 Class I positives "
            "across ten alleles and 120 Class II positives across eight alleles.",
            size=10.4,
            stop=781,
        )

    def readouts(self):
        self.page(
            "04    Assays",
            "Which measurements agree?",
            "Metrics below are evaluated at the latest common checkpoint when both arms have "
            "data. IC50 rows are split by detector and use exact observations only. Each table "
            "row is a separate validation stratum.",
        )
        step = self.common
        chosen = {a: next(r for r in v if r["step"] == step) for a, v in self.val.items()}
        self.section(174, f"Competitive IC50 at step {step:,}")
        rows = []
        for a, r in chosen.items():
            for cls in ["I", "II"]:
                for method in ["fluorescence", "radioactivity"]:
                    m = r["binding"][f"{cls}__ic50__competitive__{method}"]
                    rows.append(
                        [f"{a}    {cls}   /   {method}", m["n_exact"], m["n_exact_pos500"]]
                        + [
                            num(m[k])
                            for k in (
                                "spearman",
                                "pearson",
                                "rmse_log10_nm",
                                "auroc_500nm_exact",
                                "auprc_500nm_exact",
                            )
                        ]
                    )
        y = self.table(
            190,
            ["Head, class / readout", "N", "Pos.", "Rank", "Pearson", "RMSE", "AUROC", "AUPRC"],
            [146, 43, 43, 58, 66, 62, 64, 66],
            rows,
            h=21,
            fs=9.6,
        )
        self.para(
            X,
            y + 19,
            "Positives have IC50 at or below 500 nM. RMSE is in log10(nM). A dash indicates an "
            "undefined discrimination metric. In the Class I radioactivity stratum, all 141 "
            "observations meet the cutoff.",
            size=10.2,
            stop=y + 51,
        )
        y = max(397, y + 76)
        self.section(y, "Other held-out readouts")
        rows = []
        for a, r in chosen.items():
            rows.append(
                [a]
                + [
                    num(r[k])
                    for k in (
                        "hl_clean74_rho",
                        "half_life_class_ii_clean17",
                        "cd8_macro_auc",
                        "cd4_macro_auc",
                        "rt",
                        "im",
                        "cys",
                    )
                ]
            )
        self.table(
            y + 15,
            ["Head", "HL I", "HL II", "CD8", "CD4", "RT", "IM", "Cys ratio"],
            [60, 66, 66, 66, 66, 66, 66, 92],
            rows,
        )
        self.para(
            X,
            y + 105,
            "HL is half-life rank correlation on the clean panels (74 Class I, 17 Class II). "
            "CD8 and CD4 use macro AUROC. Retention time (RT) uses unseen-study Spearman and "
            "ion mobility (IM) uses within-run Spearman.",
            size=10.1,
            stop=y + 139,
        )
        self.note(
            644,
            "Audit cysteine before using presentation as protocol-independent evidence",
            "The Cys ratio divides the top-quartile hit rate among 97 cysteine-containing "
            "binders by that among 917 other binders. A value of 1 means equal rates. Stability "
            "across protocol settings can coexist with under-ranking of cysteine-containing "
            "peptides.",
            94,
        )
        self.para(
            X,
            767,
            "The small fluorescence groups and the 17-example half-life panel are especially "
            "sensitive to sampling. Avoid choosing a model from those columns alone.",
            size=10.1,
            stop=790,
        )

    def auxiliary(self):
        self.page(
            "05    Other endpoints",
            "Shared training has uneven returns",
            "These validation tasks use the same checkpoints as the presentation panels. Higher "
            "values indicate better ranking on the first five plots. A cysteine ratio of one "
            "indicates equal top-quartile selection rates.",
        )
        self.legend(164)
        for i, (key, name, lim) in enumerate(
            [
                ("hl_clean74_rho", "Half-life I   /   Spearman, n = 74", (0, 0.60)),
                ("cd8_macro_auc", "CD8   /   macro AUROC", (0.40, 0.80)),
                ("cd4_macro_auc", "CD4   /   macro AUROC", (0.40, 0.80)),
                ("rt", "RT   /   unseen-study Spearman", (0.60, 1.0)),
                ("im", "Ion mobility   /   within-run Spearman", (0.60, 1.0)),
                ("cys", "Cysteine   /   top-quartile rate ratio", (0, 1.0)),
            ]
        ):
            self.chart(
                X + (i % 2) * 288,
                186 + (i // 2) * 171,
                260,
                154,
                name,
                self.curves(key),
                lim,
                ".2f",
            )
        self.note(
            711,
            "Keep presentation and MS observation separate",
            "G1 reached strong analytical correlations while the cysteine ratio stayed below "
            "one through step 3,000. Check matched peptides and independent non-MS binders "
            "before attributing the gap to chemistry.",
            78,
        )

    def structures(self):
        self.page(
            "06    Structural validation",
            "A correct start can hide a wrong span",
            "The training monitor checks both ends for Class I but only the start for Class II. "
            "Offline analysis checks the full interval for both. Each extra flank is a stress "
            "test of the original span, with no new experimental label.",
        )
        self.section(173, "Native structures at each saved checkpoint")
        rows = []
        for a, v in self.val.items():
            for field, desc, total in [("reg_i", "I span", 70), ("reg_ii", "II start", 32)]:
                vals = {r["step"]: r[field] for r in v}
                rows.append(
                    [f"{a}    {desc}  / {total}"]
                    + [vals.get(s, "-") for s in range(500, 3001, 500)]
                )
        self.table(
            189,
            ["Correct calls", "500", "1,000", "1,500", "2,000", "2,500", "3,000"],
            [146] + [67] * 6,
            rows,
            h=22,
        )
        self.section(335, "Matched full-span calls and five-residue extensions")
        if self.data["paired"]:
            lines = []
            for step, groups in self.data["paired"].items():
                for name, label in [
                    ("I", "I native"),
                    ("II", "II native"),
                    ("II N+5", "II N+5"),
                    ("II C+5", "II C+5"),
                    ("II either+5", "II pooled"),
                ]:
                    s = groups[name]
                    ci = s["G1_minus_joint"]
                    counts = [s[k]["counts"]["span"] for k in ("G1", "G3", "joint")]
                    lines.append(
                        [
                            f"{step}   {label}",
                            s["n"],
                            s["cores"],
                            *counts,
                            f"{100 * ci['gap']:+.1f}  [{100 * ci['lo']:.1f}, {100 * ci['hi']:.1f}]",
                        ]
                    )
            self.table(
                351,
                ["Step / panel", "Rows", "Cores", "G1", "G3", "Joint", "Gap in pp  [95% CI]"],
                [120, 51, 53, 54, 54, 55, 161],
                lines,
                h=21,
                marks=(4, 9),
            )
            self.para(
                X,
                609,
                "G3 combines endpoint marginals. Joint sums alignment paths on the same G3 "
                "weights. The gap is G1 minus joint in percentage points, with equal core "
                "weights and 4,000 paired core bootstrap samples.",
                size=10.3,
                stop=650,
            )
            s = list(self.data["paired"].values())[-1]["II either+5"]
            ci = s["G1_minus_joint"]
            self.note(
                681,
                "Count independent cores",
                f"The latest {s['n']:,} extensions cover {s['cores']} distinct reference cores. "
                f"G1 had higher retention on {ci['g1_wins']} cores, joint G3 on {ci['g3_wins']}, "
                f"with {ci['ties']} ties. Repeated draws measure sensitivity within a core. They "
                "cannot substitute for more held-out complexes.",
                96,
            )
        else:
            self.para(
                X,
                362,
                "Paired results will use matching steps at 1,500 and 3,000. G3 has two "
                "readouts. Its public decoder combines endpoint marginals. A second calculation "
                "sums the probability of alignment paths with each endpoint pair.",
                stop=415,
            )
            self.table(
                436,
                ["Panel", "Structures", "Draws per side", "Comparison unit"],
                [187, 109, 122, 130],
                [
                    ["Class I native", 70, "-", "complete span"],
                    ["Class II native", 32, "-", "start and span"],
                    ["Class II N+5", 32, 32, "retained span"],
                    ["Class II C+5", 32, 32, "retained span"],
                ],
                h=26,
            )
            self.note(
                607,
                "Do not count generated sequences as independent evidence",
                "The 2,048 extensions are repeated measurements on just 32 Class II structures. "
                "Group by reference core and use 4,000 paired bootstrap samples. Show the "
                "special case 4GBX separately as a sensitivity check.",
                97,
            )
            self.para(
                X,
                746,
                "The previous overlap between training and validation affected older "
                "supervision. The fresh pair uses the v16 split and starts from scratch. See "
                "the historical comparison on page 8.",
                size=10.4,
                stop=784,
            )

    def runtime(self):
        self.page(
            "07    Runtime",
            "The one-hour target is still out of reach",
            "At batch 1,024 the sampler allocates 287 Class I and 215 Class II draws per "
            "update. Even with no repetition, 2,157,332 Class I and 885,043 Class II rows "
            "require at least 7,517 updates. One hour allows 0.479 seconds each.",
        )
        self.legend(163)
        speed = []
        peak = []
        for a, r in self.runs.items():
            speed.append(
                (
                    PALETTE[a],
                    [
                        (t["step"], t["wall_s_per_update"] if t.get("steady") else None)
                        for t in r["time"]
                    ],
                )
            )
            peak.append((PALETTE[a], [(t["step"], t["vram_gb"]) for t in r["telemetry"]]))
        self.chart(
            X, 187, 260, 167, "Elapsed seconds per update", speed, (0, 8), ".1f", phases=True
        )
        self.chart(
            334,
            187,
            260,
            167,
            "Sampled peak allocation, GiB",
            peak,
            (0, 80),
            ".0f",
            dots=False,
            phases=True,
        )
        self.section(398, "Throughput on one H100 per run")
        rows = []
        for a, r in self.runs.items():
            step = self.steps[a]
            times = [t["prefetch_wait_ms"] for t in r["telemetry"] if t["step"] > 25]
            rows.append(
                [
                    a,
                    f"{r['params'] / 1e6:.2f}",
                    f"{step:,}",
                    num(r["speed"], ".2f"),
                    num(median(times), ".1f"),
                    num(r["peak"], ".1f"),
                    num(r["elapsed"] / 3600, ".2f") if r["elapsed"] else "-",
                ]
            )
        self.table(
            414,
            ["Head", "Params M", "Validated", "s / step", "Wait ms", "Peak GiB", "Elapsed h"],
            [62, 88, 85, 77, 75, 78, 83],
            rows,
        )
        self.para(
            X,
            509,
            "Time is the median of intervals between printed updates after step 25. Gaps "
            "crossing validation are excluded. Wait and peak come from 25-step telemetry. "
            "Shading marks the one-hard-negative phase. Elapsed time uses the completed trainer "
            "summary.",
            size=10.1,
            stop=551,
        )
        t = self.runs["G1"]["speed"]
        self.note(
            573,
            "Coverage must be measured with distinct rows",
            f"At {t:.2f} seconds per update, 7,517 updates would take {t * 7517 / 3600:.1f} "
            "hours before extra setup and evaluation. This is a projection. The 3,000-step "
            "schedule draws 39.9% of the Class I pool and 72.9% of Class II by count. Repeated "
            "rows reduce distinct coverage.",
            98,
        )
        self.section(709, "What to profile next")
        self.para(
            X,
            732,
            "Time binding, backward, hard selection and auxiliary scoring on the same full-run "
            "batches. Auxiliary work recurs every fourth update. Timing a single multiple of "
            "100 systematically misses those batches. Require matching outputs, gradients and "
            "decoy counts for a speed claim.",
            stop=786,
        )

    def history(self):
        self.page(
            "08    Earlier structural evidence",
            "Why G3 earned a longer comparison",
            "Frozen Wave G checkpoints used older supervision. Twenty of the 32 Class II "
            "validation structures overlapped it. The remaining 12 represent only seven "
            "reference cores. These scores have a different denominator from the fresh v16 "
            "runs.",
        )
        labels = [
            "Sliding",
            "Fixed sliding with flanks",
            "Induced fit",
            "Monotone alignment",
            "Sinkhorn",
        ]
        rows = []
        for i, name in enumerate(labels):
            a = f"G{i}"
            h = self.arch["five"]["heads"][a]
            ext = self.arch["one_draw"][a]
            rows.append(
                [
                    f"{a}    {name}",
                    h["readouts"]["native"]["exact"],
                    h["top3"],
                    ext["N"]["native"],
                    ext["C"]["native"],
                ]
            )
        self.table(
            165,
            ["Historical model", "Start /12", "Top 3 /12", "N+5 /12", "C+5 /12"],
            [228, 80, 80, 80, 80],
            rows,
            h=24,
            marks=(1, 3),
        )
        self.para(
            X,
            330,
            "N+5 and C+5 above use one synthetic extension per structure. The curves below use "
            "32 draws per side, pooled over the same 12 structures. They require both endpoints "
            "to agree.",
            size=10.2,
            stop=361,
        )
        self.legend(393, [("G1   Fixed sliding", SEA), ("G3   Joint endpoints", CLAY)])
        lines = []
        for key, color in [("G1", SEA), ("joint", CLAY)]:
            pts = [
                (int(r["added"]), float(r["span"]))
                for r in self.arch["repeated"]
                if r["side"] == "both" and r["method"] == key
            ]
            lines.append((color, sorted(pts)))
        self.chart(
            X,
            420,
            260,
            177,
            "Retained span on synthetic flanks",
            lines,
            (0, 1),
            ".0%",
            (1, 3, 5, 10),
            "residues added per draw",
        )
        self.text(335, 429, "The decoder changed the conclusion", 11, B, limit=256)
        self.para(
            335,
            454,
            "The old G3 output capped reported spans at nine residues. On 70 Class I "
            "structures, scoring both ends raised exact spans from 50 to 69 using the same "
            "weights.",
            252,
            size=10.5,
            stop=521,
        )
        self.para(
            335,
            545,
            "On Class II, the exact joint readout missed the partial span at 4GBX. Both methods "
            "recovered the other 11 filtered spans.",
            252,
            size=10.5,
            stop=601,
        )
        self.note(
            636,
            "A useful stress test with seven independent cores",
            "At five added residues, G1 retained 632 of 768 spans and joint G3 retained 561. "
            "The equal-core gap was +10.2 percentage points (95% bootstrap interval +2.2 to "
            "+19.3). Four cores favored G1, three tied and the two-sided sign test gave p = "
            "0.125.",
            103,
        )
        self.para(
            X,
            769,
            "Use the full posterior for downstream decisions and report both start and full "
            "interval. A centered core cannot represent asymmetric flanks.",
            size=10.2,
            stop=792,
        )

    def wave_i(self):
        self.page(
            "09    Historical screen",
            "Wave I favors a conservative baseline",
            "All 13 arms below used the older Hitlist v15 and ran for 1,000 steps. Columns show "
            "percentage of the pinned reference for each endpoint. A score of 100 matches that "
            "reference. These numbers are not raw probabilities.",
        )
        labels = [
            "G1 baseline",
            "G3 Pairformer",
            "G0 sliding",
            "Larger model",
            "Shared MS encoder",
            "ERAP kinetics",
            "Source expression",
            "Indirect MS losses",
            "Indirect processing",
            "Indirect yeast",
            "Indirect NK",
            "Double TCR weight",
            "Wider flanks",
        ]
        rows = []
        for m, label in zip(self.arch["wave_i"], labels, strict=True):
            rows.append(
                [m["arm"] + "   " + label]
                + [
                    num(float(m[k]), ".1f")
                    for k in [
                        "ppv_1to99_I",
                        "ppv_1to99_II",
                        "ppv_1to999_II",
                        "ic50_I",
                        "ic50_II",
                        "cd8",
                    ]
                ]
            )
        self.table(
            164,
            ["Wave I factor", "I  1:99", "II  1:99", "II  1:999", "IC50 I", "IC50 II", "CD8"],
            [182, 61, 61, 66, 57, 61, 60],
            rows,
            h=22,
            fs=9.7,
            marks=(0, 1, 5),
        )
        self.para(
            X,
            495,
            "Wave I per-endpoint summary, 27 Dec 2026. Ratios may exceed 100. Protocol, corpus "
            "and evaluation differences preclude a pooled ranking with the new runs.",
            size=10.1,
            stop=532,
        )
        self.section(556, "What carries forward")
        self.para(
            X,
            579,
            "G3 lagged on Class II presentation at both prevalences in this short screen. A "
            "corrected span decoder addresses a measurement problem. The biology and "
            "presentation tasks still need their own evidence.",
            stop=627,
        )
        self.para(
            X,
            646,
            "The larger model led on Class II 1:99 yet was weak at 1:999. Keep ERAP kinetics "
            "and source expression as separate follow-ups. Test each against a frozen anchor "
            "and check expression coverage on positives and decoys.",
            stop=694,
        )
        self.note(
            706,
            "Keep separate peptide encoders in the comparison",
            "The shared encoder helped some ranking metrics. Those gains alone do not establish "
            "that representation sharing benefits ion mobility, perturbation sensitivity or "
            "receptor specificity.",
            78,
        )

    def wave_j(self):
        self.page(
            "10    Historical performance",
            "Wave J speedups depend on the workload",
            "The archived J0 control used batch 2,048. Later J1 diagnostics used a 50:1 shared "
            "bank, a different workload from the current pair. Each block below is an "
            "independent measurement on an H100 80 GB.",
        )
        diags = self.arch["diagnostics"]
        rows = []
        for label, key in [
            ("J0   Earlier 10:1 diagnostic", "J0_fast_10x_bs2048"),
            ("J1   Earlier 50:1 diagnostic", "J1_v5_sb50x_bs2048"),
            ("J1   Before fusion, matched harness", "J1_v5_unfused_before"),
            ("J1   After fusion, matched harness", "J1_v6_fused_after"),
            ("J1   Hopper diagnostic, 50:1", "J1_v7_hopper_fused"),
            ("J2   Hopper diagnostic, 64:1", "J2_v7_64x_hopper_fused"),
            ("J5   Hopper diagnostic, 33.5M", "J5_v7_L15M_hopper_fused"),
        ]:
            t, mem = diags[key]
            rows.append([label, num(t, ".2f"), num(mem, ".1f")])
        self.table(
            164,
            ["Controlled diagnostic", "Mean s / update", "Peak GiB"],
            [305, 130, 113],
            rows,
            h=25,
            marks=(2, 3),
        )
        self.para(
            X,
            387,
            "The matched fusion check reduced mean step time by about 2% while peak allocation "
            "rose by 15.5 GiB. The Hopper measurements also changed kernel and compilation "
            "choices. Time the production runner before attributing any improvement to a single "
            "optimization.",
            size=10.5,
            stop=435,
        )
        self.section(464, "Training evidence from the earlier shared-bank screen")
        j0 = self.arch["j0"]["history"]
        self.legend(493, [("J0    Class I PPV", SEA), ("J0    Class II PPV", BLUE)])
        lines = [
            (color, [(int(s), r[f"ppv_1to99_{k}_pres"]) for s, r in j0.items()])
            for k, color in [("I", SEA), ("II", BLUE)]
        ]
        self.chart(
            X, 513, 260, 166, "J0 control at 1:99", lines, (0, 0.6), ".0%", (500, 1000, 1500, 2000)
        )
        self.para(
            335,
            528,
            "J0 completed 2,000 steps. At 1:999, final PPV was 21.83% for Class I and 17.50% "
            "for Class II. The batch and schedule differ from this study.",
            253,
            10.4,
            stop=594,
        )
        self.para(
            335,
            614,
            "The archived partial J1-J7 series ends at 100 to 300 reported steps. J5 recorded a "
            "nonfinite value. No matched 500-step evaluation exists for this set.",
            253,
            10.4,
            stop=684,
        )
        self.note(
            708,
            "Do not select an accuracy winner from those timing logs",
            "Keep the 50:1 and 64:1 comparisons separate until complete training trajectories, "
            "actual distinct-row coverage and comparable validation are available.",
            77,
        )

    def thresholds(self):
        audit = self.data["audit"]
        step = audit["step"]
        self.page(
            "11    Affinity audit",
            "How reliable is a 500 nM cutoff?",
            f"CPU replay at step {step:,} uses 1,339 validation measurements with exact IC50. "
            "A positive means measured IC50 at or below 500 nM. Predicted calls use the "
            "same cutoff without tuning. The model is evaluated with moving-average weights.",
        )
        labels = []
        regression = []
        for a, values in audit["models"].items():
            for cls in ["I", "II"]:
                r = values[cls]
                key = f"{a}    {cls}"
                labels.append(
                    [key, p(r["positive"] / r["n"])]
                    + [
                        num(r[k])
                        for k in (
                            "accuracy",
                            "balanced_accuracy",
                            "precision",
                            "recall",
                            "f1",
                            "auroc",
                            "auprc",
                        )
                    ]
                )
                regression.append(
                    [key, f"{r['n']:,}"]
                    + [num(r[k]) for k in ("spearman", "pearson", "rmse", "bias")]
                    + [" / ".join(map(str, r["confusion_tn_fp_fn_tp"]))]
                )
        self.section(176, "Classification and discrimination")
        self.table(
            192,
            ["Class", "Pos. %", "Acc.", "Bal. acc.", "Precision", "Recall", "F1", "AUROC", "AUPRC"],
            [54, 61, 53, 64, 71, 58, 53, 66, 68],
            labels,
            h=22,
            fs=9.5,
        )
        self.section(336, "Continuous predictions and confusion counts")
        self.table(
            352,
            ["Class", "N", "Spearman", "Pearson", "RMSE", "Bias", "TN / FP / FN / TP"],
            [55, 47, 79, 73, 65, 61, 168],
            regression,
            h=22,
            fs=9.5,
        )
        self.para(
            X,
            488,
            "Errors are in log10(nM). Positive bias means higher predicted IC50. "
            "Class I has 143 positives and 26 negatives. For Class II the counts are 457 and 713. "
            "Read precision and AUPRC in light of those different base rates.",
            size=10.3,
            stop=532,
        )
        if audit["g1_minus_g3"]:
            self.section(562, "Paired uncertainty for G1 minus G3")
            gap_rows = []
            for cls, r in audit["g1_minus_g3"].items():

                def ci(key, record=r):
                    lo, hi = record[key + "_ci"]
                    return f"{record[key + '_gap']:+.3f}  [{lo:+.3f}, {hi:+.3f}]"

                gap_rows.append(
                    [cls, r["peptide_clusters"], ci("rank"), r["allele_count"], ci("ppv")]
                )
            self.table(
                578,
                ["Class", "Clusters", "IC50 rank   [95% CI]", "Alleles", "1:99 PPV   [95% CI]"],
                [53, 72, 175, 68, 180],
                gap_rows,
                h=24,
            )
            self.para(
                X,
                680,
                "We resampled peptides grouped after treating I and L as equivalent for IC50, "
                "and resampled alleles for 1:99 presentation PPV. Each interval uses 4,000 paired "
                "draws. Gaps use the original metric scale. The seed and panels are fixed.",
                stop=726,
            )
        else:
            self.note(
                571,
                "Uncertainty needs matched predictions",
                "The second arm has no matching CPU replay yet. Once both are available, "
                "the audit compares the same peptides for affinity and the same alleles for "
                "presentation. Different panels can otherwise hide large errors.",
                94,
            )
        self.para(
            X,
            760,
            "The file hash matches the training runner's canonical validation input. "
            "Each CPU rank correlation must agree with the saved GPU value within 0.002.",
            size=10.2,
            stop=791,
        )

    def external(self):
        self.page(
            "12    External comparisons",
            "How large is the affinity gap?",
            "Each comparison uses exactly the same validation rows. G1 scores come from local "
            "replay of saved weights. The external predictions are from the 14 December "
            "archive. Higher Spearman correlation is better.",
        )
        checks = self.data["learning-audit"]["runs"]["G1"]["checkpoints"]
        latest = checks["3000"]
        rows = []
        for cls, key, label in [
            ("I", "MHCflurry25_BA_neglog10", "MHCflurry 2.5 BA"),
            ("I", "NetMHCpan42_BA", "NetMHCpan 4.2 BA"),
            ("II", "NetMHCIIpan43_BA", "NetMHCIIpan 4.3 BA"),
            ("I", "assay_2000", "G1 at 2,000"),
            ("II", "assay_2000", "G1 at 2,000"),
        ]:
            score = latest[cls]
            ref = score["rank"].get(key, checks["2000"][cls]["rank"]["assay"])
            delta = score["paired"]["comparisons"][key]
            lo, hi = delta["ci95"]
            rows.append(
                [
                    cls,
                    label,
                    num(score["rank"]["assay"]),
                    num(ref),
                    num(delta["delta"], "+.3f"),
                    f"[{lo:+.3f}, {hi:+.3f}]",
                ]
            )
        self.table(
            165,
            ["Class", "Comparator", "G1 at 3k", "Reference", "Gap", "Paired 95% CI"],
            [51, 146, 79, 78, 61, 133],
            rows,
            h=24,
            marks=(0, 2),
        )
        self.para(
            X,
            331,
            "The gap is G1 at 3,000 minus the comparator. We resampled 75 Class I and 159 "
            "Class II peptide clusters 4,000 times, grouping I/L variants together. The "
            "intervals describe panel uncertainty for this seed. Class I's late drop is "
            "inconclusive. Class II improved over the last 1,000 steps.",
            stop=385,
        )
        self.section(417, "The gap persists within a single assay method")
        rows = []
        for cls, key in [("I", "NetMHCpan42_BA"), ("II", "NetMHCIIpan43_BA")]:
            for det, row in latest[cls]["detector"].items():
                rows.append(
                    [
                        cls,
                        det.title(),
                        f"{row['n']:,}",
                        num(row["canonical"]),
                        num(row["assay"]),
                        num(row[key]),
                    ]
                )
        self.table(
            432,
            ["Class", "Detector", "Rows", "G1 Kd", "G1 IC50", "NetMHC BA"],
            [55, 132, 70, 90, 92, 109],
            rows,
            h=22,
        )
        self.para(
            X,
            566,
            "NetMHC uses the class-specific versions above. All 14 Class II alleles with at least "
            "ten exact measurements scored higher with NetMHCIIpan. Detector correction alone "
            "cannot explain this pattern. Class I has only 28 fluorescence rows.",
            stop=610,
        )
        self.note(
            634,
            "IC50 and half-life lost detector information",
            "The loader sent all 12,737 purified optical IC50 records to the radio reference "
            "and all 33,196 half-life records to the generic route. The final fluorescence "
            "corrections for IC50 and both half-life detector adjustments stayed at zero.",
            93,
        )
        self.para(
            X,
            757,
            "Optical combines fluorescence and luminescence. Preserve that ambiguity when "
            "normalizing metadata. The paired data identify a ranking deficit, but cannot "
            "isolate which internal representation caused it.",
            size=10.3,
            stop=789,
        )

    def learning(self):
        self.page(
            "13    Training dynamics",
            "Learning differs sharply by task",
            "G1 validation every 500 steps. Values are Spearman correlations unless marked "
            "AUROC. The CDR3 diagnostic measures sensitivity on one example. A larger change "
            "does not necessarily mean more accurate receptor predictions.",
        )
        v = self.val["G1"]
        rows = []
        for label, key in [
            ("Retention time", "rt"),
            ("Ion mobility", "im"),
            ("Ion mobility, no charge", "im_no_charge"),
            ("MS intensity, sample median", "ms_intensity"),
            ("MS perturbation differences", "ms_delta"),
            ("TAP classification AUROC", "tap"),
            ("Digestion AUROC", "digestion"),
            ("Yeast display II", "yeast_ii"),
            ("CD4 macro AUROC", "cd4_macro_auc"),
            ("CD8 macro AUROC", "cd8_macro_auc"),
            ("CD8 multimer AUROC", "cd8_multi"),
            ("CD8 activation AUROC", "cd8_act"),
            ("CDR3 change, absolute", "cdr3"),
            ("NK receptor A", "nk_a"),
            ("NK receptor C", "nk_c"),
        ]:
            rows.append([label, *[num(r[key]) for r in v]])
        self.table(
            165,
            ["Readout", *[f"{r['step']:,}" for r in v]],
            [188] + [60] * 6,
            rows,
            h=19,
            fs=9.5,
            marks=(0, 3, 5, 8, 13),
        )
        self.section(505, "How much training did each task get?")
        self.para(
            X,
            527,
            "Draws divided by pool size reached 1.54 for Class I quantitative affinity, "
            "3.73 for Class II, 3.10 for NK binding, 4.61 for paired receptors and 103.67 for "
            "the 463 structures. Class I elution reached 0.40. Repeated draws do not guarantee "
            "distinct coverage. The paired DIA/DDA pool was empty.",
            stop=583,
        )
        self.note(
            604,
            "Exclude the APC perturbation probes from biological conclusions",
            "The source bundle omitted the protein catalog. Zero of six named controls "
            "resolved offline. All six resolved when the file was restored in a control copy. "
            "G1 perturbation projection and gate weights stayed fixed from 500 to 3,000, "
            "while the cell-type and location embeddings changed.",
            105,
        )
        self.para(
            X,
            741,
            "Verify the archive and assay routing before scaling. Evaluate lab digestion on its "
            "dedicated output. The archived enzyme probe reads generic cleavage. The intensity "
            "panel has 20 samples, 496 contrasts and no absolute calibration rows.",
            size=10.4,
            stop=789,
        )

    def methods(self):
        self.page(
            "14    Decision record",
            "How to compare the checkpoints",
            "Use the median of the last three common evaluations, alongside the final step and "
            "individual trajectories. A dash means unavailable. A single seed cannot measure "
            "training variability.",
        )
        rows = []
        keys = [
            "ppv_1to99_I_pres",
            "ppv_1to99_II_pres",
            "ic50_i",
            "ic50_ii",
            "hl_clean74_rho",
            "cd8_macro_auc",
            "cd4_macro_auc",
            "mean6",
        ]
        names = [
            "Class I PPV 1:99",
            "Class II PPV 1:99",
            "Class I IC50 rank",
            "Class II IC50 rank",
            "Clean half-life I",
            "CD8 macro AUROC",
            "CD4 macro AUROC",
            "Six-metric index",
        ]
        common = {a: [r for r in v if r["step"] <= self.common] for a, v in self.val.items()}
        for name, k in zip(names, keys, strict=True):

            def f(v, k=k):
                return p(v) if k.startswith("ppv") else num(v, ".1f" if k == "mean6" else ".3f")

            vals = []
            for a in ("G1", "G3"):
                v = common.get(a, [])
                vals.extend([f(v[-1][k]), f(get_median(v, k))] if v else ["-", "-"])
            ref = common["G1"][-1]["references"].get(k, {})
            rows.append([name, *vals, f(ref.get("ref_score")) if k != "mean6" else "100.0"])
        self.table(
            165,
            [
                "Through " + f"{self.common:,}",
                "G1 latest",
                "G1 med.",
                "G3 latest",
                "G3 med.",
                "Reference",
            ],
            [164, 77, 76, 77, 76, 78],
            rows,
            h=22,
            fs=9.7,
            marks=(0, 1),
        )
        self.para(
            X,
            389,
            "The six-metric index averages percentages of the first six pinned references. The "
            "presentation comparators are BigMHC EL and NetMHCIIpan 4.3 EL. Binding uses "
            "NetMHCpan 4.2 BA and NetMHCIIpan 4.3 BA. Half-life uses NetMHCstabpan 1.0 and CD8 "
            "uses BigMHC IM.",
            size=10.2,
            stop=448,
        )
        self.section(467, "Reproducibility and limits")
        self.para(
            X,
            492,
            "Both new runs start from scratch with structural priors, seed 42, a 256-wide "
            "four-layer encoder and a separate MS encoder. BF16, Muon/AdamW, peak learning rate "
            "0.0004, warmup of 100, and final decay over 30% of 3,000 steps are held fixed. "
            "Head parameter counts differ.",
            size=10.4,
            stop=544,
        )
        self.para(
            X,
            564,
            "The v16 split supplies 463 training complexes and 102 held-out structures. "
            "Empirical DDA missing values are excluded from binary presence. Reported "
            "quantification limits retain their censoring. No TEST or blind cohort results "
            "enter this report.",
            size=10.4,
            stop=613,
        )
        self.para(
            X,
            633,
            "The runner records separate assay metrics without a global validation loss. "
            "The threshold audit uses separate CPU predictions with exact affinity labels. "
            "The structural analysis also saves paired individual predictions, including "
            "the results with 4GBX excluded.",
            size=10.4,
            stop=680,
        )
        self.note(
            701,
            "Sources and regeneration",
            "Presto 7a470ee6, study 2026-12-28_0907_codex_longer-register-comparison. "
            "Historical evidence comes from the Codex 0818 and 0838 studies and Antigravity "
            "Waves I and J, snapshot 792b1611. The report-data JSON lists paths and SHA-256 "
            "digests.",
            87,
        )

    def render(self):
        for fn in (
            self.overview,
            self.losses,
            self.outcomes,
            self.readouts,
            self.auxiliary,
            self.structures,
            self.runtime,
            self.history,
            self.wave_i,
            self.wave_j,
            self.thresholds,
            self.external,
            self.learning,
            self.methods,
        ):
            fn()
        self.c.save()
        print("Wrote", self.n, "pages to", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    if parser.parse_args().refresh:
        capture()
    Report(json.loads(SNAPSHOT.read_text())).render()
