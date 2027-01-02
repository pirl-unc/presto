"""Draw the joint G1 comparison directly from its checked ledgers."""

import csv
import json
import math

from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from collect import ARMS, HERE, RESULT

OUT = HERE.parents[2] / "output/pdf/presto-joint-panel-500.pdf"
W, H = 612, 792
INK, SLATE, MUTED, RULE, PAPER = "#152B40", "#375064", "#516677", "#D1DFE2", "#F0F6F6"
TEAL, GOLD, BLUE = "#007568", "#AB4D20", "#395DA3"
COLOR = dict(zip(ARMS, (SLATE, TEAL, GOLD), strict=True))


def rows(name):
    with (RESULT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def data(name):
    return json.loads((RESULT / (name + ".json")).read_text())


def num(x, places=3, signed=False):
    if x is None or x == "":
        return "-"
    return format(float(x), ("+" if signed else "") + f".{places}f")


class Brief:
    def __init__(self):
        OUT.parent.mkdir(exist_ok=True, parents=True)
        rl_config.useA85 = 0
        self.pdf = Canvas(str(OUT), pagesize=(W, H), invariant=True, pageCompression=1)
        self.pdf.setTitle("Presto G1 | Joint training with measured panels")
        self.pdf.setAuthor("Presto / Codex")
        self.last = {r["arm"]: r for r in rows("last")}
        self.curves = rows("trajectory")
        self.ci = {(r["metric"], r["arm"], r["comparison"]): r for r in rows("contrasts")}
        self.external = next(
            r
            for r in rows("references")
            if r["group"] == "filtered_II" and r["source"] == "external"
        )
        assert list(self.last) == ARMS and all(r["step"] == "500" for r in self.last.values())

    def text(self, x, y, s, size=10, color=INK, bold=False, right=False):
        face = "Helvetica-Bold" if bold else "Helvetica"
        c = self.pdf
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        assert c.stringWidth(s, face, size) <= (x - 20 if right else W - x - 20), (x, s)
        (c.drawRightString if right else c.drawString)(x, H - y, s)

    def rect(self, x, y, w, h, color=PAPER):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def line(self, x, y, u, v, color=RULE, width=0.6):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.line(x, H - y, u, H - v)

    def dot(self, x, y, color, r=2.7):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, H - y, r, stroke=0, fill=1)

    def para(self, y, s, size=10, x=36, w=540, color=SLATE):
        for line in simpleSplit(s, "Helvetica", size, w):
            self.text(x, y, line, size, color)
            y += size + 4
        return y

    def page(self, n, section, title, sub):
        self.text(36, 35, "PRESTO    /    G1     +     JOINT TRAINING", 9, TEAL, True)
        self.text(576, 35, section.upper(), 9, MUTED, True, True)
        self.line(36, 46, 576, 46)
        self.text(36, 81, title, 23, INK, True)
        self.para(103, sub, 10.5)
        self.line(36, 750, 576, 750)
        self.text(
            36, 768, "Hitlist v16     /     Validation only     /     29 December 2026", 8, MUTED
        )
        self.text(576, 768, f"0{n}     /     03", 8, TEAL, True, True)

    def label(self, y, title):
        self.text(36, y, title, 12, INK, True)

    def legend(self, y):
        for i, (arm, name) in enumerate(
            zip(ARMS, ["Original pairs", "Grouped pairs", "Grouped interactions"], strict=True)
        ):
            x = 36 + i * 173
            self.line(x, y - 3, x + 15, y - 3, COLOR[arm], 2)
            self.text(x + 22, y, f"{arm}    {name}", 9, COLOR[arm], True)

    def table(self, y, columns, headers, items, step=22):
        self.rect(36, y, 540, step)
        for i, (xs, s) in enumerate(zip(columns, headers, strict=True)):
            self.text(xs, y + 14, s, 8.3, MUTED, True, bool(i))
        y += step
        for vals in items:
            for i, (xs, s) in enumerate(zip(columns, vals, strict=True)):
                self.text(
                    xs,
                    y + 14,
                    s,
                    9.2,
                    COLOR.get(vals[0][:2], SLATE) if i == 0 else INK,
                    i == 0,
                    bool(i),
                )
            y += step
            self.line(36, y, 576, y)

    def plot(self, x, y, w, h, field, title, ref=None, time_axis=False):
        self.text(x, y, title, 10.5, INK, True)
        left = x + 31
        right = x + w - 9
        top = y + 20
        bottom = y + h - 24
        ys = [float(r[field]) for r in self.curves]
        if ref is not None:
            ys.append(ref)
        spread = max(max(ys) - min(ys), 0.01)
        lo = min(ys) - 0.09 * spread
        hi = max(ys) + 0.09 * spread
        if time_axis:
            value = lambda r: float(r["planning_cost_at_8_per_h"])
            last = math.ceil(max(map(value, self.curves)))
            ticks = [i * last / 4 for i in range(5)]
            first = 0
        else:
            value = lambda r: int(r["step"])
            first, last = 100, 500
            ticks = list(range(100, 501, 100))
        xx = lambda k: left + (k - first) / (last - first) * (right - left)
        yy = lambda v: bottom - (v - lo) / (hi - lo) * (bottom - top)
        for t in range(4):
            v = lo + (hi - lo) * t / 3
            self.line(left, yy(v), right, yy(v))
            self.text(left - 5, yy(v) + 2.5, num(v, 2), 7.7, MUTED, right=True)
        for t in ticks:
            self.text(xx(t) + 6, bottom + 14, f"{t:g}", 8, MUTED, right=True)
        if ref is not None:
            self.pdf.setDash(3, 3)
            self.line(left, yy(ref), right, yy(ref), BLUE, 1)
            self.pdf.setDash()
        for arm in ARMS:
            pts = [(xx(value(r)), yy(float(r[field]))) for r in self.curves if r["arm"] == arm]
            for p, q in zip(pts, pts[1:]):
                self.line(*p, *q, COLOR[arm], 1.6)
            for p in pts:
                self.dot(*p, COLOR[arm], 2.15)

    def ranking(self):
        self.page(
            1,
            "01    /    Primary comparison",
            "Keep G1's original pair sampler",
            "C1 led on Class II IC50 ranking at the final checkpoint. C0 led on the last three checkpoints' median and had the lowest error. Every paired Class II ranking interval included zero.",
        )
        self.legend(151)
        self.plot(
            36,
            178,
            258,
            158,
            "macro",
            "Class II macro Spearman by update",
            float(self.external["macro"]),
        )
        self.plot(316, 178, 260, 158, "rmse", "Class II error by update, log10 nM")
        self.para(
            348,
            f"The dashed line marks NetMHCIIpan 4.3e BA on the same 13 eligible alleles ({num(self.external['macro'])}). Lower error is better.",
            9,
        )
        self.label(382, "At update 500")
        self.table(
            395,
            [44, 204, 302, 383, 470, 567],
            ["Arm", "Macro rank", "Late median", "Pooled rank", "RMSE", "Mean bias"],
            [
                [a] + [num(r[k]) for k in ("macro", "rolling_macro", "rho", "rmse", "bias")]
                for a, r in self.last.items()
            ],
        )
        self.label(509, "Change in within-allele rank correlation")
        points = [
            self.ci[metric, a, b]
            for a, b in [("C1", "C0"), ("C3", "C1"), ("C3", "C0")]
            for metric in ["filtered_II", "late_median"]
        ]
        scale = max(abs(float(r[k])) for r in points for k in ["lo95", "hi95"]) * 1.07
        x = lambda z: 303 + 112 * float(z) / scale
        self.line(303, 524, 303, 638, MUTED)
        for i, r in enumerate(points):
            y = 532 + i * 19
            caption = "500" if i % 2 == 0 else "late median"
            self.text(36, y + 3, f"{r['arm']} minus {r['comparison']}    /    {caption}", 9, SLATE)
            color = COLOR[r["arm"]]
            self.line(x(r["lo95"]), y, x(r["hi95"]), y, color, 1.7)
            self.dot(x(r["delta"]), y, color, 3.3)
            self.text(
                576,
                y + 3,
                f"{num(r['delta'], 3, True)}    [{num(r['lo95'])}, {num(r['hi95'])}]",
                9,
                INK,
                right=True,
            )
        self.para(
            658,
            "Lines show paired 95% intervals from 4,000 resamples of 98 peptide families. The late median uses updates 300, 400 and 500. The 676 filtered Class II IC50 rows include 28 alleles. Macro ranking collapses repeated cells and weights the 13 alleles with enough distinct peptides equally. A single seed leaves run-to-run uncertainty open.",
            9.5,
        )
        self.text(
            36,
            724,
            "C1 increased RMSE by 0.066 log10 nM (95% interval +0.027 to +0.102) versus C0.",
            10,
            TEAL,
            True,
        )
        self.pdf.showPage()

    def joint(self):
        self.page(
            2,
            "02    /    Joint outcomes",
            "What else changed during training?",
            "Three fresh starts used the same 256-wide G1, assay mix and 512,000 distinct ligand rows. Each stopped at update 500 of the 2,972-update schedule. Loss is the median within each 100-update block.",
        )
        self.legend(151)
        self.plot(36, 178, 258, 143, "loss", "Median joint loss by update")
        self.plot(316, 178, 260, 143, "macro", "Macro Spearman by budgeted USD", time_axis=True)
        self.para(
            330,
            "Budget uses USD 8 per H100 hour from process start, including startup and compilation. This is a planning rate. The first arm also pays for cold caches. Batches are matched by exposure.",
            9,
        )
        self.label(376, "Joint validation at update 500")
        fields = [
            "historical_I",
            "historical_II",
            "ppv_1to99_I_pres",
            "ppv_1to99_II_pres",
            "hl_clean74_rho",
            "cd8_macro_auc",
            "cd4_macro_auc",
        ]
        self.table(
            390,
            [44, 153, 226, 293, 360, 434, 499, 568],
            ["Arm", "IC50 I", "IC50 II", "PPV I", "PPV II", "Half-life I", "CD8", "CD4"],
            [[a] + [num(r[k]) for k in fields] for a, r in self.last.items()],
        )
        self.para(
            494,
            "IC50 and half-life use Spearman correlation on historical panels of 169, 1,170 and 74 observations. Presentation PPV uses 99 decoys per positive. CD8 and CD4 use macro AUROC. These are secondary checks. Historical IC50 overlap can favor published tools.",
            9,
        )
        self.label(555, "Interaction diagnostic and training cost")
        self.table(
            569,
            [44, 164, 253, 335, 420, 506, 567],
            ["Arm", "Interaction", "Sign score", "Clipped", "s / update", "Peak GiB", "Minutes"],
            [
                [
                    a,
                    num(r["interaction"]),
                    num(r["sign"]),
                    num(r["all_clipped"]),
                    num(r["typical_step"], 2),
                    num(r["peak_gib"], 1),
                    num(float(r["elapsed"]) / 60, 1),
                ]
                for a, r in self.last.items()
            ],
        )
        self.para(
            675,
            "The interaction diagnostic uses 120 peptides from one historical study. Its 164,298 overlapping comparisons share measurements. Sign agreement gives half credit for a predicted tie. Clipping reports the fraction of updates above norm 5. Step time is the median. Peak memory includes warmup.",
            9.4,
        )
        self.pdf.showPage()

    def scope(self):
        self.page(
            3,
            "03    /    Exposure audit",
            "Which comparisons actually changed?",
            "A valid panel needs four distinct peptides, two resolved grooves and eight comparable measurements. The same sample ID alone often combined submissions from different references.",
        )
        tr = data("treatment")
        rejected = data("rejected/provenance")
        self.label(157, "Panel availability across the 500 updates")
        self.table(
            172,
            [44, 174, 275, 383, 482, 566],
            ["Class", "Pair draws", "Sample only", "Mixed sources", "Verified", "Pair share"],
            [
                [
                    c,
                    f"{tr[c]['all']['pairs']:,}",
                    str(rejected[c]["counts"]["total"]),
                    str(rejected[c]["counts"]["total"] - rejected[c]["counts"]["same_reference"]),
                    str(tr[c]["panels"]),
                    f"{100 * tr[c]['treated']['pairs'] / tr[c]['all']['pairs']:.2f}%",
                ]
                for c in ["I", "II"]
            ],
        )
        self.para(
            259,
            "The original sampler produced zero eligible four-peptide panels in a single update. C1 redistributes pairs within 100-update blocks while preserving the class, method and sampling strata. A stricter key permits different groupings, so verified totals cannot be obtained by subtracting the mixed groups.",
            9.6,
        )
        self.label(323, "C3 changes what the data can teach")
        self.rect(36, 340, 540, 77)
        self.text(
            50,
            361,
            "For each peptide, define its gap as log affinity on allele A minus log affinity on allele B.",
            10,
            TEAL,
            True,
        )
        self.para(
            381,
            "Subtracting two peptide gaps cancels a shared allele offset. The six differences from four peptides span three independent directions. Only the unmodified terms can still teach the common offset.",
            9.5,
            50,
            510,
        )
        self.para(
            440,
            f"Of 12,000 Class II auxiliary pairs, {tr['II']['treated']['pairs']} change loss. The shared component accounts for {100 * tr['II']['fraction_energy_removed']:.1f}% of the sum of squared gaps on these panels. That is a property of the measured targets, independent of the trained model. The share of training loss or gradient need not be the same.",
            9.5,
        )
        self.label(507, "Detector coverage in the filtered Class II panel")
        slices = [r for r in rows("slices") if r["axis"] == "detector" and r["step"] == "500"]
        by = {(r["arm"], r["label"]): r for r in slices}
        self.table(
            522,
            [44, 204, 292, 382, 470, 567],
            ["Detector", "Rows", "C0 rank", "C1 rank", "C3 rank", "C3 bias"],
            [
                [label, by["C0", k]["n"]]
                + [num(by[a, k]["rho"]) for a in ARMS]
                + [num(by["C3", k]["bias"])]
                for k, label in [
                    ("radioactivity", "Radioactivity"),
                    ("fluorescence_or_luminescence", "Optical"),
                ]
            ],
        )
        self.para(
            610,
            "All 146 verified Class II panels used radioactivity. Two references account for 144 of them. Optical validation is therefore a transfer check. These pooled correlations also reflect the allele and study mix.",
            9.5,
        )
        self.label(668, "Keep an absolute measurement alongside the contrasts")
        self.para(
            690,
            "C3 reduced C1's mean error by 0.100 log10 nM, but gave no clear advantage over C0. Compare grouping at fixed exposure before changing losses. Negative candidate banks matched throughout. Model-dependent choices of hard negatives differed on 499 of 500 updates.",
            9.5,
        )
        self.pdf.showPage()


if __name__ == "__main__":
    brief = Brief()
    brief.ranking()
    brief.joint()
    brief.scope()
    brief.pdf.save()
    print(OUT)
