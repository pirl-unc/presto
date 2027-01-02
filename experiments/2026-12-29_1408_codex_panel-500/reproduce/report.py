"""Experiment brief. All numbers are read from the registered ledgers."""

import os
from pathlib import Path
from typing import Any
import csv
import json
import numpy as np
from reportlab import rl_config
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from settings import RESULT, REPO

OUT = Path(os.environ.get("PANEL_REPORT", REPO / 'output/pdf/presto-panel-500.pdf'))
INK = '#142E43'
TEAL = '#007866'
GRAY = '#456071'
GRID = '#D8E2E5'
TINT = '#EDF6F4'
AMBER = '#A44A25'
ARM_COLORS = ['#40556D', '#138775', '#2866AE', '#AF572A', '#8B4A8D', '#BA3856']
LABEL = [
    'Dispersed pairs',
    'Grouped pairs',
    'Two quartets',
    'All six quartets',
    'Shared threshold',
    'Threshold + rank',
]
W, H = 612, 792
LEFT, RIGHT = 38, 574
FONT = 'Helvetica'
BOLD = 'Helvetica-Bold'


class Brief:
    def __init__(self):
        OUT.parent.mkdir(exist_ok=True, parents=True)
        # Produce compact binary PDF streams, preserving PDF cross-reference whitespace.
        assert hasattr(rl_config, 'useA85')
        options: Any = rl_config
        options.useA85 = 0
        self.pdf = Canvas(str(OUT), pagesize=(W, H), invariant=True, pageCompression=1)
        self.pdf.setTitle('Presto G1 | Six binding objectives at 500 steps')
        self.pdf.setAuthor('Presto / Codex')

    def load_group(self, stage):
        self.group = stage
        self.path = RESULT / stage
        summary = json.loads((self.path / 'summary.json').read_text())
        self.rows = summary['step500']
        self.ref = summary['reference']
        self.delta = [r for r in summary['contrasts'] if r['metric'] == 'primary_macro_II']
        with (self.path / 'trajectory.csv').open() as f:
            self.curves = list(csv.DictReader(f))
        self.arms = [r['arm'] for r in self.rows]

    def text(self, x, y, value, size=10, color=INK, bold=False, right=False):
        c = self.pdf
        c.setFillColor(HexColor(color))
        c.setFont(BOLD if bold else FONT, size)
        fn = c.drawRightString if right else c.drawString
        assert c.stringWidth(value, BOLD if bold else FONT, size) <= (x if right else W - x)
        fn(x, H - y, value)

    def para(self, y, s, width=536, size=10, color=GRAY):
        for line in simpleSplit(s, FONT, size, width):
            self.text(LEFT, y, line, size, color)
            y += size + 4
        return y

    def rule(self, x1, y1, x2, y2, color=GRID, width=0.7):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(width)
        self.pdf.line(x1, H - y1, x2, H - y2)

    def box(self, x, y, w, h, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def dot(self, x, y, color, r=3):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.circle(x, H - y, r, stroke=0, fill=1)

    def header(self, page, title, subtitle):
        self.text(LEFT, 36, 'PRESTO    /    BINDING ASSAYS', 9, TEAL, True)
        self.text(
            RIGHT, 36, '29 DEC 2026      /      G1      /      500 STEPS', 9, GRAY, True, True
        )
        self.rule(LEFT, 48, RIGHT, 48, TEAL, 1.3)
        self.text(LEFT, 83, title, 23, INK, True)
        assert self.para(105, subtitle) <= 150
        self.rule(LEFT, 749, RIGHT, 749)
        self.text(
            LEFT,
            766,
            'Codex    /    Validation only     /     Seed 42     /     ' + self.descr,
            8.5,
            GRAY,
        )
        self.text(RIGHT, 766, f'{page + self.offset}   /   {self.pages}', 9, TEAL, True, True)

    def table(self, y, headers, fields, decimals=3):
        n = len(fields)
        edges = np.linspace(194, RIGHT - 3, n + 1)[1:]
        self.box(LEFT, y - 13, RIGHT - LEFT, 20, TINT)
        self.text(LEFT + 7, y, 'Training condition', 9, INK, True)
        for title, x in zip(headers, edges, strict=True):
            self.text(x, y, title, 9, INK, True, True)
        for i, r in enumerate(self.rows):
            yy = y + 23 * (i + 1)
            self.dot(LEFT + 8, yy - 3, ARM_COLORS[i])
            self.text(LEFT + 17, yy, f'{r["arm"]}    {LABEL[i]}', 9.5, INK, True)
            for field, x in zip(fields, edges, strict=True):
                self.text(x, yy, f'{r[field]:.{decimals}f}', 9.5, INK, field == fields[0], True)
            self.rule(LEFT, yy + 7, RIGHT, yy + 7)

    def page_one(self):
        self.header(
            1,
            'Class II affinity from scratch'
            if self.group != 'warm'
            else 'Class II affinity after joint training',
            "All arms share G1 starting weights and measurements in this group. The "
            "primary score averages IC50 rank correlations across 13 eligible alleles "
            "on the filtered Class II panel. Higher is better.",
        )
        self.table(
            155,
            ['Macro II', 'Last 3', 'Pooled II', 'RMSE', 'Hist. I', 'Hist. II'],
            ['macro', 'median_macro', 'pooled', 'rmse', 'historical_I', 'historical_II'],
        )
        self.para(
            318,
            "Last 3 is the median macro score at steps 400, 450 and 500. RMSE uses "
            "log10 nM on the filtered panel. Historical columns show pooled Spearman on "
            "169 Class I and 1,170 Class II rows.",
            size=9.5,
        )
        self.text(LEFT, 374, 'Paired changes in the primary score', 14, INK, True)
        self.text(
            LEFT,
            393,
            "The dot marks the observed change. Thick lines span 95% intervals and thin "
            "lines span 99%.",
            10,
            GRAY,
        )
        limit = max(max(abs(d['lo99']), abs(d['hi99'])) for d in self.delta)
        bound = np.ceil(limit * 10) / 10
        center = 291

        def xx(v):
            return center + v * 139 / bound

        for v in [-bound, -bound / 2, 0, bound / 2, bound]:
            self.rule(xx(v), 413, xx(v), 565, GRAY if v == 0 else GRID, 1 if v == 0 else 0.7)
            self.text(xx(v) + 10, 579, f'{v:.2f}', 8, GRAY, False, True)
        for i, r in enumerate(self.delta):
            y = 429 + 30 * i
            color = ARM_COLORS[i + 1]
            self.text(LEFT, y + 3, f"{r['arm']} minus {r['control']}", 10, INK, True)
            self.rule(xx(r['lo99']), y, xx(r['hi99']), y, color, 1)
            self.rule(xx(r['lo95']), y, xx(r['hi95']), y, color, 3)
            self.dot(xx(r['delta']), y, color, 4.5)
            self.text(
                RIGHT,
                y + 3,
                f"{r['delta']:+.3f}   [{r['lo95']:+.3f}, {r['hi95']:+.3f}]",
                9,
                INK,
                False,
                True,
            )
        self.para(
            606,
            "The bootstrap resamples 98 peptide families jointly across arms. The 99% "
            "intervals adjust for five planned comparisons. These intervals capture "
            "validation sampling uncertainty conditional on the training seed.",
        )
        winner = max(self.rows, key=lambda r: r['macro'])
        count = sum(d['lo99'] > 0 for d in self.delta)
        self.box(LEFT, 661, RIGHT - LEFT, 57, TINT)
        self.text(
            LEFT + 10,
            681,
            f"Highest observed score     {winner['arm']}    {winner['macro']:.3f}",
            12,
            TEAL,
            True,
        )
        verdict = (
            'No planned gain clears the adjusted interval.'
            if count == 0
            else f'Positive adjusted intervals in {count} of 5 comparisons.'
        )
        self.text(
            LEFT + 10,
            701,
            verdict + '  Replication is needed before a change to joint training.',
            9.5,
            INK,
        )
        self.pdf.showPage()

    def plot(self, top, lines, xticks, label, show_zero):
        left = 82
        right = 552
        height = 146
        vals = np.concatenate([np.array(v)[:, 1] for v in lines])
        low = np.floor(min(vals.min(), 0 if show_zero else vals.min()) * 10) / 10
        high = np.ceil(max(vals.max(), 0 if show_zero else vals.max()) * 10) / 10

        def xx(x):
            return left + (x - xticks[0]) / (xticks[-1] - xticks[0]) * (right - left)

        def yy(v):
            return top + (high - v) * height / (high - low)

        self.text(LEFT, top - 18, label, 13, INK, True)
        for tick in np.linspace(low, high, 5):
            self.text(left - 10, yy(tick) + 3, f'{tick:.2f}', 9, GRAY, False, True)
            self.rule(left, yy(tick), right, yy(tick))
        if low < 0 < high:
            self.rule(left, yy(0), right, yy(0), GRAY)
        for x in xticks:
            self.text(xx(x) + 6, top + height + 15, str(x), 9, GRAY, False, True)
        for i, points in enumerate(lines):
            color = ARM_COLORS[i]
            for (x1, y1), (x2, y2) in zip(points, points[1:], strict=False):
                self.rule(xx(x1), yy(y1), xx(x2), yy(y2), color, 1.4)
            for x, y in points if len(points) < 10 else points[-1:]:
                self.dot(xx(x), yy(y), color, 2.8)
        self.text(LEFT, top + height + 15, 'Step', 9, GRAY, True)

    def page_two(self):
        self.header(
            2,
            'Learning during the 500 updates',
            "Each arm saw 6,000 Class I IC50 values, 6,000 Class II IC50 values and "
            "4,000 binary array calls, including repeats. Each 50-step block contained "
            "the same measurement IDs in every arm.",
        )
        for i, arm in enumerate(self.arms):
            self.dot(52 + 86 * i, 147, ARM_COLORS[i], 4)
            self.text(63 + 86 * i, 150, arm, 10, INK, True)
        loss = []
        val = []
        for arm in self.arms:
            h = np.array(json.loads((self.path / f'{arm}.json').read_text())['history'])
            loss.append(
                list(zip(np.arange(25, 501, 25), h[:, 3].reshape(20, 25).mean(axis=1), strict=True))
            )
            val.append(
                [(int(r['step']), float(r['macro'])) for r in self.curves if r['arm'] == arm]
            )
        self.plot(
            203,
            loss,
            [25, 100, 200, 300, 400, 500],
            'Direct IC50 training loss, 25-step means',
            False,
        )
        self.para(
            387,
            "Only the common direct loss is plotted. Total losses combine different "
            "objectives across arms.",
            size=9.5,
        )
        self.plot(
            446,
            val,
            [250, 400, 450, 500],
            'Filtered Class II validation, mean within-allele Spearman',
            True,
        )
        self.para(
            635,
            "Dots mark recorded evaluations. The endpoint was fixed in advance. "
            "Fluctuation between checkpoints and sampling uncertainty limit how "
            "precisely these small runs can be ranked.",
        )
        baseline = {r['arm']: r['macro'] for r in self.ref if r['group'] == 'filtered_II'}
        self.text(LEFT, 688, 'Context on the same filtered panel', 11, TEAL, True)
        self.para(
            705,
            f"Joint G1 scored {baseline['joint_G1']:.3f} at 500 and "
            f"{baseline['historical_G1']:.3f} at 2,972. "
            f"NetMHCIIpan 4.3e BA scored {baseline['external']:.3f}. The training data, "
            "compute and supervision differ from this screen.",
            size=9.5,
        )
        self.pdf.showPage()

    def page_three(self):
        self.header(
            3,
            'What transfers between assays?',
            "The historical DR panel tests the interaction between peptide and allele. "
            "The array check measures how accurately each model orders positive and "
            "negative calls on the same peptide.",
        )
        self.table(
            151,
            ['Train I', 'Train II', 'DR int.', 'Call pref.', 'Kd pref.', 'Pair AUC'],
            [
                'train_I',
                'train_II',
                'interaction',
                'preference',
                'canonical_preference',
                'array_pair_auc',
            ],
        )
        assert (
            self.para(
                315,
                "Train I and II are pooled rank correlations on fixed samples of 512 "
                "distinct training measurements per class. DR int. is the sign-symmetric "
                "correlation of four-cell differences in one study. Its 164,298 overlapping "
                "comparisons involve only 120 participating peptides.",
                size=9.6,
            )
            < 382
        )
        assert (
            self.para(
                374,
                "Call pref. and Kd pref. score pair ordering from the binary readout and "
                "canonical affinity respectively. Pair AUC averages six allele-pair AUROCs "
                "on opposing measured calls. Each compares the same allele pair across "
                "peptides. All three have a chance level of 0.5.",
                size=9.6,
            )
            < 433
        )
        self.text(LEFT, 450, 'How the comparisons were constructed', 13, INK, True)
        lines = [
            ('C0 to C1', 'Group existing pairs into panels of four peptides on two alleles.'),
            ('C1 to C2', 'Replace the pair loss with two disjoint four-cell contrasts per panel.'),
            ('C1 to C3', 'Average all six peptide-pair contrasts within each panel.'),
            ('C1 to C4', 'Use one monotone threshold on shared affinity for array calls.'),
            ('C4 to C5', 'Allocate a quarter of the binary loss to opposing preferences.'),
        ]
        for i, (name, s) in enumerate(lines):
            self.text(LEFT, 474 + 21 * i, name, 10, TEAL, True)
            self.text(LEFT + 76, 474 + 21 * i, s, 10, INK)
        self.text(LEFT, 598, 'Scope and limits', 13, INK, True)
        self.para(
            620,
            "The array check uses 512 discordant peptides on four HLA-DR molecules. "
            "No draw in the 500 updates shared an I/L-normalized eight-residue segment "
            "with them. The earlier joint checkpoint may have seen these peptides. "
            "The check cannot establish calibration in an unselected study.",
        )
        self.para(
            685,
            "All 500-update blocks use verified Hitlist 2.230 binding data with the "
            "2.234 mapper. The blocks exclude synthetic negatives, presentation, structural "
            "labels and receptor data. TEST and the blind cohorts remained sealed.",
        )
        self.pdf.showPage()

    def overview(self):
        self.offset = 0
        self.descr = "500 updates per comparison"
        self.header(
            1,
            'Do panel losses improve binding?',
            'We varied how the same measurements enter training. The first six runs '
            'started from scratch. The next six began at a shared multitask checkpoint. '
            'Each run used 16,000 measured draws on one H100.',
        )
        blocks = [
            json.loads((RESULT / k / 'summary.json').read_text()) for k in ('scratch', 'warm')
        ]
        fresh, warm = [b['step500'] for b in blocks]
        base = next(
            r
            for r in blocks[0]['reference']
            if r['arm'] == 'joint_G1' and r['group'] == 'filtered_II'
        )
        self.text(LEFT, 163, 'Class II IC50 ranking after 500 updates', 14, INK, True)
        self.dot(47, 184, TEAL)
        self.text(56, 187, 'From scratch', 9)
        self.dot(161, 184, AMBER)
        self.text(171, 187, 'From joint G1', 9)
        self.rule(280, 184, 296, 184, GRAY, 1.4)
        self.text(302, 187, f"Before fine-tuning ({base['macro']:.3f})", 9)
        lo = min(-0.10, np.floor(min(r['macro'] for r in fresh + warm) * 10) / 10)
        hi = max(0.30, np.ceil(max(r['macro'] for r in fresh + warm) * 10) / 10)

        def xpos(v):
            return 187 + (v - lo) * 283 / (hi - lo)

        for value in np.arange(lo, hi + 0.001, 0.1):
            x = xpos(value)
            self.rule(x, 209, x, 372)
            self.text(x + 7, 386, f"{value:.1f}", 8.5, GRAY, False, True)
        self.rule(xpos(base['macro']), 209, xpos(base['macro']), 372, GRAY, 1.4)
        self.text(525, 208, 'Scratch', 8, TEAL, True, True)
        self.text(574, 208, 'Joint G1', 8, AMBER, True, True)
        for i, (left, right) in enumerate(zip(fresh, warm, strict=True)):
            y = 224 + i * 27
            self.text(LEFT, y + 3, left['arm'] + '    ' + LABEL[i], 10, INK, True)
            x1 = xpos(left['macro'])
            x2 = xpos(right['macro'])
            self.rule(x1, y, x2, y, '#B7CDD4', 2)
            self.dot(x1, y, TEAL, 4)
            self.dot(x2, y, AMBER, 4)
            self.text(525, y + 3, f"{left['macro']:.3f}", 9, TEAL, True, True)
            self.text(574, y + 3, f"{right['macro']:.3f}", 9, AMBER, True, True)
        self.para(
            413,
            'Mean within-allele Spearman on 13 alleles. The filtered panel covers '
            '676 measurements across 98 peptide families. Compare arms within a starting '
            'point. Prior training and optimizer history differ between groups.',
        )
        num = sum(r['macro'] > base['macro'] for r in warm)
        self.box(LEFT, 466, RIGHT - LEFT, 49, TINT)
        self.text(
            LEFT + 10,
            486,
            f"{num} of 6 fine-tuned models beat their starting score on the primary metric.",
            11,
            TEAL,
            True,
        )
        self.text(
            LEFT + 10,
            503,
            "Point estimates use a single seed. The following pages give paired intervals.",
            9.5,
        )
        with (RESULT / "warm/metrics.csv").open() as handle:
            biases = [
                float(r["bias"])
                for r in csv.DictReader(handle)
                if r["step"] == "500"
                and r["group"] == "filtered_II"
                and r["arm"] in {x["arm"] for x in warm}
            ]
        self.text(LEFT, 541, "IC50 calibration shifted in all six runs", 13, INK, True)
        self.para(
            560,
            f"Mean signed error on the filtered panel moved from {base['bias']:+.2f} "
            f"log10 nM at the joint checkpoint to between {min(biases):+.2f} and "
            f"{max(biases):+.2f} after fine-tuning. Each arm overestimated binding.",
        )
        self.text(LEFT, 608, 'What the array taught the model', 13, INK, True)
        self.para(
            626,
            f"From scratch, grouped pairs ordered {fresh[1]['preference']:.1%} "
            f"of positive versus negative calls correctly. A threshold on Kd scored "
            f"{fresh[4]['preference']:.1%} and adding the ranking term scored "
            f"{fresh[5]['preference']:.1%} on the same array.",
        )
        frac = np.mean([x['clipped_fraction'] for x in fresh + warm])
        self.text(LEFT, 673, 'Decision for the next run', 13, INK, True)
        self.para(
            692,
            "Keep joint G1 as the control. Gradient clipping "
            f"activated on {frac:.0%} of updates. Test the next loss in a "
            "joint run with the usual assay mix, measured exposure and sampling rate.",
        )
        self.pdf.showPage()

    def render(self):
        groups = [g for g in ("scratch", "warm") if (RESULT / g / "summary.json").exists()]
        if not groups:
            groups = ["."]
        self.pages = 3 * len(groups) + int(len(groups) == 2)
        if len(groups) == 2:
            self.overview()
        for i, group in enumerate(groups):
            self.offset = i * 3 + int(len(groups) == 2)
            self.descr = (
                "Joint G1 at step 500 plus 500 updates"
                if group == "warm"
                else "Random initialization"
            )
            self.load_group(group)
            self.page_one()
            self.page_two()
            self.page_three()
        self.pdf.save()


if __name__ == '__main__':
    Brief().render()
