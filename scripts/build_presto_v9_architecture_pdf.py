"""Generate vector diagrams and compile the Presto V9 Architecture, I/O & Data Audit PDF."""

from __future__ import annotations

import pathlib
import subprocess

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = pathlib.Path("experiments/reports")
FIG_DIR = OUT_DIR / "presto_v9_arch_figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean editorial color palette
NAVY = "#1B365D"
SLATE = "#334155"
TEAL = "#0F766E"
BLUE = "#2563EB"
INDIGO = "#4338CA"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
EMERALD = "#047857"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    *,
    fc: str = "#FFFFFF",
    ec: str = NAVY,
    title_bg: str | None = None,
    title_color: str = "#FFFFFF",
    fontsize: float = 8.0,
    title_size: float = 8.8,
    lw: float = 1.3,
    rad: float = 0.015,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    if title_bg is not None:
        th = min(h * 0.34, 0.062)
        hdr = FancyBboxPatch(
            (x, y + h - th),
            w,
            th,
            boxstyle=f"round,pad=0.004,rounding_size={rad}",
            facecolor=title_bg,
            edgecolor=ec,
            linewidth=lw * 0.8,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - th / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        if body:
            ax.text(
                x + w / 2,
                y + (h - th) / 2,
                body,
                ha="center",
                va="center",
                fontsize=fontsize,
                color="#1E293B",
                linespacing=1.28,
                zorder=4,
            )
    else:
        txt = f"{title}\n{body}" if body else title
        ax.text(
            x + w / 2,
            y + h / 2,
            txt,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if not body else "normal",
            color="#0F172A",
            linespacing=1.28,
            zorder=4,
        )


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = SLATE,
    lw: float = 1.5,
    style: str = "-|>",
    ls: str = "-",
    rad: float = 0.0,
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.015),
    label_size: float = 7.2,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=style,
        mutation_scale=11,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x0 + x1) / 2 + label_offset[0], (y0 + y1) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=label_size,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.88),
            zorder=6,
        )


def make_fig1_causal_dag() -> pathlib.Path:
    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background stage bands
    for bx, bw, lbl, col in [
        (0.01, 0.225, "INPUTS (100% Sequence & Assay Grounded)", "#EFF6FF"),
        (0.255, 0.515, "CAUSAL LATENT DAG (Zero mhc_class String Shortcuts)", "#F8FAFC"),
        (0.79, 0.20, "34 CANONICAL READOUT HEADS", "#ECFDF5"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (bx, 0.02),
                bw,
                0.94,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                facecolor=col,
                edgecolor=BORDER,
                linewidth=1.0,
                zorder=0,
            )
        )
        ax.text(
            bx + bw / 2,
            0.935,
            lbl,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=NAVY,
        )

    # Column 1: Inputs
    _box(
        ax,
        0.022,
        0.74,
        0.20,
        0.16,
        "Peptide & Flanks",
        "Peptide (5-42 aa)\nN/C flanks (+/-15 aa)\nTerminus flags & multi-\njunction candidates",
        fc="#FFFFFF",
        ec=BLUE,
        title_bg=BLUE,
        fontsize=7.6,
    )
    _box(
        ax,
        0.022,
        0.54,
        0.20,
        0.175,
        "4-Domain MHC Ectodomain",
        "groove1 + groove2 (IMGT\n87aa binding_groove +\n13-slot TCR/KIR rim)\n"
        "stalk1/stalk2 (CD8/CD4)",
        fc="#FFFFFF",
        ec=INDIGO,
        title_bg=INDIGO,
        fontsize=7.5,
    )
    _box(
        ax,
        0.022,
        0.34,
        0.20,
        0.175,
        "Physiological & APC Context",
        "KO/KD/OE genes (seq-enc)\nCytokines & inhibitors\n"
        "Enzyme seq, cell type,\ndelivery, species (WT=0)",
        fc="#FFFFFF",
        ec=TEAL,
        title_bg=TEAL,
        fontsize=7.5,
    )
    _box(
        ax,
        0.022,
        0.18,
        0.20,
        0.135,
        "MS & Physical Assay Axes",
        "10-axis MS metadata +\nprecursor charge z (1-6)\nRadiometric/Fluor/Temp/pH",
        fc="#FFFFFF",
        ec=AMBER,
        title_bg=AMBER,
        fontsize=7.5,
    )
    _box(
        ax,
        0.022,
        0.035,
        0.20,
        0.125,
        "Immune Receptors",
        "Paired TCR alpha/beta\nCD8/CD4 co-receptor\nNK (NKG2A/C, KIR2DL)",
        fc="#FFFFFF",
        ec=CRIMSON,
        title_bg=CRIMSON,
        fontsize=7.5,
    )

    # Column 2: Causal Latent Stages
    _box(
        ax,
        0.275,
        0.65,
        0.23,
        0.24,
        "Stage 1: pMHC Binding (Q0)",
        "Shared 2-layer Peptide Enc +\nGrooveSurface / IMGT 87aa\n"
        "[G0..G4 Binding Head]\n-> z_bind, log10(Kd),\n"
        "   Boltzmann FE, open_prob,\n   register & role marginals",
        fc="#FFFFFF",
        ec=INDIGO,
        title_bg=INDIGO,
        fontsize=7.6,
    )
    _box(
        ax,
        0.275,
        0.37,
        0.23,
        0.24,
        "Stage 2: Processing (Q1)",
        "Dual-Path Multi-Junction CNN\nz_proc_cyto (20S/TAP/ERAP)\n"
        "z_proc_endo (Cathepsin/DM)\nSplit N-/C-term boundaries\n"
        "Enzyme InteractionNode +\nZero-at-WT z_ctx modulation",
        fc="#FFFFFF",
        ec=TEAL,
        title_bg=TEAL,
        fontsize=7.5,
    )
    _box(
        ax,
        0.535,
        0.53,
        0.215,
        0.28,
        "Stage 3: Presentation (Q3)",
        "Hard-deadzone open gate:\nclosed->cyto, open->endo\n"
        "c_pres_phys = -s*(Kd-theta)\n  + c_endog*a*log_sig(q1)\n"
        "+ bounded WT loading delta\n+ open-gated z_ctx KO delta\n"
        "MIL logmeanexp over alleles",
        fc="#FFFFFF",
        ec=NAVY,
        title_bg=NAVY,
        fontsize=7.4,
    )
    _box(
        ax,
        0.535,
        0.25,
        0.215,
        0.23,
        "Stage 4: MS Physics (Q4)",
        "Dedicated MHC-free Peptide\nEncoder -> z_ms (2-layer)\n"
        "Exact additive log-odds:\nms_obs = pres + ms_det\n"
        "Paradigm intensity (DDA/\nDIA/Targeted), RT, phys IM",
        fc="#FFFFFF",
        ec=AMBER,
        title_bg=AMBER,
        fontsize=7.4,
    )
    _box(
        ax,
        0.275,
        0.05,
        0.475,
        0.165,
        "Stage 5: Immune Recognition (Q5) -- Detached Upstream Gradients",
        "4-Way Interaction: detached z_bind + 4D z_mhc (13-slot TCR/KIR rim) + "
        "z_coreceptor + Localized TCR Attn\n"
        "Unified Supply Anchor: log_odds = recog_head - s_rec*(Kd.detach - theta) "
        "+ c_endog*lift*log_sig(q1.detach)\n"
        "Spares binding/processing from noisy T-cell labels while preserving "
        "biophysical Kd & presentation coupling",
        fc="#FFFFFF",
        ec=CRIMSON,
        title_bg=CRIMSON,
        fontsize=7.4,
    )

    # Column 3: Outputs
    _box(
        ax,
        0.803,
        0.74,
        0.175,
        0.16,
        "Binding & Stability",
        "IC50/Kd/EC50 (radio/fluor/\ncellular/direct heads)\n"
        "Half-life (thermo-anchored),\nTm/Td50, koff/kon, Yeast",
        fc="#FFFFFF",
        ec=INDIGO,
        title_bg=INDIGO,
        fontsize=7.3,
    )
    _box(
        ax,
        0.803,
        0.56,
        0.175,
        0.155,
        "Presentation & Elution",
        "Surface presentation\nMono/polyallelic MS elution\nUntyped-MHC MS obs\n"
        "APC KO/OE fold-change",
        fc="#FFFFFF",
        ec=NAVY,
        title_bg=NAVY,
        fontsize=7.3,
    )
    _box(
        ax,
        0.803,
        0.38,
        0.175,
        0.155,
        "Processing & Digestion",
        "Cleavage (overall, N, C)\nTAP transport & TAP IC50\n"
        "Bulk 4-enzyme digestion\nComposite endog AP score",
        fc="#FFFFFF",
        ec=TEAL,
        title_bg=TEAL,
        fontsize=7.3,
    )
    _box(
        ax,
        0.803,
        0.21,
        0.175,
        0.145,
        "MS Detectability & Phys",
        "DDA/DIA/Targeted detect\nQuant MS intensity\nLC Retention Time (RT)\n"
        "TIMS Ion Mobility (1/K0)",
        fc="#FFFFFF",
        ec=AMBER,
        title_bg=AMBER,
        fontsize=7.3,
    )
    _box(
        ax,
        0.803,
        0.04,
        0.175,
        0.145,
        "T-Cell & NK Recognition",
        "CD8+/CD4+ Multimer,\nSoluble, Act/Prol, Cyto\nPaired TCR InfoNCE\nNK (NKG2A/C, KIR2DL)",
        fc="#FFFFFF",
        ec=CRIMSON,
        title_bg=CRIMSON,
        fontsize=7.3,
    )

    # Wiring arrows
    _arrow(ax, 0.222, 0.82, 0.275, 0.79, color=BLUE)
    _arrow(ax, 0.222, 0.77, 0.275, 0.55, color=BLUE)
    _arrow(ax, 0.222, 0.65, 0.275, 0.72, color=INDIGO)
    _arrow(ax, 0.222, 0.43, 0.275, 0.47, color=TEAL)
    _arrow(ax, 0.222, 0.25, 0.535, 0.34, color=AMBER, rad=-0.08)
    _arrow(ax, 0.222, 0.10, 0.275, 0.12, color=CRIMSON)

    # Internal causal edges
    _arrow(
        ax,
        0.505,
        0.74,
        0.535,
        0.70,
        color=INDIGO,
        lw=2.0,
        label="Kd, open",
        label_offset=(0.0, 0.03),
    )
    _arrow(
        ax,
        0.505,
        0.52,
        0.535,
        0.59,
        color=TEAL,
        lw=2.0,
        label="z_proc, q1",
        label_offset=(0.0, -0.025),
    )
    _arrow(
        ax,
        0.642,
        0.53,
        0.642,
        0.48,
        color=NAVY,
        lw=2.0,
        label="+ pres",
        label_offset=(0.045, 0.0),
    )
    # Detached arrows to Stage 5 routed strictly through empty whitespace (zero box crossings!)
    _arrow(
        ax,
        0.505,
        0.67,
        0.520,
        0.215,
        color=CRIMSON,
        lw=1.4,
        ls="--",
        rad=0.0,
        label="detached z_bind, Kd",
        label_offset=(-0.012, -0.175),
    )
    _arrow(
        ax,
        0.385,
        0.37,
        0.385,
        0.215,
        color=CRIMSON,
        lw=1.4,
        ls="--",
        rad=0.0,
        label="detached q1",
        label_offset=(-0.052, 0.0),
    )

    # Stage -> Output arrows
    _arrow(ax, 0.505, 0.81, 0.803, 0.82, color=INDIGO, rad=-0.05)
    _arrow(ax, 0.750, 0.65, 0.803, 0.64, color=NAVY)
    _arrow(ax, 0.505, 0.45, 0.803, 0.45, color=TEAL, rad=0.05)
    _arrow(ax, 0.750, 0.34, 0.803, 0.29, color=AMBER)
    _arrow(ax, 0.750, 0.12, 0.803, 0.11, color=CRIMSON)

    fig.tight_layout(pad=0.2)
    out = FIG_DIR / "fig1_causal_dag.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_pmhc_interfaces() -> pathlib.Path:
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Wave G Head-to-Head Comparison: Five Sequence-Grounded pMHC Binding Interfaces (G0 - G4)",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        0.928,
        "All 5 share the exact same IMGT 87aa binding_groove, peptide encoder, "
        "Muon+AdamW optimizer, Hitlist v14 corpus, and zero mhc_class labels",
        ha="center",
        va="center",
        fontsize=8.2,
        color=SLATE,
    )

    cols = [
        (
            "G0: Anchor Sliding\n(12.2M params)",
            SLATE,
            [
                ("1. Inputs (Dead p_coords)", "Absolute pep pos only;\nno d_C or global AdaLN"),
                (
                    "2. Rigid 9-Mer Slicing",
                    "Enumerate (start, len);\nGaussian / anchor-pinned\ncollapse -> 9 fixed slots",
                ),
                (
                    "3. 1-Way Interaction",
                    "Soft-pocket bilinear (9x87)\n+ Direct raw-AA bilinear\n"
                    "+ 1-way xattn (no MHC upd)",
                ),
                (
                    "4. Mean PFR + Boltzmann",
                    "Adj + mean flank readout;\nBoltzmann FE + geom prior\nStep-500: 79.7% Mean6",
                ),
            ],
        ),
        (
            "G1: Fixed Sliding\n(13.9M params)",
            BLUE,
            [
                (
                    "1. Dual-Term + RoPE + AdaLN",
                    "Open-gated (d_N, d_C, log L)\n1D RoPE pep self-attn +\n"
                    "global (z_p, z_m) AdaLN",
                ),
                (
                    "2. Anchor-Pinned 9-Slots",
                    "Same contiguous windows;\nIMGT 5D groove coords\n(half, helix, x_g, rim)",
                ),
                (
                    "3. Residue PFR <-> Rim Attn",
                    "Flanking residues attend\ndirectly to 87 MHC slots;\n"
                    "soft-pocket + direct bilin",
                ),
                (
                    "4. Boltzmann FE Readout",
                    "No peptide->MHC feedback\n(isolates rep/PFR gains)\nStep-500: 73.4% Mean6",
                ),
            ],
        ),
        (
            "G2: Design B Bidir\n(19.3M params)",
            INDIGO,
            [
                ("1. Same G1 Rich Tokens", "Dual-term + RoPE + AdaLN\n+ IMGT 5D groove coords"),
                (
                    "2. 2x Induced-Fit Rounds",
                    "Peptide <-> MHC cross-attn\nupdates ALL 87 groove slots\n"
                    "+ 4-role feedback to MHC",
                ),
                (
                    "3. Chunked Per-Pair K/V",
                    "Unique-grid chunked K/V\nsoft-pocket & xattn over\ninduced-fit MHC pockets",
                ),
                (
                    "4. Boltzmann FE Readout",
                    "Tests induced-fit + PFR\non sliding register head\nStep-500: 80.1% 1:99 I",
                ),
            ],
        ),
        (
            "G3: Design A Pairformer+DP\n(18.2M params, Frontier)",
            TEAL,
            [
                (
                    "1. Single + 2D Pair Track",
                    "h_p [L,d], h_m [87,d],\nZ [L,87,32] raw-AA + ctx\nouter-prod + 2D coords",
                ),
                (
                    "2. 3x Pairformer Layers",
                    "Pair-biased Pep<->MHC\nRoPE SA + outer update +\naxial/diag 2D conv + roles",
                ),
                (
                    "3. 13-State Monotone DP",
                    "NO 9-mer slicing / blur!\nN_PFR*->P1..4->B*->P5?\n->B*->P6..9->C_PFR*",
                ),
                (
                    "4. Exact Marginals & Contacts",
                    "Length-inv Boltzmann FE,\n12-role gamma, PDB C_beta\n"
                    "Step-500: 11/11 Causality",
                ),
            ],
        ),
        (
            "G4: Design C Sinkhorn\n(17.4M params)",
            AMBER,
            [
                (
                    "1. Identical Pair Track",
                    "Same h_p [L,d], h_m [87,d]\n& explicit 2D Z [L,87,32]",
                ),
                (
                    "2. 3x Pairformer Layers",
                    "Same bidirectional pair-\nbiased Pairformer stack\nwith axial/diag updates",
                ),
                (
                    "3. Unconstrained Sinkhorn",
                    "5-iter log-Sinkhorn OT\ndoubly-stochastic plan\n(no 9-pocket automaton)",
                ),
                (
                    "4. Pooled Plan + Roles",
                    "Max theoretical generality;\nweaker early weak-MS bias\nStep-500: 110.9% HL I",
                ),
            ],
        ),
    ]

    w = 0.184
    gap = 0.013
    x0 = 0.015
    for idx, (hdr, col, steps) in enumerate(cols):
        cx = x0 + idx * (w + gap)
        # Column container
        ax.add_patch(
            FancyBboxPatch(
                (cx, 0.03),
                w,
                0.865,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                facecolor="#F8FAFC",
                edgecolor=col,
                linewidth=1.5 if idx == 3 else 1.1,
                zorder=1,
            )
        )
        # Header banner
        ax.add_patch(
            FancyBboxPatch(
                (cx, 0.805),
                w,
                0.09,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                facecolor=col,
                edgecolor=col,
                linewidth=1.0,
                zorder=2,
            )
        )
        ax.text(
            cx + w / 2,
            0.85,
            hdr,
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#FFFFFF",
            zorder=3,
        )
        bh = 0.155
        ys = [0.625, 0.435, 0.245, 0.055]
        for s_i, (stitle, sbody) in enumerate(steps):
            sy = ys[s_i]
            _box(
                ax,
                cx + 0.008,
                sy,
                w - 0.016,
                bh,
                stitle,
                sbody,
                fc="#FFFFFF",
                ec=col,
                title_bg="#E2E8F0" if s_i < 3 else col,
                title_color="#0F172A" if s_i < 3 else "#FFFFFF",
                fontsize=6.9,
                title_size=7.3,
                lw=0.9,
                rad=0.01,
            )
            if s_i < 3:
                _arrow(ax, cx + w / 2, sy, cx + w / 2, ys[s_i + 1] + bh, color=col, lw=1.3)

    fig.tight_layout(pad=0.2)
    out = FIG_DIR / "fig2_pmhc_interfaces.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_antigen_processing() -> pathlib.Path:
    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Antigen Processing Architecture: Dual Cytosolic & Endosomal Pathways "
        "with Zero-Class-Label Openness Routing",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=NAVY,
    )

    # Left: Flank Window & Multi-Junction CNN
    _box(
        ax,
        0.02,
        0.52,
        0.24,
        0.38,
        "1. Multi-Junction Flank CNN",
        "Input window [M, 2*15 + L]:\n"
        "  [N-flank (15aa) | Peptide (L) | C-flank (15aa)]\n"
        "  + protein N-/C-terminus booleans\n"
        "2-Layer 1D-CNN (32->64->64, k=5,3)\n"
        "Extract 4 local boundary signatures:\n"
        "  [h_N_junc, h_C_junc, inner_max, pep_mean]\n"
        "MIL attention pool across candidate\n  protein junctions (when ambiguous)",
        fc="#FFFFFF",
        ec=BLUE,
        title_bg=BLUE,
        fontsize=7.3,
    )

    # Bottom-left: Physiological Context & Enzyme Sequences
    _box(
        ax,
        0.02,
        0.08,
        0.24,
        0.37,
        "2. Sequence-Grounded Context",
        "PhysiologicalContextEncoder (WT = 0.0):\n"
        "  * APM Genes (ProteinPoolCNN seq):\n"
        "    B2M, TAP1/2, ERAP1/2, TAPBP,\n"
        "    TAPBPR, CALR, CANX, HLA-DM/DO,\n"
        "    CD74, PSMB8/9/10 -> lost/overexpr\n"
        "  * Cytokines & Drugs: IFNG, TNF,\n"
        "    epoxomicin, DG011a, palbociclib\n"
        "  * Enzyme seq: c20S, i20S, TAP, ERAP1,\n"
        "    Cat B/D/E/G/K/L/S/V, LGMN, Trypsin",
        fc="#FFFFFF",
        ec=TEAL,
        title_bg=TEAL,
        fontsize=7.1,
    )

    # Middle: Split Parallel Branches
    _box(
        ax,
        0.31,
        0.65,
        0.235,
        0.25,
        "3a. Endogenous Cytosolic Path",
        "z_proc_cyto -> ZeroAtWT(z_ctx)\n"
        "Models 20S/i20S C-term cleavage,\n"
        "TAP1/2 transport, ERAP1/2 trimming\n"
        "Parallel split boundary heads:\n"
        "  z_proc_n (N-term / ERAP)\n"
        "  z_proc_c (C-term / Proteasome)",
        fc="#FFFFFF",
        ec=INDIGO,
        title_bg=INDIGO,
        fontsize=7.3,
    )
    _box(
        ax,
        0.31,
        0.36,
        0.235,
        0.23,
        "3b. Endosomal-Lysosomal Path",
        "z_proc_endo -> ZeroAtWT_endo(z_ctx)\n"
        "Independent projection + junction MIL\n"
        "Models Cathepsin S/L/B/D/E/V,\n"
        "Legumain cleavage, invariant chain\n"
        "(CD74), and HLA-DM / HLA-DO editing",
        fc="#FFFFFF",
        ec=EMERALD,
        title_bg=EMERALD,
        fontsize=7.3,
    )
    _box(
        ax,
        0.31,
        0.08,
        0.235,
        0.22,
        "3c. Direct Enzyme Readouts (Q1)",
        "proc_enzyme_node(z_proc_ctx, z_enz)\n"
        "Supervised directly by:\n"
        "  * soh2024 + invitrospi + zittlau (20S)\n"
        "  * MEROPS (9 endolysosomal proteases)\n"
        "  * DeepTAP + Peters 2003 (TAP IC50)\n"
        "  * Bulk 4-enzyme proteomics (160k)",
        fc="#FFFFFF",
        ec=AMBER,
        title_bg=AMBER,
        fontsize=7.2,
    )

    # Right: Hard-Deadzone Openness Gate & Stage 3 Fusion (extra gutter for clean gate labels!)
    _box(
        ax,
        0.625,
        0.52,
        0.355,
        0.38,
        "4. Sequence-Derived Openness Routing (Zero Class Labels!)",
        "pair_open_prob = 0.5 * (sigmoid(-kappa_n) + sigmoid(-kappa_c))\n"
        "Hard-deadzone gate  g_open = clamp((open - 0.15) / 0.70, 0, 1):\n"
        "  * Closed MHC-I grooves (open <= 0.15) -> EXACT g_open = 0.0\n"
        "    100% Cytosolic path + closed pres_ctx_mod (0.0 grad to open!)\n"
        "  * Open MHC-II grooves (open >= 0.85)  -> EXACT g_open = 1.0\n"
        "    100% Endosomal path + open pres_ctx_mod_open\n"
        "  * Eliminates scale-invariant Adam 0.001 sigmoid tail bleed:\n"
        "    B2M KO collapses Class I (-3.88) while sparing Class II (-0.16)!",
        fc="#FFFFFF",
        ec=NAVY,
        title_bg=NAVY,
        fontsize=7.1,
    )
    _box(
        ax,
        0.625,
        0.08,
        0.355,
        0.37,
        "5. Delivery Gating & APC Perturbation Supervision",
        "Delivery gate  c_endog = 0 for exogenous peptide / preformed pMHC,\n"
        "  c_endog = 1 for endogenous cellular antigen presentation:\n"
        "  c_pres_phys = -s_kd*(Kd - theta_kd) + c_endog * a_proc * log_sig(q1)\n"
        "  c_pres = c_pres_phys + c_endog * delta_WT + delta_ctx(KO/OE/cytokine)\n"
        "Supervised by 395,566 paired within-sample APC contrast rows:\n"
        "  * HAP1 B2M/TAP1/ERAP1/CALR/CANX KOs (181k)  * IFNG/TNF/MAPP (55k)\n"
        "  * ERAP1/2 KO/KD/OE/inhib (16.5k)  * TAPBP/TAPBPR (17k)  * DM/DO (16k)\n"
        "Live Wave G Step-500 Biological Causality: 10/11 (G0-G2,G4) & 11/11 (G3)!",
        fc="#FFFFFF",
        ec=CRIMSON,
        title_bg=CRIMSON,
        fontsize=7.0,
    )

    # Arrows (routed strictly through gutters, zero box crossings!)
    _arrow(ax, 0.26, 0.76, 0.31, 0.78, color=INDIGO, lw=1.8)
    _arrow(ax, 0.26, 0.64, 0.31, 0.49, color=EMERALD, lw=1.8)
    _arrow(ax, 0.26, 0.34, 0.31, 0.70, color=TEAL, lw=1.3, rad=-0.10)
    _arrow(ax, 0.26, 0.29, 0.31, 0.44, color=TEAL, lw=1.3)
    _arrow(ax, 0.26, 0.19, 0.31, 0.19, color=AMBER, lw=1.6)
    _arrow(
        ax,
        0.545,
        0.70,
        0.545,
        0.24,
        color=AMBER,
        lw=1.3,
        ls="--",
        rad=-0.16,
        label="Q1",
        label_offset=(0.036, 0.0),
    )
    _arrow(
        ax,
        0.545,
        0.79,
        0.625,
        0.78,
        color=INDIGO,
        lw=2.0,
        label="1 - g_open",
        label_offset=(0.0, 0.032),
    )
    _arrow(
        ax,
        0.545,
        0.49,
        0.625,
        0.63,
        color=EMERALD,
        lw=2.0,
        label="g_open",
        label_offset=(0.0, -0.032),
    )
    _arrow(ax, 0.802, 0.52, 0.802, 0.45, color=NAVY, lw=2.0)

    fig.tight_layout(pad=0.2)
    out = FIG_DIR / "fig3_antigen_processing.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_data_and_tools_audit() -> pathlib.Path:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # Panel A: Active v14 training streams & Tier-1 (1.5k) vs Tier-2 (6k @ bs=2048) epochs
    streams = [
        "Class I Elution MS (3.82M)",
        "Class II Elution MS (1.21M)",
        "Untyped MS (606k, NEW)",
        "Yeast Display (668k)",
        "Class II Qual Bind (462k)",
        "APC Contrasts (396k)",
        "Class I Quant Aff (172k)",
        "Bulk 4-Enzyme (160k)",
        "Class I T-Cell (122k)",
        "Quant MS Abund (123k)",
        "Class II Quant Aff (111k)",
        "RT + IM Physics (78k)",
        "Class II T-Cell (65k)",
        "Processing Q1 (51k)",
        "Stability t1/2+Tm (19k)",
    ]
    t1_ep = [
        0.11,
        0.27,
        0.10,
        0.32,
        0.17,
        0.23,
        0.98,
        0.29,
        0.44,
        0.78,
        1.79,
        2.50,
        0.60,
        0.91,
        3.17,
    ]
    t2_ep = [
        e * 8.0 for e in t1_ep
    ]  # 6,000 steps @ bs=2048 (8x draws of 1,500 @ bs=1024; small pools capped <=15-20x)
    t2_ep = [
        min(e, 15.0) if "T-Cell" in s else (min(e, 20.0) if "Stability" in s else e)
        for s, e in zip(streams, t2_ep)
    ]

    y = np.arange(len(streams))
    ax1.barh(
        y + 0.19,
        t2_ep,
        height=0.36,
        color=TEAL,
        alpha=0.88,
        label="Tier-2 Multi-Pass (6k @ bs=2048)",
    )
    ax1.barh(
        y - 0.19,
        t1_ep,
        height=0.36,
        color=BLUE,
        alpha=0.92,
        label="Wave G Tier-1 Screen (1.5k @ bs=1024)",
    )
    ax1.axvline(
        1.0, color=CRIMSON, linestyle="--", linewidth=1.2, label="1.0 Full Pass (100% unique rows)"
    )
    ax1.set_xscale("log")
    ax1.set_xlim(0.05, 35)
    ax1.set_yticks(y)
    ax1.set_yticklabels(streams, fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Cyclic Without-Replacement Epochs (log scale)", fontsize=8.4, fontweight="bold")
    ax1.set_title(
        "A. Hitlist v14 Stream Coverage (8.20M Train Rows)",
        fontsize=9.4,
        fontweight="bold",
        color=NAVY,
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.0, framealpha=0.92)

    # Panel B: External Tool Training-Set Coverage Scorecard
    tools = [
        "NetMHCpan 4.1/4.2\n(BA + EL + XSp)",
        "MHCflurry 2.0/2.5\n(BA + AP/MS)",
        "NetMHCIIpan 4.0/4.3\n(BA + EL + HT-Qual)",
        "DeepTAP\n(TAP class + IC50)",
        "Pepsickle\n(20S/i20S + Flanks)",
        "ERAMer\n(In-vitro ERAP1/2)",
    ]
    scores = [98, 98, 97, 100, 82, 35]
    colors = [EMERALD, EMERALD, EMERALD, EMERALD, BLUE, AMBER]
    notes = [
        "YES (Kim14+IEDB+3.8M MS)",
        "YES (Kim14+Sarkizova+MS)",
        "YES (48k mixed+1.2M MS+447k HT)",
        "YES (DeepTAP 707 + Peters 504)",
        "SUPERSEDED (2023-25 20S + 3.8M)",
        "PARTIAL (16.5k KO/OE; no invitro lib)",
    ]
    yt = np.arange(len(tools))
    bars = ax2.barh(
        yt, scores, height=0.55, color=colors, alpha=0.88, edgecolor="#1E293B", linewidth=0.6
    )
    ax2.set_xlim(0, 105)
    ax2.set_yticks(yt)
    ax2.set_yticklabels(tools, fontsize=7.7, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel(
        "Estimated Training-Set Coverage in Hitlist v14 (%)", fontsize=8.4, fontweight="bold"
    )
    ax2.set_title(
        "B. External Tool Training Data Coverage Audit", fontsize=9.4, fontweight="bold", color=NAVY
    )
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    for b, note, sc in zip(bars, notes, scores):
        x_txt = 3.0 if sc > 55 else sc + 2.5
        col_txt = "#FFFFFF" if sc > 55 else "#0F172A"
        ax2.text(
            x_txt,
            b.get_y() + b.get_height() / 2,
            note,
            ha="left",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=col_txt,
        )

    fig.tight_layout(pad=0.6)
    out = FIG_DIR / "fig4_data_and_tools_audit.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


LATEX_SRC = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[margin=0.56in,top=0.58in,bottom=0.58in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage{fancyhdr}

\definecolor{Navy}{HTML}{1B365D}
\definecolor{Teal}{HTML}{0F766E}
\definecolor{Slate}{HTML}{334155}
\definecolor{Amber}{HTML}{B45309}
\definecolor{LightBg}{HTML}{F1F5F9}

\hypersetup{
  colorlinks=true,
  linkcolor=Navy,
  urlcolor=Teal,
  pdftitle={Presto V9 Architecture, Inputs, Outputs, and Hitlist v14 Data Audit},
  pdfauthor={Presto Team}
}

\titleformat{\section}{\large\bfseries\sffamily\color{Navy}}{\thesection.}{0.5em}{}[\vspace{-0.4em}\color{Navy}\rule{\linewidth}{0.6pt}]
\titleformat{\subsection}{\normalsize\bfseries\sffamily\color{Teal}}{\thesubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{7pt}{3.5pt}
\titlespacing*{\subsection}{0pt}{5pt}{2pt}

\pagestyle{fancy}
\fancyhf{}
\lhead{\footnotesize\sffamily\color{Slate} Presto V9 Technical Architecture \& Hitlist v14 Data
Audit}
\rhead{\footnotesize\sffamily\color{Slate} 2026-12-25 \quad|\quad Pure Wet-Lab \quad|\quad
\texttt{TEST} Sealed}
\cfoot{\footnotesize\sffamily\color{Slate} Page \thepage}
\renewcommand{\headrulewidth}{0.4pt}

\setlength{\parskip}{2.5pt}
\setlength{\parindent}{0pt}
\setlist[itemize]{leftmargin=1.25em, itemsep=1.2pt, topsep=1.5pt}
\setlist[enumerate]{leftmargin=1.4em, itemsep=1.2pt, topsep=1.5pt}
\emergencystretch=1.8em

\begin{document}

% Header banner
\noindent\colorbox{Navy}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{%
\vspace{6pt}\hspace{6pt}\begin{minipage}{\dimexpr\linewidth-16pt\relax}
{\LARGE\bfseries\sffamily\color{white} Presto V9: Inputs, Outputs, Causal DAG \& Frontier
Binding Architectures}\\[4pt]
{\normalsize\sffamily\color{LightBg} Deep Dive on pMHC Binding Interfaces
(\texttt{G0}--\texttt{G4}), Dual-Pathway Antigen Processing, and Hitlist v14 Data / External
Tool Audit}\\[4pt]
{\footnotesize\sffamily\color{LightBg} Date: 2026-12-25 \quad|\quad Codebase: \texttt{presto}
(\texttt{feat/v9-generalizing-v13}) \quad|\quad Corpus: \texttt{2026-12-25\_presto-v14-unified}
(\texttt{hitlist==2.205.0}, \texttt{mhcseqs==2.63.0})}
\end{minipage}\vspace{6pt}}}

\vspace{4pt}
\noindent\textbf{Executive Summary.} Presto V9 is a single, end-to-end, \emph{zero-sidecar},
sequence-grounded causal latent DAG trained strictly on wet-lab immunology and proteomics
measurements (\texttt{test\_accessed = False}, zero \texttt{mhc\_class} input shortcuts, zero
\texttt{run\_id} tables). Every prediction flows through five biophysically factorized
stages---\textbf{Binding ($\mathcal{Q}_0$)}, \textbf{Antigen Processing ($\mathcal{Q}_1$)},
\textbf{Surface Presentation ($\mathcal{Q}_3$)}, \textbf{MHC-Free Mass-Spec Physics
($\mathcal{Q}_4$)}, and \textbf{Immune Recognition ($\mathcal{Q}_5$)}---emitting 34 calibrated
heteroscedastic readout heads $(\mu, \log\sigma^2)$. This technical brief documents: (1)~the
exact input/output contract, (2)~all five pMHC binding interfaces competing in Wave~G
(\texttt{G0}--\texttt{G4}), (3)~the dual cytosolic/endosomal antigen processing architecture
with sequence-derived openness routing, and (4)~a ground-truth audit of Hitlist \texttt{v14}
metadata fidelity and coverage of external tool training sets (\textsc{NetMHCpan},
\textsc{MHCflurry}, \textsc{NetMHCIIpan}, \textsc{DeepTAP}, \textsc{ERAMer}, and
\textsc{Pepsickle}).

% =====================================================================
\section{Input \& Output Contract and End-to-End Causal Wiring}

Figure~\ref{fig:dag} illustrates the complete input-to-output wiring of \texttt{PrestoV8}
(\texttt{models/presto\_v8.py}). Every molecular entity---peptides, flanking protein regions,
4-domain MHC chains, proteolytic enzymes, antigen-processing machinery (APM) genes, cytokines,
TCR $\alpha/\beta$, CD8/CD4 co-receptors, and NK receptors---is encoded directly from amino-acid
sequences with zero lookup IDs for alleles or studies.

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{presto_v9_arch_figs/fig1_causal_dag.pdf}
  \caption{\textbf{Presto V9 End-to-End Causal Latent DAG.} Molecular and assay inputs (left)
  flow strictly along biological causality (center) into 34 canonical heteroscedastic readout
  heads (right). Downstream recognition ($\mathcal{Q}_5$) receives \emph{detached} binding and
  processing scalars so noisy T-cell labels cannot corrupt biophysical pMHC binding or cleavage
  gradients.}
  \label{fig:dag}
\end{figure}

\subsection{Complete Input Specification}
\begin{itemize}
  \item \textbf{Peptide \& Protein Flank Windows:} Amino-acid sequence $p$ ($5$--$42$ aa), plus
  optional flanking sequences \texttt{source\_n} ($15$ aa upstream), \texttt{source\_c} ($15$ aa
  downstream), protein terminus booleans (\texttt{n\_terminus}, \texttt{c\_terminus}), and
  multi-junction candidate lists (\texttt{candidate\_junctions}) when a peptide maps to multiple
  source loci.
  \item \textbf{4-Domain MHC Ectodomain (Zero Class Labels):} Each allele in a mono- or
  polyallelic bag is represented by $(\texttt{groove1}, \texttt{groove2}, \texttt{stalk1},
  \texttt{stalk2})$ plus topology flag \texttt{grooves\_on\_same\_chain} (dropped at $p=0.15$
  during training so the model learns groove closure directly from sequence). \texttt{mhcseqs}
  aligns the groove onto the 87-residue IMGT \texttt{binding\_groove} grid (used by Stage~1
  binding) and a strictly disjoint 13-slot IMGT \texttt{TCR/KIR rim} grid (used by Stage~5
  recognition). Stalk domains ($\alpha_3/\beta_2\text{m}$ or $\alpha_2/\beta_2$) enter
  $z_{\text{mhc}}$ via zero-initialized residual projections for CD8/CD4 co-receptor docking.
  \item \textbf{Physiological \& APC Perturbation Context (\texttt{ZeroAtWT}):} Gene
  knockouts/knockdowns/overexpression (\texttt{components}), cytokine or small-molecule
  treatments (\texttt{interventions}), pathway annotations (\texttt{processing\_pathways}),
  protease identity (\texttt{enzyme}), delivery route (\texttt{endogenous} vs.\ \texttt{peptide}
  / \texttt{preformed\_pmhc}), \texttt{cell\_type}, and \texttt{species}. Critically,
  \texttt{ZeroAtWTContextModulator} guarantees $\Delta z_{\text{ctx}} \equiv \mathbf{0}$ at
  wild-type (WT), preventing spurious baseline shifts.
  \item \textbf{Physical Assay \& 10-Axis MS Instrument Metadata:} Equilibrium/kinetic binding
  assay axes (\texttt{preparation}, \texttt{mechanism}, \texttt{detector}: radiometric vs.\
  fluorescence vs.\ cellular; continuous temperature/pH/concentration), plus 10 categorical MS
  axes (\texttt{acquisition\_scheme}, \texttt{fragmentation\_mode}, \texttt{analyzer\_family},
  \texttt{labeling\_chemistry}, \texttt{alkylation\_state}, \texttt{ion\_mobility},
  \texttt{prep\_protocol}, \texttt{search\_mode}, \texttt{rescoring\_method},
  \texttt{id\_evidence}) and gas-phase precursor charge $z \in \{1..6\}$.
  \item \textbf{Immune Receptors:} Paired/unpaired TCR $\alpha/\beta$ sequences, species-matched
  CD8/CD4 co-receptor ectodomains, and NK receptors (\texttt{NKG2A\_CD94}, \texttt{NKG2C\_CD94},
  \texttt{KIR2DL2/3} + point mutants).
\end{itemize}

\subsection{Factorized Outputs \& Biophysical Coupling Equations}
All 34 canonical output heads share a universal heteroscedastic readout $(\mu, \log\sigma^2) =
\text{Readout}(z, e_{\text{out}}, e_{\text{mod}})$ trained with heteroscedastic Tobit censoring
(exact $=$, left-censored $\le$, right-censored $\ge$) and prior physical centering ($\log_{10}
K_d \approx 2.70 = 500\text{ nM}$, $\log_{10} t_{1/2} \approx 1.50 = 32\text{ min}$, $1/K_0
\approx 1.00$):
\begin{align}
  \log_{10} K_{d,\text{assay}} &= \log_{10} K_{d,\text{canon}}(z_{\text{bind}}) +
  \Delta_{\text{mhc}}(z_{\text{mhc}}, g_{\text{open}}) + \Delta_{\text{pep}}(z_{\text{bind}})
  \quad\text{(bounded Cheng--Prusoff offset)} \\
  \log_{10} t_{1/2} &= -\operatorname{softplus}(s_{\text{hl}})\!\left(\log_{10} K_d -
  \theta_{\text{hl}}(g_{\text{open}})\right) + 0.45\tanh\!\big(r_{\text{kin}}(z_{\text{bind}}) /
  0.45\big) \quad\text{(thermo-anchored)} \\
  \ell_{\text{pres}} &= -\operatorname{softplus}(s_{kd})\!\left(\log_{10} K_d -
  \theta_{kd}\right) + c_{\text{endog}}\,\operatorname{softplus}(a_{\text{proc}})\log\sigma(q_1)
  + c_{\text{endog}}\,\delta_{\text{WT}} + \delta_{\text{ctx}}(g_{\text{open}}) \\
  \ell_{\text{ms\_obs}} &= \ell_{\text{pres}} + \ell_{\text{ms\_det}}(z_{\text{ms}},
  e_{\text{ms\_assay}}, z_{\text{charge}}), \qquad \ell_{\text{bag}} =
  \operatorname{logmeanexp}_{m \in \text{MHC bag}}(\ell_{\text{ms\_obs}, m}) \\
  \ell_{\text{recog}} &= f_{\text{Q5}}\!\left(\operatorname{sg}(z_{\text{bind}}),
  z_{\text{mhc,rim}}, z_{\text{corec}}, z_{\text{TCR}}\right) -
  s_{\text{rec}}\!\left(\operatorname{sg}(\log_{10} K_d) - \theta_{\text{rec}}\right) +
  c_{\text{endog}}\,a_{\text{rec}}\log\sigma(\operatorname{sg}(q_1)).
\end{align}
Stage~4 additionally models paradigm-specific quantitative MS abundance
($\alpha_{\text{DDA/DIA/Targ}}\,\ell_{\text{pres}} + \mu_{\text{int}}(z_{\text{ms}})$),
within-run LC retention time, and physics-grounded TIMS ion mobility ($1/K_0$ from exact peptide
mass/$z$ + neural cross-section residual).

% =====================================================================
\section{Deep Dive: pMHC Binding Interaction Architectures (\texttt{G0}--\texttt{G4})}

A key structural audit of our baseline binding head (\texttt{G0}) identified six limitations:
(1)~a dead-code \texttt{p\_coords} bug leaving peptides blind to C-terminal distance $d_C =
L-1-i$ (critical for the Class~I P$\Omega$ F-pocket anchor), (2)~rigid pre-enumerated 9-mer
window slicing and hand-crafted Gaussian blurring before peptide--MHC attention, (3)~one-way
1-layer interaction with zero peptide$\to$MHC induced fit, (4)~no explicit 2D $(L \times 87)$
residue-to-pocket pair representation, (5)~mean-pooled flanking residues (PFRs) never attending
to MHC groove rims, and (6)~no global $(z_{\text{pep}}, z_{\text{mhc}})$ conditioning on local
tokens.

Wave~G runs a strict, apples-to-apples, 5-arm ablation (\texttt{G0}--\texttt{G4}) isolating each
frontier architectural principle (Figure~\ref{fig:pmhc} and Table~\ref{tab:pmhc}).

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{presto_v9_arch_figs/fig2_pmhc_interfaces.pdf}
  \caption{\textbf{Side-by-Side Architecture of the Five Wave G pMHC Binding Interfaces.} Moving
  left-to-right progresses from the current rigid sliding-window baseline (\texttt{G0}) through
  representation/PFR fixes (\texttt{G1}) and bidirectional induced fit (\texttt{G2}) to
  window-free co-evolving 2D Pairformers with exact differentiable Monotone Alignment DP
  (\texttt{G3}) or Sinkhorn optimal transport (\texttt{G4}).}
  \label{fig:pmhc}
\end{figure}

\subsection{Mathematical Comparison of the Five Interfaces}
\begin{itemize}
  \item \textbf{\texttt{G0} (\texttt{sliding\_softpocket}, 12.2M params --- Current Anchor):}
  Pre-enumerates contiguous candidate spans $(s, w)$ for each peptide, pools them into $M=9$
  core slots via anchor-pinned Gaussians (pinning P1--P4 and P7--P9 at $\sigma=0.25$, blurring
  central bulge P5--P6), computes low-rank soft-pocket bilinear contact energies against the 87
  static MHC groove tokens plus a direct raw-AA pocket bilinear bypass (preserving single-SNP
  sensitivity such as Class~II $\beta 57/\beta 82/\beta 86$), adds 1-way core$\to$groove
  cross-attention, and combines candidate pocket energies with a sequence-derived groove
  geometry prior $(\kappa_N, \kappa_C, w_0, \gamma_{\text{short}}, \gamma_{\text{long}})$ via
  occupancy-weighted Boltzmann free energy.
  \item \textbf{\texttt{G1} (\texttt{sliding\_softpocket\_fixed}, 13.9M params --- Pure
  Representation + PFR Upgrade):} Retains \texttt{G0}'s sliding register engine, but injects:
  (a)~openness-gated bounded dual-terminus features $(d_N, d_C, \mathbb{I}_{N}, \mathbb{I}_{C},
  \log L)$, (b)~shift-equivariant 1D RoPE peptide self-attention, (c)~global $(z_{\text{pep}},
  z_{\text{mhc}})$ AdaLN conditioning on both chains, (d)~5D canonical IMGT groove coordinates
  (\texttt{half\_idx}, \texttt{is\_helix}, $x_{\text{groove}}$, \texttt{is\_n\_rim},
  \texttt{is\_c\_rim}), and (e)~residue-level \texttt{PFRGrooveRimAttention} letting flanking
  residues directly attend to MHC groove rims (gated to exact $0$ when overhang $=0$).
  \item \textbf{\texttt{G2} (Design B, \texttt{sliding\_bidirectional}, 19.3M params ---
  Induced-Fit Sliding Head):} Adds two rounds of \texttt{BidirectionalInducedFitBlock} on top of
  \texttt{G1} before window scoring: peptide$\to$MHC and MHC$\to$peptide cross-attention update
  all 87 MHC groove tokens per (peptide, MHC) pair, accompanied by 4-role \{\texttt{N\_PFR},
  \texttt{Core}, \texttt{Bulge}, \texttt{C\_PFR}\} occupancy feedback into the groove.
  Soft-pocket and cross-attention K/V projections are chunked over unique groove sources per
  candidate block (\texttt{torch.unique}) so large polyallelic batches stay under 48~GB VRAM
  with exact FP32 parity.
  \item \textbf{\texttt{G3} (Design A, \texttt{pairformer\_monotone\_dp}, 18.2M params ---
  Recommended Frontier):} Eliminates pre-enumerated 9-mer slicing and Gaussian blurring
  entirely. Maintains co-evolving single tracks $(h_p \in \mathbb{R}^{L\times d},\, h_m \in
  \mathbb{R}^{87\times d})$ alongside an explicit 2D residue--pocket pair tensor $Z \in
  \mathbb{R}^{L\times 87\times 32}$ initialized from raw-AA + contextual outer products and 2D
  coordinates. Three Pairformer layers alternate pair-biased bidirectional attention, peptide
  RoPE self-attention, outer-product pair updates, axial/diagonal 2D pocket-alignment
  convolutions, and 12-role feedback. Binding is decoded by an \textbf{exact log-space 13-state
  Forward--Backward Monotone Alignment DP}:
  \[
    \texttt{N\_PFR}^* \!\to\! \texttt{P1} \!\to\! \texttt{P2} \!\to\! \texttt{P3} \!\to\!
    \texttt{P4} \!\to\! \texttt{Bulge}_A^* \!\to\! \texttt{P5}\text{ (skip for 8-mer)} \!\to\!
    \texttt{Bulge}_B^* \!\to\! \texttt{P6} \!\to\! \texttt{P7} \!\to\! \texttt{P8} \!\to\!
    \texttt{P9} \!\to\! \texttt{C\_PFR}^*,
  \]
  whose per-residue emissions come from learned MHC contact vectors $\sum_j
  \operatorname{softmax}_j(Z_{ij}) Z_{ij}$ and whose transition penalties are predicted from the
  MHC groove alone (closed grooves penalize PFRs and favor bulges; open grooves allow free PFRs
  and penalize bulges). Emits length-invariant occupancy-weighted Boltzmann free energy, exact
  12-role per-residue marginals $\gamma(i, r)$, TCR-facing bulge routing (\texttt{P4--P8 +
  Bulge}), and $L\times 87$ contact logits for optional PDB $C_\beta$--$C_\beta < 8\text{\,\AA}$
  supervision.
  \item \textbf{\texttt{G4} (Design C, \texttt{pairformer\_sinkhorn}, 17.4M params ---
  Unconstrained Optimal Transport):} Uses the exact same 3-layer Pairformer $(h_p, h_m, Z)$
  stack as \texttt{G3}, replacing the 13-state monotone automaton with 5-iteration log-space
  Sinkhorn doubly-stochastic alignment over $L\times 87$. Tests whether unconstrained transport
  can match or exceed the monotone inductive bias under weak binary MS elution supervision.
\end{itemize}

\newpage
\begin{table}[h!]
\centering
\caption{\textbf{Wave G Architecture Matrix \& Live Step-500 Early Signal (Modal \texttt{H100!},
\texttt{bs=1024}, Pure Wet-Lab).} Final arm selection will be made at Step 1,500 with
per-example \texttt{val\_predictions.npz} and 4,000-resample paired bootstrap 95\% CIs.}
\label{tab:pmhc}
\footnotesize
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{@{}l l r c c r r r r r c@{}}
\toprule
\textbf{Arm} & \textbf{Interface} & \textbf{Params} & \textbf{2D Pair} & \textbf{Induced Fit} &
\textbf{Mean6} & \textbf{1:99 I/II} & \textbf{IC50 I/II} & \textbf{HL I} & \textbf{cHL2} &
\textbf{Caus.} \\
\midrule
\texttt{G0} & Anchor sliding soft-pocket & 12.2M & No & No & \textbf{79.7\%} & 76.9 /
\textbf{75.0\%} & \textbf{82.1} / \textbf{63.2\%} & 90.5\% & +0.632 & 10/11 \\
\texttt{G1} & Fixed sliding + RoPE/Dual/PFR & 13.9M & No & No & 73.4\% & 73.7 / 55.8\% & 77.5 /
61.8\% & 81.0\% & +0.605 & 10/11 \\
\texttt{G2} & Design B: Bidir induced-fit & 19.3M & No & Yes (2x) & 76.6\% & \textbf{80.1} /
67.3\% & 79.0 / 56.1\% & 86.2\% & +0.583 & 10/11 \\
\texttt{G3} & Design A: Pairformer + Mono-DP & 18.2M & $L\times 87$ & Yes (3x) & 69.4\% & 63.6 /
40.4\% & 74.9 / 56.6\% & 89.6\% & \textbf{+0.723} & \textbf{11/11} \\
\texttt{G4} & Design C: Pairformer + Sinkhorn & 17.4M & $L\times 87$ & Yes (3x) & 65.5\% & 41.0
/ 19.2\% & 77.5 / 54.4\% & \textbf{110.9\%} & +0.409 & 10/11 \\
\bottomrule
\end{tabular}
\end{table}

% =====================================================================
\section{Deep Dive: Dual-Pathway Antigen Processing Architecture}

Antigen processing is fundamentally different between closed-groove MHC-I (cytosolic
20S/immuno-proteasome C-terminal cleavage $\to$ TAP1/TAP2 ER translocation $\to$ ERAP1/ERAP2
N-terminal trimming $\to$ tapasin/TAPBPR/B2M peptide loading) and open-groove MHC-II
(endolysosomal cathepsin B/D/E/L/S/V and legumain proteolysis $\to$ CD74 invariant-chain removal
$\to$ acidic HLA-DM/HLA-DO editing). Presto models both pathways cleanly \textbf{without ever
reading an \texttt{mhc\_class} label} (Figure~\ref{fig:proc}).

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{presto_v9_arch_figs/fig3_antigen_processing.pdf}
  \caption{\textbf{Dual-Pathway Antigen Processing \& Zero-Class-Label Openness Routing.} Local
  flank-window 1D-CNNs feed parallel cytosolic and endosomal branches plus explicit
  N-/C-terminal cleavage heads; sequence-derived groove openness
  (\texttt{\_hard\_deadzone\_open\_gate}) cleanly separates closed MHC-I vs.\ open MHC-II
  machinery without class strings.}
  \label{fig:proc}
\end{figure}

\subsection{Key Architectural Mechanisms}
\begin{enumerate}
  \item \textbf{Multi-Junction Flank 1D-CNN \& Split N/C Boundary Heads
  (\texttt{\_encode\_processing\_junctions}):} Concatenates $[\text{N-flank}_{15} \mid
  \text{peptide}_L \mid \text{C-flank}_{15}]$ into a 2-layer 1D-CNN ($k=5,3$, $d=64$) and
  extracts four localized signatures: N-terminal cut junction $h_N$, C-terminal cut junction
  $h_C$, internal-cleavage max-pool (destroying peptides with internal cut sites), and peptide
  mean-pool, plus protein terminus flags. Parallel \texttt{proc\_n\_boundary\_proj} and
  \texttt{proc\_c\_boundary\_proj} readouts isolate ERAP N-trimming vs.\ proteasome C-cleavage
  (\textsc{Pepsickle}/\textsc{ERAMer} parity). When a peptide maps to multiple proteome loci,
  MIL attention pools over candidate junctions.
  \item \textbf{Sequence-Grounded Enzyme \& Perturbation Conditioning:} Every protease
  (\texttt{c20S}, \texttt{i20S}, \texttt{TAP}, \texttt{ERAP1}, \texttt{Cat B/D/E/G/K/L/S/V},
  \texttt{LGMN}, plus bulk \texttt{Trypsin/Chymotrypsin/LysC/GluC}) and every perturbed APM gene
  (\texttt{B2M}, \texttt{TAP1/2}, \texttt{ERAP1/2}, \texttt{TAPBP}, \texttt{TAPBPR},
  \texttt{CALR}, \texttt{CANX}, \texttt{HLA-DM}, \texttt{HLA-DO}, \texttt{CD74}) is encoded via
  \texttt{ProteinPoolCNN} from its real protein sequence, enabling zero-shot generalization to
  unseen enzymes, orthologs, and knockouts.
  \item \textbf{Hard-Deadzone Openness Gating (Wave F Forensic Fix):} Wave~F revealed that a
  standard sigmoid gate left tiny $\sim 0.001$ tails on closed MHC-I grooves, which
  scale-invariant Adam amplified to leak \texttt{B2M} KO onto Class~II
  ($\Delta\text{Pres}_{\text{II}} = -1.85$ to $-2.96$, failing \texttt{ko\_cls2\_b2m\_spared} on
  5/5 arms). Presto now applies a piecewise-linear deadzone gate:
  \[
    g_{\text{open}} = \operatorname{clip}\!\left(\frac{\text{open\_prob} - 0.15}{0.70},\, 0,\,
    1\right),
  \]
  guaranteeing \emph{exact} $0.0$ gradient flow into endosomal/open modulators on closed MHC-I
  grooves ($\text{open} \le 0.15$) and \emph{exact} $1.0$ routing on open MHC-II grooves
  ($\text{open} \ge 0.85$). Live Wave~G results confirm \texttt{ko\_cls2\_b2m\_spared} now
  passes across all 5 arms ($-0.16$ on \texttt{G0} vs.\ $-3.88$ Class~I collapse), lifting
  biological causality to \textbf{10/11--11/11}.
  \item \textbf{Exogenous Delivery Isolation \& Flank-Missingness Hygiene:} For cell-free
  binding, yeast display, or peptide-pulsed T-cell assays (\texttt{delivery} $\in
  \{\text{peptide}, \text{preformed\_pmhc}\}$), $c_{\text{endog}} = 0$ mathematically seals
  processing and WT loading residuals from leaking into presentation. During training, 25\%
  matched flank dropout (\texttt{flank\_dropout\_p=0.25}) prevents flank-presence shortcuts
  (passing \texttt{flank\_missingness\_no\_shortcut} with shift $= 0.128 < 0.25$).
\end{enumerate}

% =====================================================================
\section{Hitlist v14 Data \& Metadata Audit and External Tool Coverage}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{presto_v9_arch_figs/fig4_data_and_tools_audit.pdf}
  \caption{\textbf{Hitlist v14 Corpus Coverage \& External Tool Audit.} \textbf{A:} Cyclic
  without-replacement epochs across all active training streams comparing the 1,500-step Wave~G
  Tier-1 screen ($\sim 24\%$ unique rows visited) vs.\ a 6,000-step Tier-2 multi-pass run at
  \texttt{bs=2048}. \textbf{B:} Verified training-set inclusion across six external immunology
  predictors.}
  \label{fig:audit}
\end{figure}

\subsection{Are We Loading All Hitlist v14 Data and Metadata Correctly?}
\textbf{What is verified solid (100\% shard accounting active in Wave~G):}
\begin{itemize}
  \item All 21 Parquet shards in \texttt{2026-12-25\_presto-v14-unified} ($\sim 8.20\text{M}$
  trainable wet-lab rows; zero dropped shards, including all 605,982 newly wired
  \texttt{untyped\_elution\_ms} rows) load through unified cyclic without-replacement decks with
  exogenous stratification ($\tau = 0.70$).
  \item Core metadata is faithfully populated at training time: 100\% 4-domain MHC grooves +
  runtime-attached stalks (\texttt{\_enrich\_mhc\_4d}), 94--99.6\% N/C protein flanks on elution
  and APC shards, 9/10 MS instrument axes on Class~I/II MS and Wave~11 shards, physical binding
  detectors (\texttt{radioactivity} vs.\ \texttt{fluorescence}) on affinity shards, and rich
  gene/cytokine KO/OE annotations on all 395,566 APC contrast rows.
\end{itemize}

\textbf{Five honest remaining data/metadata gaps uncovered by our audit (queued for immediate
PRs):}
\begin{enumerate}
  \item \textbf{Pre-fix Wave~11 shard caps still baked into \texttt{v14}:} Although Wave~1 PR
  \texttt{\#225} removed the 20k/30k caps in \texttt{build\_wave11\_dia\_dda\_intensity.py}, the
  \texttt{v14} files on disk still hold the pre-fix builds ($145\text{k}$ of $1.93\text{M}$
  intensity obs, $98.6\text{k}$ of $583\text{k}$ RT, $20.8\text{k}$ of $99\text{k}$ IM).
  Rebuilding unlocks $+1.78\text{M}$ intensity, $+484\text{k}$ RT, and $+79\text{k}$ IM rows.
  \item \textbf{Bulk 4-enzyme proteomics cap:} \texttt{bulk\_proteomics.parquet} has
  $2.27\text{M}$ rows in raw Hitlist, currently capped at $160\text{k}$ ($20\text{k}$ pos +
  $20\text{k}$ neg per enzyme).
  \item \textbf{Cell-line RNA expression (\texttt{line\_expression.parquet}, $6.16\text{M}$
  rows) not yet wired:} Available in Hitlist \texttt{v13+} for source-protein abundance priors,
  but not yet consumed by Presto's presentation stage.
  \item \textbf{Sparse \texttt{ms\_assay} on APC contrasts \& sparse \texttt{tcell\_assay}
  covariates:} \texttt{quantitative\_apc\_contrasts\_v2.parquet} currently carries $0/500$
  non-unknown MS instrument axes, and T-cell shards carry sparse assay/delivery/cell-type
  metadata (tracked upstream in \texttt{pirl-unc/hitlist\#1722}--\texttt{\#1725}).
  \item \textbf{Missing dedicated in-vitro ERAP1/2 library:}
  \texttt{maben\_2021\_erap1\_kinetics} has only 3 unique substrates ($108$ raw timepoints);
  direct ERAP1/2 peptide-library trimming data (e.g.\ \textsc{ERAMer}'s training set) is not yet
  in Hitlist.
\end{enumerate}

\subsection{External Tool Training-Set Coverage Audit}
Table~\ref{tab:tools} summarizes the exact verification of six widely used immunology predictors
against \texttt{2026-12-25\_presto-v14-unified} (note: peptides overlapping Presto's 15
validation panels or sealed canonical \texttt{TEST} split are strictly embargoed from training).

\begin{table}[htbp]
\centering
\caption{\textbf{Exact Audit of External Tool Training Datasets Included in Hitlist v14 / Presto
Training.}}
\label{tab:tools}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabularx}{\linewidth}{@{}l c X@{}}
\toprule
\textbf{External Tool} & \textbf{Included?} & \textbf{Verified Datasets \& Row Counts in
\texttt{2026-12-25\_presto-v14-unified}} \\
\midrule
\textbf{NetMHCpan 4.1 / 4.2} & \textbf{YES} & Kim 2014 + IEDB Class~I BA ($172\text{k}$ quant +
$69\text{k}$ qual, after $56\text{k}$ Kim/IEDB dedup \& embargo), $3.82\text{M}$
mono-/polyallelic Class~I MS elution (IEDB + Sarkizova + Abelin + SysteMHC + non-human
BoLA/SLA/Mamu/H-2), plus $606\text{k}$ untyped MS. \\
\textbf{MHCflurry 2.0 / 2.5} & \textbf{YES} & Same Kim 2014 + IEDB Class~I BA corpus + Sarkizova
2020 / Abelin 2017 / multiallelic MS with 94--99\% N/C flanks for endogenous antigen processing
(AP). \\
\textbf{NetMHCIIpan 4.0 / 4.3} & \textbf{YES} & Includes
\texttt{netmhciipan43\_ba\_mixed\_affinity} ($47.9\text{k}$) + IEDB Class~II BA ($111\text{k}$
quant total), $462\text{k}$ high-throughput multiplexed qualitative binding, $1.21\text{M}$
Class~II MS elution (DR/DQ/DP + H-2-I + BoLA-DRB3), plus $668\text{k}$ continuous yeast-display
curves (Rappazzo/Huisman). \\
\textbf{DeepTAP} & \textbf{YES} & Both \texttt{deeptap\_2023\_tap\_classification} ($707$ rows:
$530$ train / $185$ val) and \texttt{peters\_2003\_tap\_affinity} ($504$ rows: $368$ train /
$139$ val, continuous TAP $\text{IC}_{50}$) are ingested directly into
\texttt{wave10\_q1\_processing\_full.parquet}. \\
\textbf{Pepsickle} & \textbf{Superseded} & Legacy curated Pepsickle in-vitro table
(Toes/Emmerich/Tenzer) is not ingested by name, but is \emph{superseded} by much larger
2023--2025 20S/i20S in-vitro digests (\texttt{soh2024} $27.7\text{k}$ unique pos+neg +
continuous yield, \texttt{invitrospi} $10.0\text{k}$, \texttt{zittlau} $834$), $38\text{k}$
cellular proteasome MAPP/epoxomicin contrasts, and $3.82\text{M}$ flanked Class~I MS ligands
($>12\times$ Pepsickle's in-vivo set). \\
\textbf{ERAMer} & \textbf{PARTIAL} & \textbf{Gap:} No large in-vitro synthetic ERAP1/2
peptide-library dataset (\texttt{maben\_2021} has only 3 unique substrates). Current ERAP1/2
supervision comes from $\sim 16.5\text{k}$ cellular ERAP1/ERAP2 KO/KD/OE/inhibitor
immunopeptidomics contrast rows across 6 studies (\texttt{a375\_2025}, \texttt{chen\_2020},
\texttt{sanz\_bravo\_2018b}, \texttt{temponeras\_2022}, \texttt{tsao\_2024},
\texttt{shapiro\_2025\_hap1}). \\
\bottomrule
\end{tabularx}
\end{table}

% =====================================================================
\section{Tier-2+ Performance \& Data Roadmap (Parallel PR Queue)}

While Wave~G completes its 1,500-step Tier-1 screen on Modal \texttt{H100!}, six zero-risk PRs
can land immediately to unlock $2$--$3\times$ H100 throughput and close the data gaps above
before launching Tier-2 multi-pass validation ($4{,}000$--$6{,}000$ steps at \texttt{bs=2048}):
\begin{enumerate}
  \item \textbf{Hard-Decoy Mining Cadence \& Pool Cap (PR-T2.1):} Currently
  \texttt{select\_hard\_decoys} runs on \emph{every step} after Step~600, adding $+2.1\text{
  s/st}$ on \texttt{G0} and $+7.9\text{ s/st}$ on \texttt{G3}. Adding
  \texttt{--hard-decoy-every-k-steps 4} (or scoring a capped $4\times$ candidate pool with
  periodic refresh) reclaims $35$--$50\%$ of post-600 wall time.
  \item \textbf{Verified \texttt{torch.compile} Smoke \& H100 Benchmark (PR-T2.2):} Enable
  \texttt{--use-torch-compile} with dynamic-shape guards on the winning Wave~G head (expected
  $1.4$--$2.0\times$ H100 \texttt{bf16} TensorCore gain) plus checkpoint \texttt{\_orig\_mod.}
  parity tests.
  \item \textbf{\texttt{bs=2048} Full-H100 Packing + AIMD Polish (PR-T2.3):} Scale the Tier-2
  launcher to \texttt{bs=2048} ($\sim 68$--$75\text{ GB}$ VRAM in 1 micro-batch on
  \texttt{G0}/\texttt{G3}) with \texttt{target\_low=0.78} and updated step-0 epoch verification.
  \item \textbf{Uncapped Wave~11 Rebuild + \texttt{bulk\_proteomics} Uncap (PR-T2.4):} Rebuild
  \texttt{v14}/\texttt{v15} Wave~11 shards with the cap-free builder ($+1.78\text{M}$ intensity,
  $+484\text{k}$ RT, $+79\text{k}$ IM) and raise the \texttt{bulk\_proteomics}
  $20\text{k}$/enzyme build cap.
  \item \textbf{Backfill \texttt{ms\_assay} on APC Contrasts \& Ingest In-Vitro ERAP1/2 + Legacy
  Pepsickle Benchmarks (PR-T2.5 / Hitlist Issue):} Propagate 10-axis MS instrument metadata onto
  \texttt{quantitative\_apc\_contrasts\_v2}, file a concise upstream Hitlist issue for
  \textsc{ERAMer} in-vitro ERAP1/2 trimming + \textsc{Pepsickle} in-vitro 20S cleavage +
  \texttt{line\_expression} wiring.
  \item \textbf{Wave~G Closeout Pipeline Script (PR-T2.6):} Prepare
  \texttt{closeout\_wave\_g.py} so the moment \texttt{G0}--\texttt{G4} finish Step~1,500, we
  immediately dump per-example \texttt{val\_predictions.npz}, PDB/VAL register accuracy, and
  4,000-resample paired bootstrap 95\% CIs in \%~SoTA.
\end{enumerate}

\end{document}
"""


def main() -> None:
    f1 = make_fig1_causal_dag()
    f2 = make_fig2_pmhc_interfaces()
    f3 = make_fig3_antigen_processing()
    f4 = make_fig4_data_and_tools_audit()
    print(f"Generated figures: {f1}, {f2}, {f3}, {f4}")

    tex_path = OUT_DIR / "presto_v9_architecture_inputs_outputs_and_data_audit_2026-12-25.tex"
    tex_path.write_text(LATEX_SRC, encoding="utf-8")
    for _ in range(2):
        res = subprocess.run(
            [
                "/Library/TeX/texbin/pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                tex_path.name,
            ],
            cwd=OUT_DIR,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(res.stdout[-3000:])
            print(res.stderr[-1500:])
            raise SystemExit(res.returncode)
    pdf_path = tex_path.with_suffix(".pdf")
    print(f"Compiled PDF successfully: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
