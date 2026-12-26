"""Pan-class 202-slot IMGT structural groove coordinate mapping and direct pocket interaction.

Uses `mhcseqs >= 2.26.0` (`IMGT_PAN_CLASS_GROOVE_SLOTS`, 100 HALF1 + 102 HALF2 = 202 slots;
`IMGT_PAN_CLASS_POCKET_SLOTS`, exact 3D-verified 46-slot NetMHCpan-34 ∪ NetMHCIIpan-34 union;
`IMGT_PAN_CLASS_NETMHCPAN_SLOTS`, 34 Class I contacts; `IMGT_PAN_CLASS_NETMHCIIPAN_SLOTS`,
34 Class II contacts; and order-preserving pan-class alignments) to:
  1. Map every residue of `(groove1, groove2, mhc_class)` onto its exact 3D-homologous IMGT
     slot (`0..201`, `202` overflow), eliminating indel frame shifts across HLA-A/B/C/E/F/G,
     HLA-DR/DP/DQ (e.g., `DQA1*05:01`'s `55->61` helix deletion), and non-human MHC.
  2. Provide `IMGTPocketCrossInteraction`, combining:
     (a) Unblurred 9-pocket x 202-IMGT-slot structural cross-attention initialized with a
         class-specific `+2.5` 3D contact prior over the exact NetMHCpan-34 (Class I) and
         NetMHCIIpan-34 (Class II) peptide-contacting IMGT G-DOMAIN slots,
     (b) A direct, softmax-free unblurred `[pep_9_aa, pocket_46_aa, cls_oh]` MLP bypass that
         directly resolves subtle 2-3 residue pocket polymorphisms (`DRB1*04:01 / *04:04 / *04:05`)
         without Transformer self-attention blur across 90+ conserved scaffolding residues, and
     (c) Zero-init final linear projections: exact `0.0` step-0 warm-start perturbation with
         full `O(1)` step-1 gradients.
  3. Provide `DirectPocketBilinearHead`: an unblurred `9 × 46` IMGT bilinear contact-energy +
     PFR scalar head added directly to per-register affinity scores before register pooling.
"""

from __future__ import annotations

from functools import lru_cache
import logging
import math
from typing import Any, Callable, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

_LOGGER = logging.getLogger(__name__)
_WARNED_FALLBACK = False
_WARNED_POCKET_FALLBACK = False

IMGT_PAN_CLASS_NUM_SLOTS = 202
IMGT_OVERFLOW_SLOT = 202
IMGT_VOCAB_SIZE = 203  # 0..201 canonical pan-class IMGT slots + 202 overflow/overhang

_AA20 = "ACDEFGHIKLMNPQRSTVWY"
_AA_TO_ID: dict[str, int] = {aa: idx for idx, aa in enumerate(_AA20)}
_GAP_ID = 20
_UNK_ID = 21
IMGT_AA_VOCAB_SIZE = 22  # 20 canonical AAs + '-' gap (20) + 'X'/unknown (21)

POCKET_SLOT_SCHEME_UNION46 = "mhcseqs_union46"
POCKET_SLOT_SCHEME_UNION58 = "mhcseqs_union58"
POCKET_SLOT_SCHEME_GROOVE91 = "mhcseqs_groove91"
POCKET_SLOT_SCHEME_LEGACY58 = "legacy58"
VALID_POCKET_SLOT_SCHEMES = (
    POCKET_SLOT_SCHEME_UNION46,
    POCKET_SLOT_SCHEME_UNION58,
    POCKET_SLOT_SCHEME_GROOVE91,
    POCKET_SLOT_SCHEME_LEGACY58,
)
CANONICAL_MHCSEQS_GRID_MODES: tuple[str, ...] = (
    "pocket",
    "groove_core",
    "binding_groove",
    "groove_surface",
    "groove",
)
VALID_V8_IMGT_GRID_MODES = (
    # Canonical mhcseqs >= 2.62 tier names (preferred — version-stable nomenclature!)
    *CANONICAL_MHCSEQS_GRID_MODES,
    # Backward-compatible legacy count-suffixed aliases & frozen 2.58/2.61 checkpoints
    "imgt_pocket46",
    "imgt_core72",
    "imgt_groove87",
    "imgt_surface100",
    "imgt_full201",
    "imgt_core61",
    "imgt_groove85",
    "imgt_surface98",
    "imgt_full197",
    "imgt_binding97",
    "imgt_full193",
)

# Verified static fallback of mhcseqs >= 2.62 groove_surface \ binding_groove (exact 13
# upward/outward TCR CDR1/2 & KIR/Bw4-contacting α1/α2/β1 helix rim slots).
_FALLBACK_TCR_KIR_RIM_13_SLOTS: tuple[tuple[str, str], ...] = (
    ("HALF1", "65"),
    ("HALF1", "71"),
    ("HALF1", "72"),
    ("HALF1", "79"),
    ("HALF1", "82"),
    ("HALF1", "83"),
    ("HALF2", "60"),
    ("HALF2", "61"),
    ("HALF2", "62"),
    ("HALF2", "65"),
    ("HALF2", "68"),
    ("HALF2", "71"),
    ("HALF2", "79"),
)

# Exact frozen slot deltas for backward-compatible loading of 2.58.1 & 2.61.0 checkpoints
# under mhcseqs >= 2.62.0 / 2.63.0 (whose native tiers are 46 / 72 / 87 / 100 / 201).
_LEGACY_193_DROP_FROM_201: frozenset[tuple[str, str]] = frozenset(
    (
        ("HALF1", "7B"),
        ("HALF1", "7C"),
        ("HALF1", "54B"),
        ("HALF1", "54C"),
        ("HALF2", "13A"),
        ("HALF2", "13B"),
        ("HALF2", "13C"),
        ("HALF2", "61C"),
    )
)
_LEGACY_261_CORE61_DROP: frozenset[tuple[str, str]] = frozenset(
    (
        ("HALF1", "7B"),
        ("HALF1", "7C"),
        ("HALF1", "51A"),
        ("HALF1", "51B"),
        ("HALF1", "51C"),
        ("HALF1", "51D"),
        ("HALF1", "51E"),
        ("HALF1", "54B"),
        ("HALF1", "54C"),
        ("HALF2", "61C"),
        ("HALF2", "65A"),
    )
)
_LEGACY_261_51DE_DROP: frozenset[tuple[str, str]] = frozenset(
    (
        ("HALF1", "51D"),
        ("HALF1", "51E"),
    )
)
_LEGACY_261_FULL197_DROP: frozenset[tuple[str, str]] = frozenset(
    (
        ("HALF1", "51D"),
        ("HALF1", "51E"),
        ("HALF2", "13B"),
        ("HALF2", "13C"),
    )
)

# Exact frozen 202-slot legacy pan-class IMGT coordinate table (mhcseqs <= 2.57.0).
# Preserved explicitly so existing 202-slot Presto V4 checkpoints (A1/B1/B2/B3/B4) remain
# 100% bit-compatible after upgrading mhcseqs >= 2.58.0 (whose native frame tightened to 193).
_LEGACY_202_HALF1_SLOTS: tuple[str, ...] = (
    "1.2",
    "1.1",
    *(str(i) for i in range(1, 8)),
    "7A",
    *(str(i) for i in range(8, 20)),
    "19A",
    "19B",
    "19C",
    *(str(i) for i in range(20, 55)),
    "54A",
    "54B",
    "54C",
    *(str(i) for i in range(55, 91)),
    "92A",
)
_LEGACY_202_HALF2_SLOTS: tuple[str, ...] = (
    *(str(i) for i in range(1, 14)),
    "13A",
    "13B",
    "13C",
    *(str(i) for i in range(14, 41)),
    "40A",
    "40B",
    "40C",
    *(str(i) for i in range(41, 62)),
    "61A",
    "61B",
    "61C",
    *(str(i) for i in range(62, 73)),
    "72A",
    *(str(i) for i in range(73, 93)),
)
_LEGACY_202_PAN_CLASS_SLOTS: tuple[tuple[str, str], ...] = tuple(
    ("HALF1", s) for s in _LEGACY_202_HALF1_SLOTS
) + tuple(("HALF2", s) for s in _LEGACY_202_HALF2_SLOTS)
_LEGACY_202_SLOT_TO_IDX: dict[tuple[str, str], int] = {
    slot: idx for idx, slot in enumerate(_LEGACY_202_PAN_CLASS_SLOTS)
}

# Verified static mirror of mhcseqs >= 2.58.0 IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS (97 slots).
_FALLBACK_BINDING_GROOVE_97_SLOTS: tuple[tuple[str, str], ...] = tuple(
    ("HALF1", pos)
    for pos in (
        "5",
        "7",
        "7A",
        "9",
        "11",
        "16",
        "19",
        "21",
        "22",
        "24",
        "26",
        "28",
        "33",
        "35",
        "43",
        "45",
        "47",
        "51A",
        "51B",
        "51C",
        "51D",
        "51E",
        "54",
        "54A",
        "55",
        "56",
        "57",
        "58",
        "59",
        "60",
        "61",
        "62",
        "63",
        "65",
        "66",
        "67",
        "69",
        "70",
        "71",
        "72",
        "73",
        "74",
        "76",
        "77",
        "79",
        "80",
        "81",
        "82",
        "83",
        "84",
    )
) + tuple(
    ("HALF2", pos)
    for pos in (
        "1",
        "5",
        "7",
        "9",
        "11",
        "12",
        "22",
        "24",
        "26",
        "28",
        "33",
        "34",
        "35",
        "45",
        "47",
        "54",
        "55",
        "56",
        "57",
        "58",
        "59",
        "60",
        "61",
        "61A",
        "61B",
        "62",
        "63",
        "65",
        "65A",
        "66",
        "67",
        "68",
        "69",
        "70",
        "71",
        "72A",
        "73",
        "74",
        "76",
        "77",
        "79",
        "80",
        "81",
        "82",
        "83",
        "84",
        "85",
    )
)

# 5 extra Class I positions used by MHCflurry 2.5.38 (mature 16, 19, 21, 47, 91) beyond
# NetMHCpan-34; disambiguates 150 HLA-A/B/C NetMHCpan-34 equivalence classes.
_MHCFLURRY_EXTRA_CLASS_I_5_SLOTS: tuple[tuple[str, str], ...] = (
    ("HALF1", "16"),
    ("HALF1", "19"),
    ("HALF1", "21"),
    ("HALF1", "47"),
    ("HALF2", "1"),
)

# 7 highest-polymorphism Class II groove/pocket-rim IMGT positions outside union46
# (verified via `mhcseqs.imgt._domain_reference_spec` on DRA/DRB1:
#  HALF1:54 = DRA mature α50 [P1 flank], HALF2:4 = DRB1 mature β8,
#  HALF2:33 = DRB1 mature β37 [5-way polymorphic P9 pocket floor],
#  HALF2:34 = DRB1 mature β38 [3-way polymorphic P9 pocket floor],
#  HALF2:56 = DRB1 mature β58 [adjacent to mature β57 = HALF2:55, already in union46],
#  HALF2:57 = DRB1 mature β59, HALF2:82 = DRB1 mature β87
#  (adjacent to β86; mature β82 = HALF2:77 is already in union46)).
_POLYMORPHIC_EXTRA_CLASS_II_7_SLOTS: tuple[tuple[str, str], ...] = (
    ("HALF1", "54"),
    ("HALF2", "4"),
    ("HALF2", "33"),
    ("HALF2", "34"),
    ("HALF2", "56"),
    ("HALF2", "57"),
    ("HALF2", "82"),
)

# Static mirror of mhcseqs==2.17.0 verified 3D-aligned pocket contacts (used only if an older
# mhcseqs < 2.17.0 is installed; when mhcseqs >= 2.17.0 is present we import directly from it).
_FALLBACK_UNION_46_SLOTS: tuple[tuple[str, str], ...] = (
    ("HALF1", "7"),
    ("HALF1", "9"),
    ("HALF1", "24"),
    ("HALF1", "26"),
    ("HALF1", "33"),
    ("HALF1", "45"),
    ("HALF1", "56"),
    ("HALF1", "59"),
    ("HALF1", "61"),
    ("HALF1", "62"),
    ("HALF1", "63"),
    ("HALF1", "66"),
    ("HALF1", "67"),
    ("HALF1", "69"),
    ("HALF1", "70"),
    ("HALF1", "73"),
    ("HALF1", "74"),
    ("HALF1", "76"),
    ("HALF1", "77"),
    ("HALF1", "80"),
    ("HALF1", "81"),
    ("HALF1", "84"),
    ("HALF2", "5"),
    ("HALF2", "7"),
    ("HALF2", "9"),
    ("HALF2", "22"),
    ("HALF2", "24"),
    ("HALF2", "26"),
    ("HALF2", "28"),
    ("HALF2", "45"),
    ("HALF2", "55"),
    ("HALF2", "59"),
    ("HALF2", "61A"),
    ("HALF2", "63"),
    ("HALF2", "66"),
    ("HALF2", "67"),
    ("HALF2", "69"),
    ("HALF2", "70"),
    ("HALF2", "72A"),
    ("HALF2", "73"),
    ("HALF2", "76"),
    ("HALF2", "77"),
    ("HALF2", "80"),
    ("HALF2", "81"),
    ("HALF2", "84"),
    ("HALF2", "85"),
)
_FALLBACK_CLASS_I_34_SLOTS: tuple[tuple[str, str], ...] = (
    ("HALF1", "7"),
    ("HALF1", "9"),
    ("HALF1", "24"),
    ("HALF1", "45"),
    ("HALF1", "59"),
    ("HALF1", "62"),
    ("HALF1", "63"),
    ("HALF1", "66"),
    ("HALF1", "67"),
    ("HALF1", "69"),
    ("HALF1", "70"),
    ("HALF1", "73"),
    ("HALF1", "74"),
    ("HALF1", "76"),
    ("HALF1", "77"),
    ("HALF1", "80"),
    ("HALF1", "81"),
    ("HALF1", "84"),
    ("HALF2", "5"),
    ("HALF2", "7"),
    ("HALF2", "9"),
    ("HALF2", "24"),
    ("HALF2", "26"),
    ("HALF2", "28"),
    ("HALF2", "55"),
    ("HALF2", "59"),
    ("HALF2", "61A"),
    ("HALF2", "63"),
    ("HALF2", "67"),
    ("HALF2", "69"),
    ("HALF2", "70"),
    ("HALF2", "73"),
    ("HALF2", "77"),
    ("HALF2", "81"),
)
_FALLBACK_CLASS_II_34_SLOTS: tuple[tuple[str, str], ...] = (
    ("HALF1", "7"),
    ("HALF1", "9"),
    ("HALF1", "24"),
    ("HALF1", "26"),
    ("HALF1", "33"),
    ("HALF1", "56"),
    ("HALF1", "61"),
    ("HALF1", "66"),
    ("HALF1", "67"),
    ("HALF1", "69"),
    ("HALF1", "73"),
    ("HALF1", "74"),
    ("HALF1", "76"),
    ("HALF1", "80"),
    ("HALF1", "81"),
    ("HALF2", "5"),
    ("HALF2", "7"),
    ("HALF2", "9"),
    ("HALF2", "22"),
    ("HALF2", "24"),
    ("HALF2", "26"),
    ("HALF2", "45"),
    ("HALF2", "55"),
    ("HALF2", "63"),
    ("HALF2", "66"),
    ("HALF2", "67"),
    ("HALF2", "70"),
    ("HALF2", "72A"),
    ("HALF2", "73"),
    ("HALF2", "76"),
    ("HALF2", "80"),
    ("HALF2", "81"),
    ("HALF2", "84"),
    ("HALF2", "85"),
)

# Legacy pre-#165 58-slot list retained strictly for loading historical v2.8 / v2.9 / v3.0
# checkpoints (`pocket_slot_scheme="legacy58"`). Never used for new models.
_LEGACY_58_CONTACT_SPECS: tuple[tuple[str, str], ...] = (
    *[
        ("HALF1", p)
        for p in (
            "5",
            "7",
            "9",
            "11",
            "22",
            "24",
            "31",
            "32",
            "43",
            "45",
            "52",
            "53",
            "55",
            "58",
            "59",
            "62",
            "63",
            "65",
            "66",
            "67",
            "68",
            "69",
            "70",
            "72",
            "73",
            "74",
            "76",
            "77",
            "80",
            "81",
            "84",
        )
    ],
    *[
        ("HALF2", p)
        for p in (
            "5",
            "7",
            "9",
            "11",
            "13",
            "24",
            "26",
            "28",
            "30",
            "45",
            "53",
            "55",
            "57",
            "60",
            "62",
            "63",
            "66",
            "67",
            "68",
            "69",
            "70",
            "73",
            "77",
            "80",
            "81",
            "84",
            "85",
        )
    ],
)


@lru_cache(maxsize=1)
def _mhcseqs_pocket_specs() -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
]:
    """Load canonical 3D-verified pan-class pocket slot tuples from `mhcseqs >= 2.17.0`."""
    try:
        from mhcseqs.imgt import (
            IMGT_PAN_CLASS_NETMHCIIPAN_SLOTS,
            IMGT_PAN_CLASS_NETMHCPAN_SLOTS,
            IMGT_PAN_CLASS_POCKET_SLOTS,
        )

        return (
            tuple(IMGT_PAN_CLASS_POCKET_SLOTS),
            tuple(IMGT_PAN_CLASS_NETMHCPAN_SLOTS),
            tuple(IMGT_PAN_CLASS_NETMHCIIPAN_SLOTS),
        )
    except Exception:  # noqa: BLE001
        global _WARNED_POCKET_FALLBACK
        if not _WARNED_POCKET_FALLBACK:
            _WARNED_POCKET_FALLBACK = True
            _LOGGER.warning(
                "mhcseqs.imgt.IMGT_PAN_CLASS_POCKET_SLOTS unavailable (install mhcseqs>=2.17.0); "
                "using verified static mirror of the 46-slot NetMHCpan/NetMHCIIpan union."
            )
        return (
            _FALLBACK_UNION_46_SLOTS,
            _FALLBACK_CLASS_I_34_SLOTS,
            _FALLBACK_CLASS_II_34_SLOTS,
        )


def _mhcseqs_binding_groove_97_specs() -> tuple[tuple[str, str], ...]:
    try:
        import mhcseqs.imgt as _mi

        raw = getattr(_mi, "IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS", None)
        if raw is not None:
            return tuple(raw)
    except Exception:  # noqa: BLE001
        pass
    return _FALLBACK_BINDING_GROOVE_97_SLOTS


def pocket_slot_specs(scheme: str = POCKET_SLOT_SCHEME_UNION46) -> tuple[tuple[str, str], ...]:
    """Return the `(half, imgt_pos)` slot tuple for the requested pocket slot scheme."""
    if scheme == POCKET_SLOT_SCHEME_UNION46:
        return _mhcseqs_pocket_specs()[0]
    if scheme == POCKET_SLOT_SCHEME_UNION58:
        base = _mhcseqs_pocket_specs()[0]
        seen = set(base)
        extras = tuple(
            s
            for s in (*_MHCFLURRY_EXTRA_CLASS_I_5_SLOTS, *_POLYMORPHIC_EXTRA_CLASS_II_7_SLOTS)
            if s not in seen
        )
        return base + extras
    if scheme == POCKET_SLOT_SCHEME_GROOVE91:
        # Exact 91-slot projection of mhcseqs >= 2.58 IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS
        # onto the 202-slot legacy V4 frame (retains 100% of human/mouse/primate/avian slots
        # including HALF1:7A, HALF1:57-60, HALF2:33/34/54-60/61B/77/82-85).
        return tuple(s for s in _mhcseqs_binding_groove_97_specs() if s in _LEGACY_202_SLOT_TO_IDX)
    if scheme == POCKET_SLOT_SCHEME_LEGACY58:
        return _LEGACY_58_CONTACT_SPECS
    raise ValueError(
        f"unsupported pocket_slot_scheme {scheme!r}; expected one of {VALID_POCKET_SLOT_SCHEMES}"
    )


def class_contact_prior_specs(
    mhc_class: str, scheme: str = POCKET_SLOT_SCHEME_UNION46
) -> tuple[tuple[str, str], ...]:
    """Return class-specific 3D contact slots for initializing `contact_bias`."""
    if scheme == POCKET_SLOT_SCHEME_UNION46:
        _, c1, c2 = _mhcseqs_pocket_specs()
        return c1 if str(mhc_class).upper() == "I" else c2
    if scheme == POCKET_SLOT_SCHEME_UNION58:
        _, c1, c2 = _mhcseqs_pocket_specs()
        if str(mhc_class).upper() == "I":
            return c1 + tuple(s for s in _MHCFLURRY_EXTRA_CLASS_I_5_SLOTS if s not in set(c1))
        return c2 + tuple(s for s in _POLYMORPHIC_EXTRA_CLASS_II_7_SLOTS if s not in set(c2))
    if scheme == POCKET_SLOT_SCHEME_GROOVE91:
        return pocket_slot_specs(POCKET_SLOT_SCHEME_GROOVE91)
    if scheme == POCKET_SLOT_SCHEME_LEGACY58:
        return _LEGACY_58_CONTACT_SPECS
    raise ValueError(
        f"unsupported pocket_slot_scheme {scheme!r}; expected one of {VALID_POCKET_SLOT_SCHEMES}"
    )


NUM_CANONICAL_POCKET_SLOTS = len(pocket_slot_specs(POCKET_SLOT_SCHEME_UNION46))  # 46
NUM_UNION58_POCKET_SLOTS = len(pocket_slot_specs(POCKET_SLOT_SCHEME_UNION58))  # 58
NUM_GROOVE91_POCKET_SLOTS = len(pocket_slot_specs(POCKET_SLOT_SCHEME_GROOVE91))  # 91
NUM_LEGACY_POCKET_SLOTS = len(_LEGACY_58_CONTACT_SPECS)  # 58

CONTINUOUS_LENGTH_FEAT_DIM = 11
_LOG_50 = math.log(50.0)


def continuous_length_features(pep_len: torch.Tensor) -> torch.Tensor:
    """Smooth scale-free multi-octave log-length basis for any peptide length L >= 1.

    Returns `(..., 11)`: `[log(L/9), (L-12)/10, 9/L, sin/cos(2^k * pi * log(L)/log(50))_{k=0..3}]`.
    Resolves sharp Class I 8/9/10-mer peaks AND unconstrained 14-42+mer tails with no bucket cap.
    """
    L = pep_len.float().clamp(min=1.0)
    log_l = torch.log(L)
    phase_base = (math.pi / _LOG_50) * log_l
    feats = [
        log_l - math.log(9.0),
        (L - 12.0) / 10.0,
        9.0 / L,
    ]
    for k in range(4):
        ang = (2**k) * phase_base
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))
    return torch.stack(feats, dim=-1)


@lru_cache(maxsize=1)
def _slot_lookup() -> tuple[dict[tuple[str, str], int], Callable[..., Any]] | None:
    try:
        from mhcseqs.imgt import align_groove_to_imgt
    except Exception:  # noqa: BLE001
        return None
    # Always index the legacy 202-slot V4 coordinate frame consistently across mhcseqs 2.57 & 2.58+
    return _LEGACY_202_SLOT_TO_IDX, align_groove_to_imgt


def _extract_legacy202_from_alignment(
    aln: Any, n1: int, n2: int, slot_to_idx: dict[tuple[str, str], int]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    q1 = aln.half1.query_index_to_imgt
    q2 = aln.half2.query_index_to_imgt
    ov = IMGT_OVERFLOW_SLOT
    s1 = tuple(slot_to_idx.get(("HALF1", q1[i]), ov) if i in q1 else ov for i in range(n1))
    s2 = tuple(slot_to_idx.get(("HALF2", q2[j]), ov) if j in q2 else ov for j in range(n2))
    pan_seq = getattr(aln, "pan_class_fixed_seq", "")
    if len(pan_seq) == IMGT_PAN_CLASS_NUM_SLOTS:
        pan_ids = tuple(_GAP_ID if ch == "-" else _AA_TO_ID.get(ch, _UNK_ID) for ch in pan_seq)
        return s1, s2, pan_ids
    # mhcseqs >= 2.58 tightened pan_class_fixed_seq to 193 slots; project exact aligned
    # (half, imgt_pos) -> AA onto the legacy 202-slot V4 grid with zero silent fallback!
    pan_list = [_GAP_ID] * IMGT_PAN_CLASS_NUM_SLOTS
    for half_tag, dom in (("HALF1", aln.half1), ("HALF2", aln.half2)):
        if dom is None:
            continue
        imgt_to_aa = getattr(dom, "imgt_to_aa", None) or {}
        for ipos, ch in imgt_to_aa.items():
            idx = slot_to_idx.get((half_tag, str(ipos)))
            if idx is not None:
                pan_list[idx] = _GAP_ID if ch == "-" else _AA_TO_ID.get(str(ch), _UNK_ID)
    return s1, s2, tuple(pan_list)


def _parse_imgt_pos_fallback(pos: str) -> int:
    digits = "".join(ch for ch in pos if ch.isdigit())
    return max(0, int(digits) - 1) if digits else 0


def _resolve_specs_to_indices(specs: tuple[tuple[str, str], ...]) -> tuple[int, ...]:
    loaded = _slot_lookup()
    if loaded is not None:
        slot_to_idx, _ = loaded
        resolved = tuple(slot_to_idx[s] for s in specs if s in slot_to_idx)
        if len(resolved) == len(specs):
            return resolved
    # Deterministic positional fallback when mhcseqs < 2.11 is installed (unit tests only)
    out = []
    for half, pos in specs:
        base = _parse_imgt_pos_fallback(pos)
        out.append(min(base, 99) if half == "HALF1" else 100 + min(base, 101))
    return tuple(out)


@lru_cache(maxsize=4)
def canonical_pocket_slot_indices(
    scheme: str = POCKET_SLOT_SCHEME_UNION46,
) -> tuple[int, ...]:
    """Return exact integer indices in `0..201` for canonical 3D peptide-contacting slots."""
    return _resolve_specs_to_indices(pocket_slot_specs(scheme))


@lru_cache(maxsize=8)
def canonical_class_pocket_slot_indices(
    mhc_class: str,
    scheme: str = POCKET_SLOT_SCHEME_UNION46,
) -> tuple[int, ...]:
    """Return class-specific 3D contact slot indices in `0..201`."""
    return _resolve_specs_to_indices(class_contact_prior_specs(mhc_class, scheme))


def pocket_slot_overlap_mapping(old_scheme: str, new_scheme: str) -> list[tuple[int, int]]:
    """Return `(old_idx, new_idx)` pairs for IMGT slots shared between two pocket schemes."""
    old_specs = pocket_slot_specs(old_scheme)
    new_specs = pocket_slot_specs(new_scheme)
    old_pos = {spec: idx for idx, spec in enumerate(old_specs)}
    return [(old_pos[spec], new_idx) for new_idx, spec in enumerate(new_specs) if spec in old_pos]


@lru_cache(maxsize=8192)
def _align_groove_cached(
    groove1: str, groove2: str, mhc_class: str = "I"
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return cached `(half1_slots, half2_slots, pan_class_202_aa_ids)`."""
    n1, n2 = len(groove1), len(groove2)
    cls = "II" if str(mhc_class).upper() == "II" else "I"
    loaded = _slot_lookup()
    # Real MHC groove domains are >= 50 aa; tiny synthetic unit-test strings use clean fallback.
    if loaded is not None and n1 >= 50 and n2 >= 50:
        slot_to_idx, align_fn = loaded
        try:
            aln = align_fn(groove1, groove2, mhc_class=cls)
            return _extract_legacy202_from_alignment(aln, n1, n2, slot_to_idx)
        except Exception:  # noqa: BLE001
            pass
    # Deterministic positional fallback for synthetic/short test grooves or older mhcseqs.
    global _WARNED_FALLBACK
    if n1 >= 50 and n2 >= 50 and not _WARNED_FALLBACK:
        _WARNED_FALLBACK = True
        _LOGGER.warning(
            "mhcseqs.imgt.align_groove_to_imgt unavailable or failed on real MHC groove "
            "(len=%d,%d); falling back to raw positional slot indices. Install mhcseqs>=2.17.0 "
            "for exact pan-class IMGT alignment!",
            n1,
            n2,
        )
    s1 = tuple(min(i, 99) for i in range(n1))
    s2 = tuple(100 + min(j, 101) for j in range(n2))
    pan_list = [_GAP_ID] * IMGT_PAN_CLASS_NUM_SLOTS
    for i, ch in enumerate(groove1[:100]):
        pan_list[i] = _AA_TO_ID.get(ch, _UNK_ID)
    for j, ch in enumerate(groove2[:102]):
        pan_list[100 + j] = _AA_TO_ID.get(ch, _UNK_ID)
    return s1, s2, tuple(pan_list)


def imgt_groove_slot_indices(
    groove1: str, groove2: str, mhc_class: str = "I"
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return cached `(half1_slots, half2_slots)` in `0..202` for one MHC groove pair."""
    s1, s2, _ = _align_groove_cached(groove1, groove2, mhc_class)
    return s1, s2


def imgt_pan_class_aa_ids(groove1: str, groove2: str, mhc_class: str = "I") -> tuple[int, ...]:
    """Return cached 202-length tuple of raw AA/gap IDs (`0..21`) on the pan-class IMGT grid."""
    _, _, pan_ids = _align_groove_cached(groove1, groove2, mhc_class)
    return pan_ids


@lru_cache(maxsize=8192)
def _align_groove_seqonly_cached(
    groove1: str, groove2: str
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Pure sequence-only IMGT groove alignment (zero ``mhc_class`` metadata or length heuristics).

    Scores ``(groove1, groove2)`` against both the Class I (G-ALPHA1/G-ALPHA2) and Class II
    (G-ALPHA/G-BETA) IMGT domain profiles and selects whichever profile achieves the higher
    total sequence alignment score, mapping both onto the shared 202-slot pan-class IMGT grid.
    """
    n1, n2 = len(groove1), len(groove2)
    loaded = _slot_lookup()
    if loaded is not None and n1 >= 50 and n2 >= 50:
        slot_to_idx, align_fn = loaded
        best_aln = None
        best_score = float("-inf")
        for cand_cls in ("I", "II"):
            try:
                aln = align_fn(groove1, groove2, mhc_class=cand_cls)
                s_h1 = float(getattr(aln.half1, "score", 0.0)) if aln.half1 is not None else -1e9
                s_h2 = float(getattr(aln.half2, "score", 0.0)) if aln.half2 is not None else -1e9
                tot_s = s_h1 + s_h2
                if tot_s > best_score:
                    best_score = tot_s
                    best_aln = aln
            except Exception:  # noqa: BLE001
                continue
        if best_aln is not None:
            return _extract_legacy202_from_alignment(best_aln, n1, n2, slot_to_idx)

    s1 = tuple(min(i, 99) for i in range(n1))
    s2 = tuple(100 + min(j, 101) for j in range(n2))
    pan_list = [_GAP_ID] * IMGT_PAN_CLASS_NUM_SLOTS
    for i, ch in enumerate(groove1[:100]):
        pan_list[i] = _AA_TO_ID.get(ch, _UNK_ID)
    for j, ch in enumerate(groove2[:102]):
        pan_list[100 + j] = _AA_TO_ID.get(ch, _UNK_ID)
    return s1, s2, tuple(pan_list)


def imgt_groove_slot_indices_seqonly(
    groove1: str, groove2: str
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return sequence-only cached ``(half1_slots, half2_slots)`` in ``0..202``."""
    s1, s2, _ = _align_groove_seqonly_cached(groove1, groove2)
    return s1, s2


def imgt_pan_class_aa_ids_seqonly(groove1: str, groove2: str) -> tuple[int, ...]:
    """Return sequence-only cached 202-length tuple of AA/gap IDs on the pan-class IMGT grid."""
    _, _, pan_ids = _align_groove_seqonly_cached(groove1, groove2)
    return pan_ids


# ---------------------------------------------------------------------------
# Native mhcseqs >= 2.58 / 2.61 / 2.62+ Pan-Class Groove Tier API
# ---------------------------------------------------------------------------

_V8_MODE_TO_PSEUDOSEQ_TIER: dict[str, str] = {
    "pocket": "pocket",
    "groove_core": "groove_core",
    "binding_groove": "binding_groove",
    "groove_surface": "groove_surface",
    "groove": "groove",
    "imgt_pocket46": "pocket",
    "imgt_core72": "groove_core",
    "imgt_groove87": "binding_groove",
    "imgt_surface100": "groove_surface",
    "imgt_full201": "groove",
    "imgt_core61": "groove_core",
    "imgt_groove85": "binding_groove",
    "imgt_surface98": "groove_surface",
    "imgt_full197": "groove",
}


def canonicalize_groove_grid_mode(mode: str) -> str:
    """Map legacy ``imgt_*`` aliases to canonical ``mhcseqs`` tier names where exact."""
    legacy_exact = {
        "imgt_pocket46": "pocket",
        "imgt_core72": "groove_core",
        "imgt_groove87": "binding_groove",
        "imgt_surface100": "groove_surface",
        "imgt_full201": "groove",
    }
    return legacy_exact.get(str(mode), str(mode))


@lru_cache(maxsize=1)
def tcr_kir_rim_grid_specs() -> tuple[
    tuple[tuple[str, str], ...], tuple[int, ...], tuple[Any, ...]
]:
    """Return ``(slots, pan_indices, specs)`` for ``groove_surface \\ binding_groove`` (13 slots).

    Represents the upward/outward α1/α2/β1 helix rim physically contacted by TCR CDR1/CDR2
    and KIR/NK receptors (e.g., Bw4 α79/82/83 and TCR clamp α65/71/72/155/158) so the
    100-slot ``groove_surface`` partitions cleanly into peptide-facing ``Q0`` vs receptor-facing
    ``Q5`` causal paths with zero extra user inputs.
    """
    try:
        from mhcseqs.pseudosequences import get_pseudoseq

        bg_set = {
            (str(pos.domain), str(pos.imgt_pos))
            for pos in get_pseudoseq("binding_groove").positions
        }
        rim_pos = [
            pos
            for pos in get_pseudoseq("groove_surface").positions
            if (str(pos.domain), str(pos.imgt_pos)) not in bg_set
        ]
        if rim_pos:
            sel = tuple((str(pos.domain), str(pos.imgt_pos)) for pos in rim_pos)
            idxs = tuple(int(pos.pan_index) for pos in rim_pos)
            return sel, idxs, tuple(rim_pos)
    except Exception:  # noqa: BLE001
        pass
    return resolve_pan_grid_slots(_FALLBACK_TCR_KIR_RIM_13_SLOTS)


_LEGACY_261_TIER_DROPS: dict[str, frozenset[tuple[str, str]]] = {
    "imgt_core61": _LEGACY_261_CORE61_DROP,
    "imgt_groove85": _LEGACY_261_51DE_DROP,
    "imgt_surface98": _LEGACY_261_51DE_DROP,
    "imgt_full197": _LEGACY_261_FULL197_DROP,
}


@lru_cache(maxsize=1)
def _mhcseqs_pan193_tables() -> tuple[
    tuple[tuple[str, str], ...],
    dict[tuple[str, str], int],
    tuple[Any, ...],
    Callable[..., Any],
]:
    from mhcseqs.imgt import IMGT_PAN_CLASS_GROOVE_SLOTS, align_groove_to_imgt

    slots = tuple(IMGT_PAN_CLASS_GROOVE_SLOTS)
    lookup = {slot: idx for idx, slot in enumerate(slots)}
    specs: tuple[Any, ...]
    try:
        from mhcseqs.pseudosequences import get_pseudoseq

        specs = tuple(get_pseudoseq("groove").positions)
    except Exception:  # noqa: BLE001
        import mhcseqs.imgt as _mi

        spec_fn = getattr(_mi, "pan_class_groove_slot_specs", None)
        specs = tuple(spec_fn()) if callable(spec_fn) else tuple(None for _ in slots)
    return slots, lookup, specs, align_groove_to_imgt


def _legacy_193_slots(all_slots: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    if len(all_slots) == 193:
        return all_slots
    has_51d = ("HALF1", "51D") in all_slots
    out: list[tuple[str, str]] = []
    for slot in all_slots:
        if slot in _LEGACY_193_DROP_FROM_201:
            continue
        out.append(slot)
        if not has_51d and slot == ("HALF1", "51C"):
            out.append(("HALF1", "51D"))
            out.append(("HALF1", "51E"))
    return tuple(out)


@lru_cache(maxsize=32)
def resolve_pan_grid_slots(
    slots: tuple[tuple[str, str], ...],
) -> tuple[tuple[tuple[str, str], ...], tuple[int, ...], tuple[Any, ...]]:
    """Resolve an explicit frozen ``(half, imgt_pos)`` tuple onto the installed ``mhcseqs`` grid.

    Guarantees permanent checkpoint forward/backward compatibility across any ``mhcseqs`` release:
    stored checkpoint slot lists project cleanly onto newer Gotoh profiles with zero shape drift.
    """
    _, lookup, all_specs, _ = _mhcseqs_pan193_tables()
    norm_slots = tuple((str(h), str(p)) for h, p in slots)
    idxs = tuple(lookup.get(s, -1) for s in norm_slots)
    sel_specs = tuple(all_specs[i] if i >= 0 else None for i in idxs)
    return norm_slots, idxs, sel_specs


@lru_cache(maxsize=24)
def mhc_groove_grid_specs(
    mode: str,
) -> tuple[tuple[tuple[str, str], ...], tuple[int, ...], tuple[Any, ...]]:
    """Return ``(slots, pan_indices, metadata_specs)`` for any mhcseqs 2.58/2.61/2.62+ grid mode.

    Canonical ``mhcseqs >= 2.62.0`` tier names (preferred): ``pocket`` (46), ``groove_core`` (72),
    ``binding_groove`` (87), ``groove_surface`` (100), ``groove`` (201).
    Legacy count-suffixed aliases: ``imgt_pocket46``, ``imgt_core72``, ``imgt_groove87``,
    ``imgt_surface100``, ``imgt_full201``.
    Backward-compatible ``mhcseqs 2.61.0`` modes: ``imgt_core61`` (61), ``imgt_groove85`` (85),
    ``imgt_surface98`` (98), ``imgt_full197`` (197).
    Backward-compatible ``mhcseqs 2.58.1`` modes: ``imgt_binding97`` (97), ``imgt_full193`` (193).
    """
    if mode not in VALID_V8_IMGT_GRID_MODES:
        raise ValueError(
            f"Unsupported IMGT grid mode {mode!r}; expected one of {VALID_V8_IMGT_GRID_MODES}"
        )
    all_slots, lookup, all_specs, _ = _mhcseqs_pan193_tables()
    tier = _V8_MODE_TO_PSEUDOSEQ_TIER.get(mode)
    if tier is not None:
        drop_set = _LEGACY_261_TIER_DROPS.get(mode)
        try:
            from mhcseqs.pseudosequences import get_pseudoseq

            pseq = get_pseudoseq(tier)
            pos_list = (
                [
                    pos
                    for pos in pseq.positions
                    if (str(pos.domain), str(pos.imgt_pos)) not in drop_set
                ]
                if drop_set
                else list(pseq.positions)
            )
            sel = tuple((str(pos.domain), str(pos.imgt_pos)) for pos in pos_list)
            idxs = tuple(int(pos.pan_index) for pos in pos_list)
            sel_specs = tuple(pos_list)
            return sel, idxs, sel_specs
        except Exception:  # noqa: BLE001
            if mode in ("pocket", "imgt_pocket46"):
                from mhcseqs.imgt import IMGT_PAN_CLASS_POCKET_SLOTS

                sel = tuple(IMGT_PAN_CLASS_POCKET_SLOTS)
                idxs = tuple(lookup[s] for s in sel)
                return sel, idxs, tuple(all_specs[i] for i in idxs)
            if mode in ("groove", "imgt_full197", "imgt_full201"):
                sel = tuple(s for s in all_slots if s not in drop_set) if drop_set else all_slots
                return resolve_pan_grid_slots(sel)
            raise

    # Backward-compatible mhcseqs==2.58.1 modes (97-slot binding groove / 193-slot full groove)
    if mode == "imgt_full193":
        sel = _legacy_193_slots(all_slots)
    else:
        sel = _FALLBACK_BINDING_GROOVE_97_SLOTS
    return resolve_pan_grid_slots(sel)


pan193_grid_specs = mhc_groove_grid_specs


@lru_cache(maxsize=16384)
def align_mhc_groove_seqonly(
    groove1: str, groove2: str
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Pure sequence-only alignment onto the canonical pan-class MHC groove frame (auto class).

    Returns ``(aa_ids, q_half, q_idx, ins_counts)`` where:
      - ``aa_ids``: ``0..19`` canonical AAs, ``20`` structural gap ``'-'``, ``21`` missing ``'X'``
      - ``q_half``: ``0`` (gap/missing), ``1`` (residue from ``groove1``), ``2`` (from ``groove2``)
      - ``q_idx``: 0-based index into ``groove1`` or ``groove2`` (``-1`` when gap/missing)
      - ``ins_counts``: lossless overflow insertion counts per column
    """
    all_slots, lookup, _, align_fn = _mhcseqs_pan193_tables()
    n_tot = len(all_slots)
    n1, n2 = len(groove1), len(groove2)
    if n1 >= 50 and n2 >= 50:
        try:
            aln = align_fn(groove1, groove2, mhc_class="auto")
            feats = aln.to_pan_class_features()
            pan_seq = str(feats["seq"])
            ins_raw = feats.get("insertion_counts") or [0] * n_tot
            if len(pan_seq) == n_tot:
                aa_ids = tuple(
                    _GAP_ID if ch == "-" else _AA_TO_ID.get(ch, _UNK_ID) for ch in pan_seq
                )
                q_half = [0] * n_tot
                q_idx = [-1] * n_tot
                if aln.half1 is not None:
                    for qi, ipos in aln.half1.query_index_to_imgt.items():
                        col = lookup.get(("HALF1", str(ipos)))
                        if col is not None and 0 <= int(qi) < n1:
                            q_half[col] = 1
                            q_idx[col] = int(qi)
                if aln.half2 is not None:
                    for qj, ipos in aln.half2.query_index_to_imgt.items():
                        col = lookup.get(("HALF2", str(ipos)))
                        if col is not None and 0 <= int(qj) < n2:
                            q_half[col] = 2
                            q_idx[col] = int(qj)
                ins_t = tuple(int(v) for v in ins_raw[:n_tot])
                return aa_ids, tuple(q_half), tuple(q_idx), ins_t
        except Exception:  # noqa: BLE001
            pass
    # Deterministic positional fallback for tiny synthetic unit-test sequences (len < 50)
    aa_list = [_GAP_ID] * n_tot
    qh_list = [0] * n_tot
    qi_list = [-1] * n_tot
    half1_n = sum(1 for h, _ in all_slots if h == "HALF1")
    for i, ch in enumerate(groove1[:half1_n]):
        aa_list[i] = _AA_TO_ID.get(ch, _UNK_ID)
        qh_list[i] = 1
        qi_list[i] = i
    for j, ch in enumerate(groove2[: n_tot - half1_n]):
        col = half1_n + j
        aa_list[col] = _AA_TO_ID.get(ch, _UNK_ID)
        qh_list[col] = 2
        qi_list[col] = j
    return tuple(aa_list), tuple(qh_list), tuple(qi_list), (0,) * n_tot


align_groove_pan193_seqonly = align_mhc_groove_seqonly


def init_imgt_core_groove_contact_logits(
    n_core_slots: int,
    mode: str,
    *,
    anchor_mode: str = "closed",
    grid_slots: tuple[tuple[str, str], ...] | None = None,
) -> torch.Tensor:
    """Tag-informed 3D contact prior ``(M, n_grid)`` for native mhcseqs 2.58/2.61/2.62+ grids."""
    slots, _, specs = (
        resolve_pan_grid_slots(grid_slots) if grid_slots else mhc_groove_grid_specs(mode)
    )
    m = max(1, int(n_core_slots))
    g = len(slots)
    u = torch.linspace(0.0, 1.0, m, dtype=torch.float32).unsqueeze(1)  # (M, 1)
    sigma = torch.full((m, 1), 0.14, dtype=torch.float32)
    gain = torch.full((m, 1), 1.25, dtype=torch.float32)
    if anchor_mode == "closed" and m == 9:
        for idx in (1, 8):
            sigma[idx, 0] = 0.095
            gain[idx, 0] = 1.55
    elif anchor_mode == "open" and m == 9:
        for idx in (0, 3, 5, 6, 8):
            sigma[idx, 0] = 0.095
            gain[idx, 0] = 1.50

    out = torch.zeros((m, g), dtype=torch.float32)
    c1_beta = 0.08 + 0.36 * u[:, 0]
    c1_helix = 0.56 + 0.36 * u[:, 0]
    c2_beta = 0.44 - 0.36 * u[:, 0]
    c2_helix = 0.92 - 0.36 * u[:, 0]

    for col_i, (slot, meta) in enumerate(zip(slots, specs, strict=True)):
        half, ipos = slot
        digits = "".join(ch for ch in ipos.split(".")[0] if ch.isdigit())
        x = min(1.0, max(0.0, (float(digits) if digits else 1.0) / 92.0))
        if half == "HALF1":
            s_col = torch.logaddexp(
                -0.5 * ((x - c1_beta) / sigma[:, 0]).pow(2),
                -0.5 * ((x - c1_helix) / sigma[:, 0]).pow(2),
            )
        else:
            s_col = torch.logaddexp(
                -0.5 * ((x - c2_beta) / sigma[:, 0]).pow(2),
                -0.5 * ((x - c2_helix) / sigma[:, 0]).pow(2),
            )
        val = gain[:, 0] * s_col
        tags = set(getattr(meta, "tags", ()) or ()) | set(
            getattr(meta, "functional_tags", ()) or ()
        )
        in_c1 = bool(
            getattr(meta, "in_netmhcpan_34", False)
            or getattr(meta, "in_mhcflurry_39", False)
            or "netmhcpan" in tags
            or "mhcflurry_39" in tags
            or "mhcflurry_37_groove" in tags
        )
        in_c2 = bool(getattr(meta, "in_netmhciipan_34", False) or "netmhciipan" in tags)
        if anchor_mode == "closed":
            if in_c1:
                val = val + 0.75
            if "class_i_a_cap" in tags and m == 9:
                val[0] = val[0] + 0.85
                val[1] = val[1] + 0.45
            if "class_i_f_cap" in tags and m == 9:
                val[8] = val[8] + 0.85
        else:
            if in_c2:
                val = val + 0.75
            if "p1_rim_network" in tags and m == 9:
                val[0] = val[0] + 0.85
            if "p9_floor_network" in tags and m == 9:
                val[8] = val[8] + 0.85
            if "class_ii_backbone_hbond" in tags:
                val = val + 0.35
        out[:, col_i] = val
    return out


@lru_cache(maxsize=65536)
def peptide_core_aa_ids(core: str) -> tuple[int, ...]:
    """Map peptide core characters to `0..21` IDs matching `IMGT_AA_VOCAB_SIZE`."""
    return tuple(_GAP_ID if ch == "-" else _AA_TO_ID.get(ch, _UNK_ID) for ch in core)


def _short_core_gap_alignments(
    core_aa_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map short peptide cores `(B, L<9)` to 3 physical 9-pocket `_GAP_ID` alignments.

    Zero residue duplication for any `1 <= L <= 8`:
      - Mode A (stretched flat, e.g. VSV8 / H-2K^b): central `_GAP_ID` fill
        (`L=8`: `[p0..p3, GAP, p4..p7]`, `L=7`: `[p0..p2, GAP, GAP, p3..p6]`).
      - Mode B (vacant A-pocket, e.g. Tax8 / HLA-A*02:01): P1 = `_GAP_ID` (water-bridged),
        `p0` occupies P2 (B-pocket) and `p_{-1}` occupies P9 (F-pocket).
      - Mode C (vacant F-pocket): P9 = `_GAP_ID`, `p0` occupies P1 and `p_{-1}` occupies P8.
    """
    bsz, length = core_aa_ids.shape
    n_gap = 9 - length
    gap = core_aa_ids.new_full((bsz, n_gap), _GAP_ID)
    # Mode A: centered/stretched flat
    n_left_a = length // 2
    mode_a = torch.cat([core_aa_ids[:, :n_left_a], gap, core_aa_ids[:, n_left_a:]], dim=1)
    # Mode B: vacant A-pocket (P1 = GAP)
    gap1 = gap[:, :1]
    gap_rest = gap[:, 1:]
    n_left_b = (length - 1) // 2 if length < 8 else 4
    mode_b = torch.cat(
        [gap1, core_aa_ids[:, :n_left_b], gap_rest, core_aa_ids[:, n_left_b:]], dim=1
    )
    # Mode C: vacant F-pocket (P9 = GAP)
    n_left_c = (length + 1) // 2
    mode_c = torch.cat(
        [core_aa_ids[:, :n_left_c], gap_rest, core_aa_ids[:, n_left_c:], gap1], dim=1
    )
    return mode_a, mode_b, mode_c


def _gather_nine_slots(x: torch.Tensor) -> torch.Tensor:
    """Gather canonical 9-pocket slots `[P1..P4, P5_mid, P6..P9]` from `(B, L, D)`."""
    length = x.size(1)
    p1 = x[:, 0]
    p2 = x[:, min(1, length - 1)]
    p3 = x[:, min(2, length - 1)]
    p4 = x[:, min(3, length - 1)]
    if length >= 9:
        p5 = x[:, 4 : length - 4].mean(1)
    elif length == 8:
        p5 = x[:, 3:5].mean(1)
    else:
        p5 = x.mean(1)
    p6 = x[:, max(0, length - 4)]
    p7 = x[:, max(0, length - 3)]
    p8 = x[:, max(0, length - 2)]
    p9 = x[:, length - 1]
    return torch.stack([p1, p2, p3, p4, p5, p6, p7, p8, p9], dim=1)


class IMGTPocketCrossInteraction(nn.Module):
    """Unblurred 3D IMGT pocket-contact cross-interaction + direct pocket MLP bypass.

    Combines:
      1. Multi-head 9-pocket x 202-IMGT-slot cross-attention with class-specific `+2.5` 3D
         structural prior on exact NetMHCpan-34 (Class I) and NetMHCIIpan-34 (Class II)
         peptide-contacting IMGT slots and bilinear `pep * pocket` readout,
      2. A direct, softmax-free unblurred `[pep_9_aa (9x16), pocket_S_aa (Sx16), cls_oh (2)]`
         MLP over the exact `mhcseqs.IMGT_PAN_CLASS_POCKET_SLOTS` 46-slot union (or 58 legacy
         slots when loading pre-#165 checkpoints) that directly separates 2-residue pocket
         polymorphisms (e.g. DRB1*04:01/04/05),
      3. Zero-init final linear projections: exact `0.0` step-0 perturbation with immediate
         `O(1)` step-1 gradients.
    """

    pocket_slot_idx: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        *,
        pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION46,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.pocket_slot_scheme = str(pocket_slot_scheme)
        d_pair = max(32, self.d_model // 2)
        d_direct_aa = 16

        pocket_idx = torch.tensor(
            canonical_pocket_slot_indices(self.pocket_slot_scheme), dtype=torch.long
        )
        c1_prior_idx = torch.tensor(
            canonical_class_pocket_slot_indices("I", self.pocket_slot_scheme), dtype=torch.long
        )
        c2_prior_idx = torch.tensor(
            canonical_class_pocket_slot_indices("II", self.pocket_slot_scheme), dtype=torch.long
        )
        self.n_pocket_slots = int(pocket_idx.numel())
        self.register_buffer("pocket_slot_idx", pocket_idx, persistent=False)

        self.groove_aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, self.d_model)
        self.slot_pos_emb = nn.Embedding(IMGT_PAN_CLASS_NUM_SLOTS, self.d_model)
        self.groove_norm = nn.LayerNorm(self.d_model)

        self.pep_aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, self.d_model)
        self.pocket_query_emb = nn.Parameter(torch.zeros(2, 9, self.d_model))
        self.pep_norm = nn.LayerNorm(self.d_model)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.attn_out = nn.Linear(self.d_model, self.d_model)
        # Initialize class-specific 3D structural contact bias to +2.5 on exact Class I (34)
        # and Class II (34) peptide-contacting IMGT slots.
        init_bias = torch.zeros(2, self.n_heads, 9, IMGT_PAN_CLASS_NUM_SLOTS)
        init_bias[0, :, :, c1_prior_idx] = 2.5
        init_bias[1, :, :, c2_prior_idx] = 2.5
        self.contact_bias = nn.Parameter(init_bias)
        self.attn_dropout = nn.Dropout(dropout)

        self.pair_norm = nn.LayerNorm(3 * self.d_model)
        self.pair_mlp = nn.Linear(3 * self.d_model, d_pair)
        self.pair_dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(9 * d_pair)
        self.out_proj = nn.Linear(9 * d_pair, self.d_model)
        # Zero-init final linear only (no 0.0 scalar gate saddle point):
        # exact 0.0 step-0 perturbation + full aligned O(1) step-1 gradient!
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Direct softmax-free unblurred pseudo-sequence pocket MLP:
        # [9 peptide core AAs x 16, S canonical IMGT pocket AAs x 16, 2 class one-hot]
        self.direct_pep_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, d_direct_aa)
        self.direct_pocket_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, d_direct_aa)
        direct_in = (9 + self.n_pocket_slots) * d_direct_aa + 2
        self.direct_mlp = nn.Sequential(
            nn.LayerNorm(direct_in),
            nn.Linear(direct_in, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )
        direct_out = cast(nn.Linear, self.direct_mlp[-1])
        nn.init.zeros_(direct_out.weight)
        nn.init.zeros_(direct_out.bias)

    def forward(
        self,
        core_states: torch.Tensor,
        core_aa_ids: torch.Tensor,
        pan_groove_ids: torch.Tensor | None,
        mhc_class: str,
        *,
        unique_pan_groove_ids: torch.Tensor | None = None,
        allele_indices: torch.Tensor | None = None,
        allele_groups: list[tuple[int, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Compute `(B, d_model)` unblurred IMGT pocket-interaction residual.

        When ``unique_pan_groove_ids`` `(U, 202)` and ``allele_indices`` `(B,)` are supplied,
        groove embeddings, LayerNorm, K/V projections, and pocket direct embeddings are computed
        once per unique allele instead of duplicated `B` times.
        """
        bsz = core_states.size(0)
        cls_idx = 0 if mhc_class == "I" else 1

        # 1. Unblurred 9-pocket x 202-IMGT-slot cross-attention with 3D contact prior
        pep_raw = self.pep_aa_emb(core_aa_ids)
        pep_9 = self.pep_norm(
            _gather_nine_slots(core_states)
            + _gather_nine_slots(pep_raw)
            + self.pocket_query_emb[cls_idx].unsqueeze(0)
        )
        q = self.q_proj(pep_9).view(bsz, 9, self.n_heads, self.head_dim).transpose(1, 2)
        scale = self.head_dim**-0.5
        bias = self.contact_bias[cls_idx].unsqueeze(0)

        use_unique = unique_pan_groove_ids is not None and allele_indices is not None
        if use_unique:
            u_cnt = unique_pan_groove_ids.size(0)
            groove_raw_u = self.groove_norm(
                self.groove_aa_emb(unique_pan_groove_ids) + self.slot_pos_emb.weight.unsqueeze(0)
            )
            k_u = (
                self.k_proj(groove_raw_u)
                .view(u_cnt, IMGT_PAN_CLASS_NUM_SLOTS, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            v_u = (
                self.v_proj(groove_raw_u)
                .view(u_cnt, IMGT_PAN_CLASS_NUM_SLOTS, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            chunk_sz = 4096
            if bsz <= chunk_sz:
                k = k_u.index_select(0, allele_indices)
                v = v_u.index_select(0, allele_indices)
                logits = torch.matmul(q, k.transpose(-2, -1)) * scale + bias
                attn = self.attn_dropout(F.softmax(logits, dim=-1))
                ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, 9, self.d_model)
            else:
                ctx_parts: list[torch.Tensor] = []
                for st in range(0, bsz, chunk_sz):
                    en = min(bsz, st + chunk_sz)
                    al_c = allele_indices[st:en]
                    logits_c = (
                        torch.matmul(q[st:en], k_u.index_select(0, al_c).transpose(-2, -1)) * scale
                        + bias
                    )
                    attn_c = self.attn_dropout(F.softmax(logits_c, dim=-1))
                    ctx_parts.append(torch.matmul(attn_c, v_u.index_select(0, al_c)))
                ctx = (
                    torch.cat(ctx_parts, dim=0)
                    .transpose(1, 2)
                    .contiguous()
                    .view(bsz, 9, self.d_model)
                )
            pocket_ids_u = unique_pan_groove_ids.index_select(1, self.pocket_slot_idx)
            pocket_direct_u = self.direct_pocket_emb(pocket_ids_u).reshape(u_cnt, -1)
            pocket_direct = pocket_direct_u.index_select(0, allele_indices)
        else:
            assert pan_groove_ids is not None
            groove_raw = self.groove_norm(
                self.groove_aa_emb(pan_groove_ids) + self.slot_pos_emb.weight.unsqueeze(0)
            )
            k = (
                self.k_proj(groove_raw)
                .view(bsz, IMGT_PAN_CLASS_NUM_SLOTS, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(groove_raw)
                .view(bsz, IMGT_PAN_CLASS_NUM_SLOTS, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            logits = torch.matmul(q, k.transpose(-2, -1)) * scale + bias
            attn = self.attn_dropout(F.softmax(logits, dim=-1))
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, 9, self.d_model)
            pocket_ids = pan_groove_ids.index_select(1, self.pocket_slot_idx)
            pocket_direct = self.direct_pocket_emb(pocket_ids).reshape(bsz, -1)

        pocket_ctx = self.attn_out(ctx)

        pair_feat = torch.cat([pep_9, pocket_ctx, pep_9 * pocket_ctx], dim=-1)
        h = self.pair_dropout(F.gelu(self.pair_mlp(self.pair_norm(pair_feat))))
        cross_out = self.out_proj(self.out_norm(h.reshape(bsz, -1)))

        # 2. Direct softmax-free unblurred 9-pep x S-pocket pseudo-sequence MLP
        pep_9_direct = _gather_nine_slots(self.direct_pep_emb(core_aa_ids)).reshape(bsz, -1)
        cls_oh = core_states.new_zeros((bsz, 2))
        cls_oh[:, cls_idx] = 1.0
        direct_out = self.direct_mlp(torch.cat([pep_9_direct, pocket_direct, cls_oh], dim=-1))

        return cross_out + direct_out


class _SingleClassPocketBilinear(nn.Module):
    """Unblurred 9-pocket x S-IMGT-slot bilinear contact-energy + PFR scalar head for one class."""

    _p9_idx: torch.Tensor
    _anchor_slots: torch.Tensor
    _s_idx: torch.Tensor

    def __init__(
        self,
        n_mhc_slots: int = NUM_CANONICAL_POCKET_SLOTS,
        d_rank: int = 24,
        d_hidden: int = 192,
        dropout: float = 0.15,
        *,
        gap_aligned_short_cores: bool = False,
        energy_direction: int = -1,
    ):
        super().__init__()
        self.d_rank = int(d_rank)
        self.n_pep = 9
        self.n_mhc = int(n_mhc_slots)
        self.gap_aligned_short_cores = bool(gap_aligned_short_cores)
        self.energy_direction = -1 if int(energy_direction) < 0 else 1
        self.pep_u = nn.Parameter(torch.randn(self.n_pep, IMGT_AA_VOCAB_SIZE, self.d_rank) * 0.1)
        self.mhc_v = nn.Parameter(torch.randn(self.n_mhc, IMGT_AA_VOCAB_SIZE, self.d_rank) * 0.1)
        self.pep_bias = nn.Parameter(torch.zeros(self.n_pep, IMGT_AA_VOCAB_SIZE))
        self.mhc_bias = nn.Parameter(torch.zeros(self.n_mhc, IMGT_AA_VOCAB_SIZE))
        if self.gap_aligned_short_cores:
            # Learnable vacant-terminal-pocket costs (positive via softplus):
            # empty A-pocket (~0.6 log10 nM, e.g. Tax8 water bridge) < empty F-pocket (~1.0)
            self.empty_a_cost_raw = nn.Parameter(torch.tensor(-0.2))
            self.empty_f_cost_raw = nn.Parameter(torch.tensor(0.55))
        n_pairs = self.n_pep * self.n_mhc
        in_dim = n_pairs + 3
        self.linear_energy = nn.Linear(in_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden // 2, 1),
        )
        # Zero-init final projections -> exact 0.0 step-0 warm-start perturbation
        nn.init.zeros_(self.linear_energy.weight)
        nn.init.zeros_(self.linear_energy.bias)
        mlp_out = cast(nn.Linear, self.mlp[-1])
        nn.init.zeros_(mlp_out.weight)
        nn.init.zeros_(mlp_out.bias)
        # Non-persistent index buffers (avoid per-bucket arange/tensor H2D calls)
        self.register_buffer(
            "_p9_idx", torch.arange(9, dtype=torch.long).unsqueeze(0), persistent=False
        )
        self.register_buffer(
            "_anchor_slots",
            torch.tensor([[0, 1, 2, 3, 5, 6, 7, 8]], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_s_idx", torch.arange(self.n_mhc, dtype=torch.long).unsqueeze(0), persistent=False
        )

    def _score_core_ids(
        self,
        core_aa_ids: torch.Tensor,
        pocket_ids: torch.Tensor | None,
        pfr: torch.Tensor,
        *,
        shared_u: torch.Tensor | None = None,
        shared_v: torch.Tensor | None = None,
        shared_pb: torch.Tensor | None = None,
        shared_mb: torch.Tensor | None = None,
        shared_linear: nn.Linear | None = None,
        unique_pocket_ids: torch.Tensor | None = None,
        allele_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        bsz, length = core_aa_ids.shape
        pep_u = self.pep_u + shared_u if shared_u is not None else self.pep_u
        mhc_v = self.mhc_v + shared_v if shared_v is not None else self.mhc_v
        pep_bias = self.pep_bias + shared_pb if shared_pb is not None else self.pep_bias
        mhc_bias = self.mhc_bias + shared_mb if shared_mb is not None else self.mhc_bias
        if length == 9:
            p_idx = self._p9_idx.expand(bsz, -1)
            u = pep_u[p_idx, core_aa_ids]  # (B, 9, R)
            pb = pep_bias[p_idx, core_aa_ids].sum(-1)
        else:
            anchor_pos = [
                0,
                min(1, length - 1),
                min(2, length - 1),
                min(3, length - 1),
                max(0, length - 4),
                max(0, length - 3),
                max(0, length - 2),
                length - 1,
            ]
            anchor_ids = core_aa_ids[:, anchor_pos]
            a_slots = self._anchor_slots
            u_anch = pep_u[a_slots, anchor_ids]
            pb_anch = pep_bias[a_slots, anchor_ids]
            if length >= 9:
                mid_ids = core_aa_ids[:, 4 : length - 4]
            elif length == 8:
                mid_ids = core_aa_ids[:, 3:5]
            else:
                mid_ids = core_aa_ids
            u_mid = pep_u[4, mid_ids].mean(dim=1, keepdim=True)
            pb_mid = pep_bias[4, mid_ids].mean(dim=1)
            u = torch.cat([u_anch[:, :4], u_mid, u_anch[:, 4:]], dim=1)
            pb = pb_anch.sum(-1) + pb_mid

        inv_sqrt_r = 1.0 / math.sqrt(self.d_rank)
        use_unique = unique_pocket_ids is not None and allele_indices is not None
        v_u: torch.Tensor | None = None
        v: torch.Tensor | None = None
        if use_unique:
            assert unique_pocket_ids is not None and allele_indices is not None
            u_cnt = unique_pocket_ids.size(0)
            s_idx_u = self._s_idx.expand(u_cnt, -1)
            v_u = mhc_v[s_idx_u, unique_pocket_ids]
            mb = mhc_bias[s_idx_u, unique_pocket_ids].sum(-1).index_select(0, allele_indices)
            e_mat = torch.bmm(u, v_u.index_select(0, allele_indices).transpose(1, 2)) * inv_sqrt_r
        else:
            assert pocket_ids is not None
            s_idx = self._s_idx.expand(bsz, -1)
            v = mhc_v[s_idx, pocket_ids]
            mb = mhc_bias[s_idx, pocket_ids].sum(-1)
            e_mat = torch.bmm(u, v.transpose(1, 2)) * inv_sqrt_r

        flat = torch.cat([e_mat.reshape(bsz, -1), pfr.to(dtype=u.dtype)], dim=-1)
        out = pb + mb + self.linear_energy(flat).squeeze(-1) + self.mlp(flat).squeeze(-1)
        if shared_linear is not None:
            out = out + shared_linear(flat).squeeze(-1)
        return out, v_u, v

    def forward(
        self,
        core_aa_ids: torch.Tensor,
        pocket_ids: torch.Tensor,
        pfr: torch.Tensor,
        *,
        shared_u: torch.Tensor | None = None,
        shared_v: torch.Tensor | None = None,
        shared_pb: torch.Tensor | None = None,
        shared_mb: torch.Tensor | None = None,
        shared_linear: nn.Linear | None = None,
        len_u: torch.Tensor | None = None,
        len_bias: torch.Tensor | None = None,
        len_linear: nn.Linear | None = None,
        len_cont_net: nn.Module | None = None,
        len_cont_linear: nn.Linear | None = None,
        cls_idx: int = 0,
        unique_pocket_ids: torch.Tensor | None = None,
        allele_indices: torch.Tensor | None = None,
        allele_groups: list[tuple[int, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """core_aa_ids: (B, L), pocket_ids: (B, S), pfr: (B, 3) -> scalar delta_G (B,)."""
        bsz, length = core_aa_ids.shape
        dev = core_aa_ids.device
        inv_sqrt_r = 1.0 / math.sqrt(self.d_rank)
        use_unique = unique_pocket_ids is not None and allele_indices is not None
        if self.gap_aligned_short_cores and length < 9:
            # Thermodynamically marginalize Mode A (stretched flat), Mode B (vacant A-pocket),
            # and Mode C (vacant F-pocket) using `_GAP_ID=20` with zero residue duplication.
            mode_a, mode_b, mode_c = _short_core_gap_alignments(core_aa_ids)
            all_9 = torch.cat([mode_a, mode_b, mode_c], dim=0)
            pfr_3 = pfr.repeat(3, 1)
            al_3 = allele_indices.repeat(3) if allele_indices is not None else None
            pk_3 = pocket_ids.repeat(3, 1) if (pocket_ids is not None and not use_unique) else None
            raw_3, v_u, v_3 = self._score_core_ids(
                all_9,
                pk_3,
                pfr_3,
                shared_u=shared_u,
                shared_v=shared_v,
                shared_pb=shared_pb,
                shared_mb=shared_mb,
                shared_linear=shared_linear,
                unique_pocket_ids=unique_pocket_ids,
                allele_indices=al_3,
            )
            v = v_3[:bsz] if v_3 is not None else None
            e_a, e_b, e_c = raw_3.view(3, bsz).unbind(0)
            pen_sign = -float(self.energy_direction)  # +1 penalty on ΔG (-1 dir), -1 on score (+1)
            c_a = pen_sign * F.softplus(self.empty_a_cost_raw)
            c_f = pen_sign * F.softplus(self.empty_f_cost_raw)
            stacked = torch.stack([e_a, e_b + c_a, e_c + c_f], dim=0)
            beta = 2.0
            if self.energy_direction < 0:
                out = -torch.logsumexp(-beta * stacked, dim=0) / beta
            else:
                out = torch.logsumexp(beta * stacked, dim=0) / beta
        else:
            out, v_u, v = self._score_core_ids(
                core_aa_ids,
                pocket_ids,
                pfr,
                shared_u=shared_u,
                shared_v=shared_v,
                shared_pb=shared_pb,
                shared_mb=shared_mb,
                shared_linear=shared_linear,
                unique_pocket_ids=unique_pocket_ids,
                allele_indices=allele_indices,
            )
        if len_u is not None and len_bias is not None and len_linear is not None:
            # Exact full peptide length bucket (<=8, 9, 10, 11, 12, 13, 14+) from pfr[:, 2]=log1p(L)
            pep_len = torch.round(torch.expm1(pfr[:, 2].float())).long()
            l_bucket = (pep_len - 8).clamp(min=0, max=6).to(device=dev)
            if use_unique:
                assert v_u is not None and allele_indices is not None
                # Compute (U, 7) allele x length-bucket linear scores ONCE instead of (B, S, R)
                e_len_u = torch.einsum("lr,usr->uls", len_u.to(dtype=v_u.dtype), v_u) * inv_sqrt_r
                len_scores_u = len_linear(e_len_u).squeeze(-1)  # (U, 7)
                out = (
                    out
                    + len_bias[l_bucket].to(dtype=out.dtype)
                    + len_scores_u[allele_indices, l_bucket]
                )
            else:
                assert v is not None
                lu = len_u[l_bucket].to(dtype=v.dtype)
                e_len = torch.einsum("br,bsr->bs", lu, v) * inv_sqrt_r
                out = out + len_bias[l_bucket].to(dtype=out.dtype) + len_linear(e_len).squeeze(-1)
        if len_cont_net is not None and len_cont_linear is not None:
            # Unconstrained continuous Fourier/log-length residual ΔG_len(allele, L) across all L
            pep_len_f = torch.round(torch.expm1(pfr[:, 2].float())).clamp(min=1.0).to(device=dev)
            c_feats = continuous_length_features(pep_len_f).to(dtype=out.dtype)
            c_oh = c_feats.new_zeros((bsz, 2))
            c_oh[:, 0 if cls_idx == 0 else 1] = 1.0
            cont_out = len_cont_net(torch.cat([c_feats, c_oh], dim=-1))
            du = cont_out[:, : self.d_rank]
            db = cont_out[:, -1]
            if use_unique:
                assert v_u is not None and allele_indices is not None
                v_mat = v_u.index_select(0, allele_indices)
            else:
                assert v is not None
                v_mat = v
            e_cont = torch.einsum("br,bsr->bs", du.to(dtype=v_mat.dtype), v_mat) * inv_sqrt_r
            out = out + db.to(dtype=out.dtype) + len_cont_linear(e_cont).squeeze(-1)
        return out


class DirectPocketBilinearHead(nn.Module):
    """Pan-class unblurred `9 × S` IMGT contact-energy scalar head.

    Uses the exact 46-slot 3D-verified `mhcseqs.IMGT_PAN_CLASS_POCKET_SLOTS` union by default
    (or 58 legacy slots strictly when loading pre-#165 checkpoints). Added directly to
    per-register affinity scores (`assay_layer.score`) BEFORE register pooling — zero
    intervening Transformer or `LayerNorm` blur — so 2-3 residue MHC polymorphisms
    (`DRB1*04:01/04/05`, `DQ`, `HLA-A/B/C`) produce direct `O(1)` free-energy shifts `ΔG_contact`.

    When `shared_factor=True`, decomposes peptide/pocket factors as `shared + Δ_class` so the
    22 shared 3D IMGT pocket slots transfer contact chemistry causally across Class I & II
    (improving both full Class II and zero-shot Leave-Allele-Out generalization).
    """

    pocket_slot_idx: torch.Tensor

    def __init__(
        self,
        mhc_classes: tuple[str, ...] = ("I", "II"),
        *,
        d_rank: int = 24,
        d_hidden: int = 192,
        dropout: float = 0.15,
        pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION46,
        shared_factor: bool = False,
        continuous_length_encoder: bool = False,
        gap_aligned_short_cores: bool = False,
        energy_direction: int = -1,
    ):
        super().__init__()
        self.mhc_classes = tuple(mhc_classes)
        self.pocket_slot_scheme = str(pocket_slot_scheme)
        self.shared_factor = bool(shared_factor)
        self.continuous_length_encoder = bool(continuous_length_encoder)
        self.gap_aligned_short_cores = bool(gap_aligned_short_cores)
        self.energy_direction = -1 if int(energy_direction) < 0 else 1
        pocket_idx = torch.tensor(
            canonical_pocket_slot_indices(self.pocket_slot_scheme), dtype=torch.long
        )
        self.n_pocket_slots = int(pocket_idx.numel())
        self.register_buffer("pocket_slot_idx", pocket_idx, persistent=False)
        self.by_class = nn.ModuleDict(
            {
                cls: _SingleClassPocketBilinear(
                    n_mhc_slots=self.n_pocket_slots,
                    d_rank=d_rank,
                    d_hidden=d_hidden,
                    dropout=dropout,
                    gap_aligned_short_cores=self.gap_aligned_short_cores,
                    energy_direction=self.energy_direction,
                )
                for cls in self.mhc_classes
            }
        )
        if self.shared_factor:
            self.shared_pep_u = nn.Parameter(torch.zeros(9, IMGT_AA_VOCAB_SIZE, int(d_rank)))
            self.shared_mhc_v = nn.Parameter(
                torch.zeros(self.n_pocket_slots, IMGT_AA_VOCAB_SIZE, int(d_rank))
            )
            self.shared_pep_bias = nn.Parameter(torch.zeros(9, IMGT_AA_VOCAB_SIZE))
            self.shared_mhc_bias = nn.Parameter(
                torch.zeros(self.n_pocket_slots, IMGT_AA_VOCAB_SIZE)
            )
            self.shared_linear_energy = nn.Linear(9 * self.n_pocket_slots + 3, 1)
            nn.init.zeros_(self.shared_linear_energy.weight)
            nn.init.zeros_(self.shared_linear_energy.bias)
            # Allele x Peptide-Length bilinear preference ΔG(allele, L) across 7 length buckets
            # (<=8, 9, 10, 11, 12, 13, 14+); zero-init readout -> exact 0.0 step-0 perturbation.
            self.len_u = nn.Parameter(torch.randn(2, 7, int(d_rank)) * 0.1)
            self.len_bias = nn.Parameter(torch.zeros(2, 7))
            self.len_linear = nn.Linear(self.n_pocket_slots, 1)
            nn.init.zeros_(self.len_linear.weight)
            nn.init.zeros_(self.len_linear.bias)
        if self.continuous_length_encoder:
            # Zero-init residual continuous Fourier/log-length encoder (exact 0.0 step-0 shift,
            # O(1) step-1 gradients via len_cont_linear, unconstrained 5..50+mer resolution).
            self.len_cont_net = nn.Sequential(
                nn.Linear(CONTINUOUS_LENGTH_FEAT_DIM + 2, 32),
                nn.GELU(),
                nn.Linear(32, int(d_rank) + 1),
            )
            len_cont_out = cast(nn.Linear, self.len_cont_net[-1])
            nn.init.zeros_(len_cont_out.weight)
            nn.init.zeros_(len_cont_out.bias)
            self.len_cont_linear = nn.Linear(self.n_pocket_slots, 1, bias=False)
            nn.init.normal_(self.len_cont_linear.weight, std=1.0 / math.sqrt(self.n_pocket_slots))

    def forward(
        self,
        core_aa_ids: torch.Tensor,
        pan_groove_ids: torch.Tensor | None,
        pfr: torch.Tensor,
        mhc_class: str,
        *,
        unique_pan_groove_ids: torch.Tensor | None = None,
        allele_indices: torch.Tensor | None = None,
        allele_groups: list[tuple[int, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        unique_pocket_ids = (
            unique_pan_groove_ids.index_select(1, self.pocket_slot_idx)
            if unique_pan_groove_ids is not None
            else None
        )
        pocket_ids = (
            pan_groove_ids.index_select(1, self.pocket_slot_idx)
            if (pan_groove_ids is not None and unique_pocket_ids is None)
            else None
        )
        cls_idx = 0 if mhc_class == "I" else 1
        cont_net = self.len_cont_net if self.continuous_length_encoder else None
        cont_lin = self.len_cont_linear if self.continuous_length_encoder else None
        if self.shared_factor:
            return self.by_class[mhc_class](
                core_aa_ids,
                pocket_ids,
                pfr,
                shared_u=self.shared_pep_u,
                shared_v=self.shared_mhc_v,
                shared_pb=self.shared_pep_bias,
                shared_mb=self.shared_mhc_bias,
                shared_linear=self.shared_linear_energy,
                len_u=self.len_u[cls_idx],
                len_bias=self.len_bias[cls_idx],
                len_linear=self.len_linear,
                len_cont_net=cont_net,
                len_cont_linear=cont_lin,
                cls_idx=cls_idx,
                unique_pocket_ids=unique_pocket_ids,
                allele_indices=allele_indices,
                allele_groups=allele_groups,
            )
        return self.by_class[mhc_class](
            core_aa_ids,
            pocket_ids,
            pfr,
            len_cont_net=cont_net,
            len_cont_linear=cont_lin,
            cls_idx=cls_idx,
            unique_pocket_ids=unique_pocket_ids,
            allele_indices=allele_indices,
            allele_groups=allele_groups,
        )


class IMGTPocketAlleleEncoder(nn.Module):
    """Direct 46-slot 3D IMGT pocket allele encoder (unblurred residual onto `pocket_vec`).

    Replaces scaffold-dominated global pooling with exact 3D peptide-contacting residue
    identities on `mhcseqs.IMGT_PAN_CLASS_POCKET_SLOTS`. Zero-init final projection yields
    exact `0.0` step-0 warm-start perturbation with immediate `O(1)` step-1 gradients.
    """

    pocket_slot_idx: torch.Tensor

    def __init__(
        self,
        d_model: int,
        *,
        d_aa: int = 16,
        dropout: float = 0.1,
        pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION46,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_aa = int(d_aa)
        self.pocket_slot_scheme = str(pocket_slot_scheme)
        pocket_idx = torch.tensor(
            canonical_pocket_slot_indices(self.pocket_slot_scheme), dtype=torch.long
        )
        self.n_pocket_slots = int(pocket_idx.numel())
        self.register_buffer("pocket_slot_idx", pocket_idx, persistent=False)
        self.pocket_aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, self.d_aa)
        in_dim = self.n_pocket_slots * self.d_aa + 2
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
        )
        mlp_out = cast(nn.Linear, self.mlp[-1])
        nn.init.zeros_(mlp_out.weight)
        nn.init.zeros_(mlp_out.bias)

    def forward(self, pan_groove_ids: torch.Tensor, mhc_class: str) -> torch.Tensor:
        """pan_groove_ids: (202,) or (B, 202) -> (d_model,) or (B, d_model)."""
        single = pan_groove_ids.dim() == 1
        ids = pan_groove_ids.unsqueeze(0) if single else pan_groove_ids
        pocket_ids = ids.index_select(1, self.pocket_slot_idx)
        emb = self.pocket_aa_emb(pocket_ids).reshape(ids.size(0), -1)
        cls_oh = emb.new_zeros((ids.size(0), 2))
        cls_oh[:, 0 if mhc_class == "I" else 1] = 1.0
        out = self.mlp(torch.cat([emb, cls_oh], dim=-1))
        return out.squeeze(0) if single else out


class IMGTPocketScalarOffset(nn.Module):
    """Zero-init unblurred 46-slot IMGT pocket allele scalar offset.

    Used to absorb allele-specific non-thermodynamic base-rate shifts in MS elution
    (`elution_mhc_abundance_pocket`) and qualitative/HT yeast-display binding
    (`qual_binding_allele_offset`) so those assays transfer pure within-allele motif
    ranking into `pmhc_binding` without warping calibrated quantitative `IC50` intercepts.
    """

    pocket_slot_idx: torch.Tensor

    def __init__(
        self,
        *,
        d_aa: int = 8,
        d_hidden: int = 64,
        dropout: float = 0.1,
        pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION46,
    ):
        super().__init__()
        self.d_aa = int(d_aa)
        self.d_hidden = int(d_hidden)
        self.pocket_slot_scheme = str(pocket_slot_scheme)
        pocket_idx = torch.tensor(
            canonical_pocket_slot_indices(self.pocket_slot_scheme), dtype=torch.long
        )
        self.n_pocket_slots = int(pocket_idx.numel())
        self.register_buffer("pocket_slot_idx", pocket_idx, persistent=False)
        self.pocket_aa_emb = nn.Embedding(IMGT_AA_VOCAB_SIZE, self.d_aa)
        in_dim = self.n_pocket_slots * self.d_aa + 2
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_hidden, 1),
        )
        mlp_out = cast(nn.Linear, self.mlp[-1])
        nn.init.zeros_(mlp_out.weight)
        nn.init.zeros_(mlp_out.bias)

    def forward(self, pan_groove_ids: torch.Tensor, mhc_class: str) -> torch.Tensor:
        """pan_groove_ids: (202,) or (B, 202) -> scalar or (B,)."""
        single = pan_groove_ids.dim() == 1
        ids = pan_groove_ids.unsqueeze(0) if single else pan_groove_ids
        pocket_ids = ids.index_select(1, self.pocket_slot_idx)
        emb = self.pocket_aa_emb(pocket_ids).reshape(ids.size(0), -1)
        cls_oh = emb.new_zeros((ids.size(0), 2))
        cls_oh[:, 0 if mhc_class == "I" else 1] = 1.0
        out = self.mlp(torch.cat([emb, cls_oh], dim=-1)).squeeze(-1)
        return out.squeeze(0) if single else out


def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale backward gradient without custom autograd.Function (torch.compile / Inductor safe)."""
    s = float(scale)
    if s == 1.0:
        return x
    if s == 0.0:
        return x.detach()
    return s * x + (1.0 - s) * x.detach()


class _PocketTaskReadout(nn.Module):
    """Lightweight zero-init per-task readout over shared `9 x S` IMGT contact features."""

    def __init__(
        self,
        in_dim: int,
        mhc_classes: tuple[str, ...] = ("I", "II"),
        *,
        d_hidden: int = 96,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.shared_linear = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.shared_linear.weight)
        nn.init.zeros_(self.shared_linear.bias)
        self.by_class = nn.ModuleDict()
        for cls in mhc_classes:
            lin = nn.Linear(in_dim, 1)
            mlp = nn.Sequential(
                nn.Linear(in_dim, d_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, d_hidden // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_hidden // 2, 1),
            )
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            mlp_out = cast(nn.Linear, mlp[-1])
            nn.init.zeros_(mlp_out.weight)
            nn.init.zeros_(mlp_out.bias)
            self.by_class[cls] = nn.ModuleDict({"linear": lin, "mlp": mlp})

    def forward(self, flat: torch.Tensor, mhc_class: str) -> torch.Tensor:
        head = cast(nn.ModuleDict, self.by_class[mhc_class])
        return (
            self.shared_linear(flat).squeeze(-1)
            + head["linear"](flat).squeeze(-1)
            + head["mlp"](flat).squeeze(-1)
        )


class UnifiedPocketBilinearBasis(nn.Module):
    """Single shared pan-class IMGT-46 pocket basis feeding affinity, stability, and elution.

    Replaces three independent `DirectPocketBilinearHead` tables (`767k` params) with ONE
    shared `(pep_u, mhc_v)` factorizer (`~310k` params total, `-59%`) modulated by chain
    topology (`same_chain`: `1` for MHC-I single chain, `0` for MHC-II heterodimer). Computes
    the `9 x 46` bilinear contact matrix ONCE per batch bucket and fans out to three compact
    task readouts (`affinity`, `stability`, `elution`) with configurable `elution` gradient
    scaling so MS elution sharpens rare-allele MHC pocket embeddings without drowning IC50.
    """

    pocket_slot_idx: torch.Tensor
    _p9_idx: torch.Tensor
    _anchor_slots: torch.Tensor
    _s_idx: torch.Tensor

    def __init__(
        self,
        mhc_classes: tuple[str, ...] = ("I", "II"),
        *,
        d_rank: int = 32,
        d_hidden: int = 96,
        dropout: float = 0.15,
        pocket_slot_scheme: str = POCKET_SLOT_SCHEME_UNION46,
        elution_basis_grad_scale: float = 0.25,
        class_aa_residual: bool = False,
    ) -> None:
        super().__init__()
        self.mhc_classes = tuple(mhc_classes)
        self.d_rank = int(d_rank)
        self.d_hidden = int(d_hidden)
        self.pocket_slot_scheme = str(pocket_slot_scheme)
        self.elution_basis_grad_scale = float(elution_basis_grad_scale)
        self.class_aa_residual = bool(class_aa_residual)

        pocket_idx = torch.tensor(
            canonical_pocket_slot_indices(self.pocket_slot_scheme), dtype=torch.long
        )
        self.n_pep = 9
        self.n_pocket_slots = int(pocket_idx.numel())
        self.register_buffer("pocket_slot_idx", pocket_idx, persistent=False)
        self.register_buffer(
            "_p9_idx", torch.arange(9, dtype=torch.long).unsqueeze(0), persistent=False
        )
        self.register_buffer(
            "_anchor_slots",
            torch.tensor([[0, 1, 2, 3, 5, 6, 7, 8]], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_s_idx",
            torch.arange(self.n_pocket_slots, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        # Shared pan-class peptide & IMGT-46 MHC contact factor tables
        self.shared_pep_u = nn.Parameter(
            torch.randn(self.n_pep, IMGT_AA_VOCAB_SIZE, self.d_rank) * 0.1
        )
        self.shared_mhc_v = nn.Parameter(
            torch.randn(self.n_pocket_slots, IMGT_AA_VOCAB_SIZE, self.d_rank) * 0.1
        )
        self.shared_pep_bias = nn.Parameter(torch.zeros(self.n_pep, IMGT_AA_VOCAB_SIZE))
        self.shared_mhc_bias = nn.Parameter(torch.zeros(self.n_pocket_slots, IMGT_AA_VOCAB_SIZE))

        # Zero-init chain-topology modulation (0=separate chains MHC-II, 1=same chain MHC-I)
        self.topo_pep_u = nn.Parameter(torch.zeros(2, self.n_pep, self.d_rank))
        self.topo_mhc_v = nn.Parameter(torch.zeros(2, self.n_pocket_slots, self.d_rank))
        if self.class_aa_residual:
            # Zero-init per-class amino-acid residual factors (shared + delta_class): preserves
            # Class-I (closed A-F groove) vs Class-II (open P1/P4/P6/P9 groove) pocket chemistry
            # without colliding AA factors while keeping pan-class transfer in shared_pep_u/mhc_v.
            self.cls_pep_u = nn.Parameter(
                torch.zeros(2, self.n_pep, IMGT_AA_VOCAB_SIZE, self.d_rank)
            )
            self.cls_mhc_v = nn.Parameter(
                torch.zeros(2, self.n_pocket_slots, IMGT_AA_VOCAB_SIZE, self.d_rank)
            )
            self.cls_pep_bias = nn.Parameter(torch.zeros(2, self.n_pep, IMGT_AA_VOCAB_SIZE))
            self.cls_mhc_bias = nn.Parameter(
                torch.zeros(2, self.n_pocket_slots, IMGT_AA_VOCAB_SIZE)
            )

        # Shared allele x peptide-length preference (7 buckets: <=8, 9, 10, 11, 12, 13, 14+)
        self.len_u = nn.Parameter(torch.randn(2, 7, self.d_rank) * 0.1)
        self.len_bias = nn.Parameter(torch.zeros(2, 7))
        self.len_linear = nn.Linear(self.n_pocket_slots, 1)
        nn.init.zeros_(self.len_linear.weight)
        nn.init.zeros_(self.len_linear.bias)

        in_dim = self.n_pep * self.n_pocket_slots + 3
        self.task_readouts = nn.ModuleDict(
            {
                task: _PocketTaskReadout(
                    in_dim,
                    self.mhc_classes,
                    d_hidden=self.d_hidden,
                    dropout=dropout,
                )
                for task in ("affinity", "stability", "elution")
            }
        )
        self.task_bias_scale = nn.ParameterDict(
            {
                "affinity": nn.Parameter(torch.tensor(1.0)),
                "stability": nn.Parameter(torch.tensor(0.0)),
                "elution": nn.Parameter(torch.tensor(0.0)),
            }
        )
        self.task_len_scale = nn.ParameterDict(
            {
                "affinity": nn.Parameter(torch.tensor(1.0)),
                "stability": nn.Parameter(torch.tensor(0.0)),
                "elution": nn.Parameter(torch.tensor(0.5)),
            }
        )

    def _compute_shared_contacts(
        self,
        core_aa_ids: torch.Tensor,
        pan_groove_ids: torch.Tensor | None,
        pfr: torch.Tensor,
        mhc_class: str,
        *,
        same_chain: bool | None = None,
        unique_pan_groove_ids: torch.Tensor | None = None,
        allele_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, length = core_aa_ids.shape
        dev = core_aa_ids.device
        topo_id = 1 if (same_chain if same_chain is not None else mhc_class == "I") else 0
        cls_idx = 0 if mhc_class == "I" else 1

        pep_u = self.shared_pep_u + self.topo_pep_u[topo_id].unsqueeze(1)
        mhc_v = self.shared_mhc_v + self.topo_mhc_v[topo_id].unsqueeze(1)
        pep_bias_tbl = self.shared_pep_bias
        mhc_bias_tbl = self.shared_mhc_bias
        if self.class_aa_residual:
            pep_u = pep_u + self.cls_pep_u[cls_idx]
            mhc_v = mhc_v + self.cls_mhc_v[cls_idx]
            pep_bias_tbl = pep_bias_tbl + self.cls_pep_bias[cls_idx]
            mhc_bias_tbl = mhc_bias_tbl + self.cls_mhc_bias[cls_idx]

        if length == 9:
            p_idx = self._p9_idx.expand(bsz, -1)
            u = pep_u[p_idx, core_aa_ids]
            pb = pep_bias_tbl[p_idx, core_aa_ids].sum(-1)
        else:
            anchor_pos = [
                0,
                min(1, length - 1),
                min(2, length - 1),
                min(3, length - 1),
                max(0, length - 4),
                max(0, length - 3),
                max(0, length - 2),
                length - 1,
            ]
            anchor_ids = core_aa_ids[:, anchor_pos]
            a_slots = self._anchor_slots
            u_anch = pep_u[a_slots, anchor_ids]
            pb_anch = pep_bias_tbl[a_slots, anchor_ids]
            if length >= 9:
                mid_ids = core_aa_ids[:, 4 : length - 4]
            elif length == 8:
                mid_ids = core_aa_ids[:, 3:5]
            else:
                mid_ids = core_aa_ids
            u_mid = pep_u[4, mid_ids].mean(dim=1, keepdim=True)
            pb_mid = pep_bias_tbl[4, mid_ids].mean(dim=1)
            u = torch.cat([u_anch[:, :4], u_mid, u_anch[:, 4:]], dim=1)
            pb = pb_anch.sum(-1) + pb_mid

        inv_sqrt_r = 1.0 / math.sqrt(self.d_rank)
        use_unique = unique_pan_groove_ids is not None and allele_indices is not None
        if use_unique:
            unique_pocket_ids = unique_pan_groove_ids.index_select(1, self.pocket_slot_idx)
            u_cnt = unique_pocket_ids.size(0)
            s_idx_u = self._s_idx.expand(u_cnt, -1)
            v_u = mhc_v[s_idx_u, unique_pocket_ids]
            mb = mhc_bias_tbl[s_idx_u, unique_pocket_ids].sum(-1).index_select(0, allele_indices)
            e_mat = torch.bmm(u, v_u.index_select(0, allele_indices).transpose(1, 2)) * inv_sqrt_r
        else:
            assert pan_groove_ids is not None
            pocket_ids = pan_groove_ids.index_select(1, self.pocket_slot_idx)
            s_idx = self._s_idx.expand(bsz, -1)
            v = mhc_v[s_idx, pocket_ids]
            mb = mhc_bias_tbl[s_idx, pocket_ids].sum(-1)
            e_mat = torch.bmm(u, v.transpose(1, 2)) * inv_sqrt_r

        flat = torch.cat([e_mat.reshape(bsz, -1), pfr.to(dtype=u.dtype)], dim=-1)
        base_bias = pb + mb

        pep_len = torch.round(torch.expm1(pfr[:, 2].float())).long()
        l_bucket = (pep_len - 8).clamp(min=0, max=6).to(device=dev)
        lu_cls = self.len_u[cls_idx]
        lb_cls = self.len_bias[cls_idx]
        if use_unique:
            e_len_u = torch.einsum("lr,usr->uls", lu_cls.to(dtype=v_u.dtype), v_u) * inv_sqrt_r
            len_scores_u = self.len_linear(e_len_u).squeeze(-1)
            len_score = (
                lb_cls[l_bucket].to(dtype=flat.dtype) + len_scores_u[allele_indices, l_bucket]
            )
        else:
            lu = lu_cls[l_bucket].to(dtype=v.dtype)
            e_len = torch.einsum("br,bsr->bs", lu, v) * inv_sqrt_r
            len_score = lb_cls[l_bucket].to(dtype=flat.dtype) + self.len_linear(e_len).squeeze(-1)

        return flat, base_bias, len_score

    def _score_from_shared(
        self,
        task: str,
        flat: torch.Tensor,
        base_bias: torch.Tensor,
        len_score: torch.Tensor,
        mhc_class: str,
    ) -> torch.Tensor:
        if task == "elution" and self.elution_basis_grad_scale != 1.0:
            t_flat = _scale_grad(flat, self.elution_basis_grad_scale)
            t_bias = _scale_grad(base_bias, self.elution_basis_grad_scale)
            t_len = _scale_grad(len_score, self.elution_basis_grad_scale)
        else:
            t_flat, t_bias, t_len = flat, base_bias, len_score
        return (
            self.task_readouts[task](t_flat, mhc_class)
            + self.task_bias_scale[task].to(dtype=t_bias.dtype) * t_bias
            + self.task_len_scale[task].to(dtype=t_len.dtype) * t_len
        )

    def forward_all(
        self,
        core_aa_ids: torch.Tensor,
        pan_groove_ids: torch.Tensor | None,
        pfr: torch.Tensor,
        mhc_class: str,
        *,
        need_affinity: bool = True,
        need_elution: bool = True,
        need_stability: bool = True,
        same_chain: bool | None = None,
        unique_pan_groove_ids: torch.Tensor | None = None,
        allele_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if not (need_affinity or need_elution or need_stability):
            return None, None, None
        flat, base_bias, len_score = self._compute_shared_contacts(
            core_aa_ids,
            pan_groove_ids,
            pfr,
            mhc_class,
            same_chain=same_chain,
            unique_pan_groove_ids=unique_pan_groove_ids,
            allele_indices=allele_indices,
        )
        aff = (
            self._score_from_shared("affinity", flat, base_bias, len_score, mhc_class)
            if need_affinity
            else None
        )
        elut = (
            self._score_from_shared("elution", flat, base_bias, len_score, mhc_class)
            if need_elution
            else None
        )
        stab = (
            self._score_from_shared("stability", flat, base_bias, len_score, mhc_class)
            if need_stability
            else None
        )
        return aff, elut, stab

    def forward_task(
        self,
        task: str,
        core_aa_ids: torch.Tensor,
        pan_groove_ids: torch.Tensor | None,
        pfr: torch.Tensor,
        mhc_class: str,
        *,
        same_chain: bool | None = None,
        unique_pan_groove_ids: torch.Tensor | None = None,
        allele_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flat, base_bias, len_score = self._compute_shared_contacts(
            core_aa_ids,
            pan_groove_ids,
            pfr,
            mhc_class,
            same_chain=same_chain,
            unique_pan_groove_ids=unique_pan_groove_ids,
            allele_indices=allele_indices,
        )
        return self._score_from_shared(task, flat, base_bias, len_score, mhc_class)
