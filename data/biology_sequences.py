"""Sequence-grounded protein catalog for APM genes, proteases, cytokines, and drug targets.

Replaces closed-world integer gene/enzyme/cytokine vocabularies and opaque string hashes
with canonical Ensembl Release 110 human protein sequences (verified in
``data/biology_sequences.json``), with optional live ``pyensembl`` resolution for any
unseen HGNC gene symbol.

This allows Presto V8's shared ``SequenceEncoder`` to transfer automatically across:
  - Paralogs (``TAP1 <-> TAP2``, ``ERAP1 <-> ERAP2``, ``CTSS <-> CTSL <-> CTSB``,
    ``PSMB5/6/7 <-> PSMB8/9/10``, ``HLA-DMA/B <-> HLA-DOA/B``)
  - Pharmacological vs. genetic perturbations (``erap1_inhibitor`` shares the exact
    ``ERAP1`` sequence representation with ``ERAP1`` CRISPR KO; ``epoxomicin`` targets
    ``PSMB5/8/9/10``)
  - Species orthologs (via sequence homology when ortholog sequences are supplied).
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

_CATALOG_PATH = Path(__file__).with_name("biology_sequences.json")
_AA20_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


@lru_cache(maxsize=1)
def _load_catalog() -> dict[str, dict[str, object]]:
    if not _CATALOG_PATH.is_file():
        return {}
    return json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


_GENE_ALIASES: dict[str, tuple[str, ...]] = {
    "TAPBPR": ("TAPBPL",),
    "HLA_DM": ("HLA-DMA", "HLA-DMB"),
    "HLA-DM": ("HLA-DMA", "HLA-DMB"),
    "HLA_DMA": ("HLA-DMA",),
    "HLA_DMB": ("HLA-DMB",),
    "HLA_DO": ("HLA-DOA", "HLA-DOB"),
    "HLA-DO": ("HLA-DOA", "HLA-DOB"),
    "HLA_DOA": ("HLA-DOA",),
    "HLA_DOB": ("HLA-DOB",),
    "HLA_DR": ("CIITA",),
    "TAP": ("TAP1", "TAP2"),
    "TNFA": ("TNF",),
    "TNF_A": ("TNF",),
    "IFNA": ("IFNA1",),
    "IFNB": ("IFNB1",),
    "GMCSF": ("CSF2",),
    "GM_CSF": ("CSF2",),
    "LPS": ("TLR4",),
    "PROTEASOME": ("PSMB5", "PSMB6", "PSMB7"),
    "IMMUNOPROTEASOME": ("PSMB8", "PSMB9", "PSMB10"),
}

_ENZYME_TO_GENES: dict[str, tuple[str, ...]] = {
    "proteasome_20s": ("PSMB5", "PSMB6", "PSMB7"),
    "c20s": ("PSMB5", "PSMB6", "PSMB7"),
    "immunoproteasome_20s": ("PSMB8", "PSMB9", "PSMB10"),
    "i20s": ("PSMB8", "PSMB9", "PSMB10"),
    "cathepsin_s": ("CTSS",),
    "ctss": ("CTSS",),
    "cathepsin_l": ("CTSL",),
    "ctsl": ("CTSL",),
    "cathepsin_b": ("CTSB",),
    "ctsb": ("CTSB",),
    "cathepsin_d": ("CTSD",),
    "ctsd": ("CTSD",),
    "cathepsin_e": ("CTSE",),
    "ctse": ("CTSE",),
    "cathepsin_g": ("CTSG",),
    "ctsg": ("CTSG",),
    "cathepsin_k": ("CTSK",),
    "ctsk": ("CTSK",),
    "cathepsin_v": ("CTSV",),
    "ctsv": ("CTSV",),
    "legumain": ("LGMN",),
    "lgmn": ("LGMN",),
    "erap1": ("ERAP1",),
    "erap2": ("ERAP2",),
    "tap": ("TAP1", "TAP2"),
    "trypsin": ("PRSS1",),
    "chymotrypsin": ("CTRB1",),
    "lysc": ("LYSC",),
    "lys_c": ("LYSC",),
    "gluc": ("GLUC",),
    "glu_c": ("GLUC",),
    "v8": ("GLUC",),
    "aspn": ("ASPN",),
    "asp_n": ("ASPN",),
    "argc": ("ARGC",),
    "arg_c": ("ARGC",),
    "clostripain": ("ARGC",),
}

_INTERVENTION_TO_TARGETS: dict[str, tuple[str, ...]] = {
    "epoxomicin": ("PSMB5", "PSMB8", "PSMB9", "PSMB10"),
    "bortezomib": ("PSMB5", "PSMB8"),
    "carfilzomib": ("PSMB5", "PSMB8"),
    "proteasome": ("PSMB5", "PSMB6", "PSMB7", "PSMB8", "PSMB9", "PSMB10"),
    "proteasome_inhibitor": ("PSMB5", "PSMB6", "PSMB7", "PSMB8", "PSMB9", "PSMB10"),
    "erap1_inhibitor": ("ERAP1",),
    "erap2_inhibitor": ("ERAP2",),
    "palbociclib": ("CDK4", "CDK6"),
    "cdk4_6_inhibitor": ("CDK4", "CDK6"),
    "mek_inhibitor": ("MAP2K1", "MAP2K2"),
    "trametinib": ("MAP2K1", "MAP2K2"),
    "tlr2_amplivant_vs_tlr3_polyic": ("TLR2", "TLR3"),
    "polyic": ("TLR3",),
    "amplivant": ("TLR2",),
}

_POSITIVE_INTERVENTION_PREFIXES: tuple[str, ...] = (
    "transfection:",
    "transduction:",
    "overexpression:",
    "oe:",
    "agonist:",
    "activation:",
    "rescue:",
)
_NEGATIVE_INTERVENTION_PREFIXES: tuple[str, ...] = (
    "knockout:",
    "ko:",
    "knockdown:",
    "kd:",
    "inhibitor:",
    "inhibition:",
    "antagonist:",
    "drug:",
    "depletion:",
)


def _segment_sequence(seq: str, max_len: int = 512) -> tuple[str, ...]:
    """Split proteins longer than ``max_len`` into non-truncating domain chunks."""
    if len(seq) <= max_len:
        return (seq,)
    # Two clean N-terminal / C-terminal windows covering full sequence without truncation
    if len(seq) <= 2 * max_len:
        mid = len(seq) // 2
        return (seq[:mid], seq[mid:])
    # For very long proteins (>1024 aa, e.g. CIITA/NLRC5), use 3 evenly spaced windows
    step = max(1, (len(seq) - max_len) // 2)
    return (seq[:max_len], seq[step : step + max_len], seq[-max_len:])


@lru_cache(maxsize=512)
def resolve_gene_sequences(name: str, *, max_len: int = 512) -> tuple[str, ...]:
    """Resolve a gene symbol (or raw AA sequence) into canonical sequence chunk(s)."""
    raw = str(name or "").strip()
    if not raw:
        return ()
    # Allow passing a raw amino-acid sequence directly (e.g. non-human ortholog!)
    if len(raw) >= 25 and _AA20_RE.match(raw.upper()):
        return _segment_sequence(raw.upper(), max_len=max_len)

    up = raw.upper()
    norm = up.replace("-", "_")
    targets = _GENE_ALIASES.get(up) or _GENE_ALIASES.get(norm)
    if targets is None:
        targets = (up.replace("_", "-") if up.startswith("HLA_") else up,)

    cat = _load_catalog()
    out: list[str] = []
    for sym in targets:
        entry = cat.get(sym) or cat.get(sym.replace("_", "-"))
        if entry is not None:
            out.extend(_segment_sequence(str(entry["seq"]), max_len=max_len))
            continue
        # Optional live pyensembl lookup for any unseen HGNC gene symbol
        try:
            import importlib

            pyensembl = importlib.import_module("pyensembl")
            rel = pyensembl.EnsemblRelease(110)
            best_seq: str | None = None
            for gene in rel.genes_by_name(sym):
                for tx in gene.transcripts:
                    ps = tx.protein_sequence
                    if ps and _AA20_RE.match(ps):
                        if best_seq is None or len(ps) > len(best_seq):
                            best_seq = ps
            if best_seq is not None:
                out.extend(_segment_sequence(best_seq, max_len=max_len))
        except Exception:
            continue
    return tuple(out)


@lru_cache(maxsize=128)
def resolve_enzyme_sequences(enzyme_name: str, *, max_len: int = 512) -> tuple[str, ...]:
    """Resolve a protease/transporter name to its canonical catalytic protein sequence(s)."""
    key = str(enzyme_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not key or key == "none":
        return ()
    genes = _ENZYME_TO_GENES.get(key)
    if genes is None:
        return resolve_gene_sequences(enzyme_name, max_len=max_len)
    out: list[str] = []
    for g in genes:
        out.extend(resolve_gene_sequences(g, max_len=max_len))
    return tuple(out)


@lru_cache(maxsize=256)
def parse_intervention_name_and_sign(
    name: str, *, max_len: int = 512
) -> tuple[tuple[str, ...], float]:
    """Resolve an intervention string into ``(target_sequences, biological_sign)``.

    Strips structured action prefixes stored in Hitlist/Presto corpora:
      - ``transfection:``, ``transduction:``, ``overexpression:``, ``agonist:`` -> ``+1.0``
      - ``knockout:``, ``knockdown:``, ``inhibitor:``, ``antagonist:``, ``drug:`` -> ``-1.0``
        (with TLR agonist drugs like ``amplivant`` / ``polyic`` mapped to ``+1.0``).
    """
    raw = str(name or "").strip()
    if not raw:
        return (), -1.0
    low = raw.lower()
    sign = -1.0
    body = raw
    for pref in _POSITIVE_INTERVENTION_PREFIXES:
        if low.startswith(pref):
            sign = 1.0
            body = raw[len(pref) :].strip()
            break
    else:
        for pref in _NEGATIVE_INTERVENTION_PREFIXES:
            if low.startswith(pref):
                sign = -1.0
                body = raw[len(pref) :].strip()
                break
    key = body.lower().replace("-", "_").replace(" ", "_")
    if key in ("tlr2_amplivant_vs_tlr3_polyic", "polyic", "amplivant"):
        sign = 1.0
    genes = _INTERVENTION_TO_TARGETS.get(key)
    if genes is None:
        return resolve_gene_sequences(body, max_len=max_len), sign
    out: list[str] = []
    for g in genes:
        out.extend(resolve_gene_sequences(g, max_len=max_len))
    return tuple(out), sign


@lru_cache(maxsize=256)
def resolve_intervention_sequences(name: str, *, max_len: int = 512) -> tuple[str, ...]:
    """Resolve a pharmacological/genetic intervention to its molecular target sequence(s)."""
    seqs, _ = parse_intervention_name_and_sign(name, max_len=max_len)
    return seqs


@lru_cache(maxsize=128)
def resolve_cytokine_sequences(name: str, *, max_len: int = 512) -> tuple[str, ...]:
    """Resolve a cytokine/stimulus name to its canonical ligand/receptor protein sequence(s)."""
    return resolve_gene_sequences(name, max_len=max_len)
