"""4-domain MHC ectodomain resolution and category-to-sequence effector receptor lookups.

Turns human-friendly biological names (e.g. ``"HLA-A*02:01"``, ``"HLA-DRB1*01:01"``,
``"CD8"``, ``"CD4"``, ``"NKG2A"``, ``"KIR3DS1"``, ``"LILRB1"``, ``"mouse_CD8"``) into
canonical amino-acid sequences so Presto's neural modules operate strictly on protein
sequence physics — never hardcoded mammalian species or receptor enums.

Every vertebrate MHC ectodomain is represented uniformly by four Ig/groove domains:
  - Class I:  ``(groove1=α1, groove2=α2, stalk1=α3, stalk2=β2m)``
  - Class II: ``(groove1=α1, groove2=β1, stalk1=α2, stalk2=β2)``
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any

from .modular import MHCInput, sequence

# Canonical mature B2M sequences (99 aa human/mouse, 98 aa chicken) for fast fallback
# when mhcseqs B2M lookup is missing a species alias.
_CANONICAL_B2M_BY_SPECIES: dict[str, str] = {
    "homo sapiens": (
        "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
    ),
    "mus musculus": (
        "IQKTPQIQVYSRHPPENGKPNILNCYVTQFHPPHIEIQMLKNGKKIPKVEMSDMSFSKDWSFYILAHTEFTPTETDTYACRVKHASMAEPKTVYWDRDM"
    ),
    "gallus gallus": (
        "DLTPKVQVYSRFPASAGTKNVLNCFAAGFHPPKISITLMKDGVPMEGAQYSDMSFNDDWTFQRLVHADFTPSSGSTYACKVEHETLKEPQVYKWDPEF"
    ),
}

# Verified UniProt canonical extracellular ligand-binding domain sequences (SignalP-stripped,
# <= 200 aa each so they encode cleanly through SequenceEncoder).
_RECEPTOR_SEQUENCES: dict[str, dict[str, str]] = {
    "human_cd8a": {
        "uniprot": "P01732",
        "species": "Homo sapiens",
        "seq": (
            "SQFRVSPLDRTWNLGETVELKCQVLLSNPTSGCSWLFQPRGAAASPTFLLYLSQNKPKAAEGLDTQRFSGKRLGDTFVLT"
            "LSDFRRENEGYYFCSALSNSIMYFSHFVPVFLPAKPTTTPAPRPPTPAPTIASQPLSLRPEACRPAAGGAVHTRGLDFACD"
        ),
    },
    "human_cd8b": {
        "uniprot": "P10966",
        "species": "Homo sapiens",
        "seq": (
            "LQQTPAYIKVQTNKMVMLSCEAKISLSNMRIYWLRQRQAPSSDSHHEFLALWDSAKGTIHGEEVEQEKIAVFRDASRFIL"
            "NLTSVKPEDSGIYFCMIVGSPELTFGKGTQLSVVDFLPTTAQPTKKSTLKKRVCRLPRPETQKGPLCSP"
        ),
    },
    "human_cd4": {
        "uniprot": "P01730",
        "species": "Homo sapiens",
        "seq": (
            "KKVVLGKKGDTVELTCTASQKKSIQFHWKNSNQIKILGNQGSFLTKGPSKLNDRADSRRSLWDQGNFPLIIKNLKIEDSD"
            "TYICEVEDQKEEVQLLVFGLTANSDTHLLQGQSLTLTLESPPGSSPSVQCRSPRGKNIQGGKTLSVSQLELQDSGTWTCT"
            "VLQNQKKVEFKIDIVVLAFQKASSIVYKKEGEQVEFSFPL"
        ),
    },
    "human_cd94": {
        "uniprot": "Q13241",
        "species": "Homo sapiens",
        "seq": (
            "KNSFTKLSIEPAFTPGPNIELQKDSDCCSCQEKWVGYRCNCYFISSEQKTWNESRHLCASQKSSLLQLQNTDELDFMSSS"
            "QQFYWIGLSYSEEHTAWLWENGSALSQYLFPSFETFNTKNCIAYNPNGNALDESCEDKNRYICKQQLI"
        ),
    },
    "human_nkg2a": {
        "uniprot": "P26715",
        "species": "Homo sapiens",
        "seq": (
            "PSTLIQRHNNSSLNTRTQKARHCGHCPEEWITYSNSCYYIGKERRTWEESLLACTSKNSSLLSIDNEEEMKFLSIISPSS"
            "WIGVFRNSSHHPWVTMNGLAFKHEIKDSDNAELNCAVLQVNRLKSAQCGSSIIYHCKHKL"
        ),
    },
    "human_nkg2c": {
        "uniprot": "P26717",
        "species": "Homo sapiens",
        "seq": (
            "IPFLEQNNFSPNTRTQKARHCGHCPEEWITYSNSCYYIGKERRTWEESLLACTSKNSSLLSIDNEEEMKFLASILPSSWI"
            "GVFRNSSHHPWVTINGLAFKHKIKDSDNAELNCAVLQVNRLKSAQCGSSMIYHCKHKL"
        ),
    },
    "human_kir3ds1": {
        "uniprot": "Q14943",
        "species": "Homo sapiens",
        "seq": (
            "HMGGQDKPFLSAWPSAVVPRGGHVTLRCHYRHRFNNFMLYKEDRIHVPIFHGRIFQEGFNMSPVTTAHAGNYTCRGSHPH"
            "SPTGWSAPSNPMVIMVTGNHRKPSLLAHPGPLVKSGERVILQCWSDIMFEHFFLHREWISKDPSRLVGQIHDGVSKANFS"
            "IGSMMRALAGTYRCYGSVTHTPYQLSAPSDPLDIVVTGLY"
        ),
    },
    "human_lilrb1": {
        "uniprot": "Q8NHL6",
        "species": "Homo sapiens",
        "seq": (
            "GHLPKPTLWAEPGSVITQGSPVTLRCQGGQETQEYRLYREKKTALWITRIPQELVKKGQFPIPSITWEHAGRYRCYYGSD"
            "TAGRSESSDPLELVVTGAYIKPTLSAQPSPVVNSGGNVILQCDSQVAFDGFSLCKEGEDEHPQCLNSQPHARGSSRAIFS"
            "VGPVSPSRRWWYRCYAYDSNSPYEWSLPSDLLELLVLGVS"
        ),
    },
    "human_lag3": {
        "uniprot": "P18627",
        "species": "Homo sapiens",
        "seq": (
            "LQPGAEVPVVWAQEGAPAQLPCSPTIPLQDLSLLRRAGVTWQHQPDSGPPAAAPGHPLAPGPHPAAPSSWGPRPRRYTVL"
            "SVGPGGLRSGRLPLQPRVQLDERGRQRGDFSLWLRPARRADAGEYRAAVHLRDRALSCRLRLRLGQASMTASPPGSLRAS"
            "DWVILNCSFSRPDRPASVHWFRNRGQGRVPVRESPHHHLA"
        ),
    },
    "mouse_cd8a": {
        "uniprot": "P01731",
        "species": "Mus musculus",
        "seq": (
            "KPQAPELRIFPKKMDAELGQKVDLVCEVLGSVSQGCSWLFQNSSSKLPQPTFVVYMASSHNKITWDEKLNSSKLFSAMRD"
            "TNNKYVLTLNKFSKENEGYYFCSVISNSVMYFSSVVPVLQKVNSTTTKPVLRTPSPVHPTGTSQPQRPEDCRPRGSVKGT"
            "GLDFACDIY"
        ),
    },
    "mouse_cd8b": {
        "uniprot": "P10300",
        "species": "Mus musculus",
        "seq": (
            "LIQTPSSLLVQTNHTAKMSCEVKSISKLTSIYWLRERQDPKDKYFEFLASWSSSKGVLYGESVDKKRNIILESSDSRRPF"
            "LSIMNVKPEDSDFYFCATVGSPKMVFGTGTKLTVVDVLPTTAPTKKTTLKMKKKKQCPFPHPETQKGLTCSLTT"
        ),
    },
    "mouse_cd4": {
        "uniprot": "P06332",
        "species": "Mus musculus",
        "seq": (
            "KTLVLGKEGESAELPCESSQKKITVFTWKFSDQRKILGQHGKGVLIRGGSPSQFDRFDSKKGAWEKGSFPLIINKLKMED"
            "SQTYICELENRKEEVELWVFKVTFSPGTSLLQGQSLTLTLDSNSKVSNPLTECKHKKGKVVSGSKVLSMSNLRVQDSDFW"
            "NCTVTLDQKKNWFGMTLSVLGFQSTAITAYKSEGESAEFS"
        ),
    },
}


@dataclass(frozen=True)
class ReceptorInput:
    """Sequence-grounded effector/coreceptor or innate MHC-binding receptor input.

    ``chain1`` and ``chain2`` are canonical extracellular amino-acid sequences (``None``
    for ``coreceptor_independent``, e.g., DN / γδ / MAIT / Atlantic cod).
    """

    name: str
    chain1: str | None = None
    chain2: str | None = None
    species: str | None = None
    family: str = "custom"
    uniprot_ids: tuple[str, ...] = ()

    def validate(self, max_length: int = 512) -> None:
        if self.chain1 is not None:
            sequence(self.chain1, required=False, max_length=max_length)
        if self.chain2 is not None:
            sequence(self.chain2, required=False, max_length=max_length)


STANDARD_RECEPTOR_BUNDLE: tuple[str, ...] = (
    "CD8",
    "CD4",
    "coreceptor_independent",
    "NKG2A",
    "KIR3DS1",
    "LILRB1",
)

_RECEPTOR_ALIASES: dict[str, tuple[str, str | None, str | None, str]] = {
    # alias -> (canonical_name, chain1_key, chain2_key, family)
    "cd8": ("human_CD8", "human_cd8a", "human_cd8b", "coreceptor"),
    "cd8ab": ("human_CD8", "human_cd8a", "human_cd8b", "coreceptor"),
    "human_cd8": ("human_CD8", "human_cd8a", "human_cd8b", "coreceptor"),
    "cd8aa": ("human_CD8aa", "human_cd8a", "human_cd8a", "coreceptor"),
    "cd4": ("human_CD4", "human_cd4", None, "coreceptor"),
    "human_cd4": ("human_CD4", "human_cd4", None, "coreceptor"),
    "lag3": ("human_LAG3", "human_lag3", None, "coreceptor"),
    "nkg2": ("human_NKG2A_CD94", "human_cd94", "human_nkg2a", "nk_lectin"),
    "nkg2a": ("human_NKG2A_CD94", "human_cd94", "human_nkg2a", "nk_lectin"),
    "nkg2a_cd94": ("human_NKG2A_CD94", "human_cd94", "human_nkg2a", "nk_lectin"),
    "cd94_nkg2a": ("human_NKG2A_CD94", "human_cd94", "human_nkg2a", "nk_lectin"),
    "klrc1": ("human_NKG2A_CD94", "human_cd94", "human_nkg2a", "nk_lectin"),
    "klrc1_klrd1": ("human_NKG2A_CD94", "human_cd94", "human_nkg2a", "nk_lectin"),
    "klrd1_klrc1": ("human_NKG2A_CD94", "human_cd94", "human_nkg2a", "nk_lectin"),
    "nkg2c": ("human_NKG2C_CD94", "human_cd94", "human_nkg2c", "nk_lectin"),
    "nkg2c_cd94": ("human_NKG2C_CD94", "human_cd94", "human_nkg2c", "nk_lectin"),
    "cd94_nkg2c": ("human_NKG2C_CD94", "human_cd94", "human_nkg2c", "nk_lectin"),
    "klrc2": ("human_NKG2C_CD94", "human_cd94", "human_nkg2c", "nk_lectin"),
    "klrc2_klrd1": ("human_NKG2C_CD94", "human_cd94", "human_nkg2c", "nk_lectin"),
    "klrd1_klrc2": ("human_NKG2C_CD94", "human_cd94", "human_nkg2c", "nk_lectin"),
    "kir3ds1": ("human_KIR3DS1", "human_kir3ds1", None, "kir"),
    "lilrb1": ("human_LILRB1", "human_lilrb1", None, "lilr"),
    "ilt2": ("human_LILRB1", "human_lilrb1", None, "lilr"),
    "mouse_cd8": ("mouse_CD8", "mouse_cd8a", "mouse_cd8b", "coreceptor"),
    "mouse_cd8ab": ("mouse_CD8", "mouse_cd8a", "mouse_cd8b", "coreceptor"),
    "mouse_cd8aa": ("mouse_CD8aa", "mouse_cd8a", "mouse_cd8a", "coreceptor"),
    "mouse_cd4": ("mouse_CD4", "mouse_cd4", None, "coreceptor"),
    "none": ("coreceptor_independent", None, None, "independent"),
    "neither": ("coreceptor_independent", None, None, "independent"),
    "independent": ("coreceptor_independent", None, None, "independent"),
    "coreceptor_independent": ("coreceptor_independent", None, None, "independent"),
}

_SPECIES_PREFIX_MAP: dict[str, str] = {
    "human": "human",
    "homo sapiens": "human",
    "hla": "human",
    "mouse": "mouse",
    "mus musculus": "mouse",
    "h2": "mouse",
    "h-2": "mouse",
}


_MHCSEQS_SINGLE_CHAIN_RECEPTORS: dict[str, tuple[str, str, str]] = {
    # alias -> (mhcseqs_gene, canonical_name, family)
    "kir2dl1": ("KIR2DL1", "human_KIR2DL1", "kir"),
    "human_kir2dl1": ("KIR2DL1", "human_KIR2DL1", "kir"),
    "kir2dl2": ("KIR2DL2", "human_KIR2DL2", "kir"),
    "human_kir2dl2": ("KIR2DL2", "human_KIR2DL2", "kir"),
    "kir2dl3": ("KIR2DL3", "human_KIR2DL3", "kir"),
    "human_kir2dl3": ("KIR2DL3", "human_KIR2DL3", "kir"),
    "kir2ds1": ("KIR2DS1", "human_KIR2DS1", "kir"),
    "human_kir2ds1": ("KIR2DS1", "human_KIR2DS1", "kir"),
    "kir2ds2": ("KIR2DS2", "human_KIR2DS2", "kir"),
    "human_kir2ds2": ("KIR2DS2", "human_KIR2DS2", "kir"),
    "kir3dl1": ("KIR3DL1", "human_KIR3DL1", "kir"),
    "human_kir3dl1": ("KIR3DL1", "human_KIR3DL1", "kir"),
    "kir3ds1": ("KIR3DS1", "human_KIR3DS1", "kir"),
    "human_kir3ds1": ("KIR3DS1", "human_KIR3DS1", "kir"),
}

_RECEPTOR_POINT_MUT_RE = re.compile(
    r"^(?P<base>[a-z0-9]+)_(?P<orig>[a-z])(?P<pos>\d+)(?P<mut>[a-z])$"
)


def _lookup_mhcseqs_receptor(
    key: str,
    *,
    species: str | None = None,
) -> ReceptorInput | None:
    """Resolve gene-specific receptors (and verified single-point mutants) from ``mhcseqs``."""
    mut_spec: tuple[str, int, str] | None = None
    lookup_key = key
    if lookup_key not in _MHCSEQS_SINGLE_CHAIN_RECEPTORS:
        m = _RECEPTOR_POINT_MUT_RE.match(key)
        if m and m.group("base") in _MHCSEQS_SINGLE_CHAIN_RECEPTORS:
            lookup_key = m.group("base")
            mut_spec = (
                m.group("orig").upper(),
                int(m.group("pos")),
                m.group("mut").upper(),
            )
        else:
            return None

    gene, canon_name, fam = _MHCSEQS_SINGLE_CHAIN_RECEPTORS[lookup_key]
    sp_q = _SPECIES_PREFIX_MAP.get(str(species or "").strip().lower()) or "human"
    try:
        import mhcseqs

        rec = mhcseqs.lookup_coreceptor(gene, species=sp_q)
    except Exception:  # noqa: BLE001
        rec = None
    if rec is None:
        return None
    seq = _clean_aa(getattr(rec, "ectodomain_sequence", None) or getattr(rec, "sequence", None))
    if not seq:
        return None
    if mut_spec is not None:
        orig_aa, pos_1, mut_aa = mut_spec
        idx = pos_1 - 1
        if idx < 0 or idx >= len(seq) or seq[idx] != orig_aa:
            return None
        seq = seq[:idx] + mut_aa + seq[idx + 1 :]
        canon_name = f"{canon_name}_{orig_aa}{pos_1}{mut_aa}"
    if len(seq) > 512:
        seq = seq[:512]
    acc = getattr(rec, "uniprot_accession", None)
    uniprots = (str(acc),) if acc else ()
    sp_out = str(getattr(rec, "species", "") or "Homo sapiens")
    out = ReceptorInput(
        name=canon_name,
        chain1=seq,
        chain2=None,
        species=sp_out,
        family=fam,
        uniprot_ids=uniprots,
    )
    out.validate()
    return out


def resolve_receptor(
    name: str | ReceptorInput,
    *,
    species: str | None = None,
) -> ReceptorInput:
    """Resolve a friendly receptor/coreceptor name into canonical extracellular AA sequences.

    Examples:
      - ``resolve_receptor("CD8")`` -> human CD8αβ ectodomain (P01732 / P10966)
      - ``resolve_receptor("CD8", species="mouse")`` -> mouse CD8αβ (P01731 / P10300)
      - ``resolve_receptor("NKG2A")`` -> human CD94/NKG2A heterodimer (Q13241 / P26715)
      - ``resolve_receptor("KIR2DL2")`` -> gene-specific human KIR2DL2 via ``mhcseqs``
      - ``resolve_receptor("coreceptor_independent")`` -> ``ReceptorInput(chain1=None)``
    """
    if isinstance(name, ReceptorInput):
        name.validate()
        return name
    raw = str(name).strip().lower().replace("-", "_").replace("/", "_").replace(" ", "_")
    sp_prefix = _SPECIES_PREFIX_MAP.get(str(species or "").strip().lower())
    key = f"{sp_prefix}_{raw}" if (sp_prefix and f"{sp_prefix}_{raw}" in _RECEPTOR_ALIASES) else raw
    # Prefer authoritative gene-specific mhcseqs references for KIR2D/KIR3D genes & verified mutants
    mhcseqs_hit = _lookup_mhcseqs_receptor(key, species=species)
    if mhcseqs_hit is not None:
        return mhcseqs_hit
    if key not in _RECEPTOR_ALIASES:
        supported = ", ".join(sorted(set(_RECEPTOR_ALIASES) | set(_MHCSEQS_SINGLE_CHAIN_RECEPTORS)))
        raise ValueError(
            f"Unknown or unresolved receptor alias {name!r} (species={species!r}). "
            f"Pass a ReceptorInput(name, chain1, chain2) for custom vertebrate sequences "
            f"or choose from: {supported}"
        )
    canon_name, k1, k2, fam = _RECEPTOR_ALIASES[key]
    r1 = _RECEPTOR_SEQUENCES[k1] if k1 is not None else None
    r2 = _RECEPTOR_SEQUENCES[k2] if k2 is not None else None
    uniprots = tuple(x["uniprot"] for x in (r1, r2) if x is not None)
    sp_out = r1["species"] if r1 is not None else None
    out = ReceptorInput(
        name=canon_name,
        chain1=r1["seq"] if r1 is not None else None,
        chain2=r2["seq"] if r2 is not None else None,
        species=sp_out,
        family=fam,
        uniprot_ids=uniprots,
    )
    out.validate()
    return out


def _clean_aa(seq: str | None) -> str | None:
    if not seq:
        return None
    s = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", str(seq).upper())
    return s or None


@lru_cache(maxsize=1)
def _mhcseqs_b2m_index() -> dict[str, str]:
    """Lazily build a species-normalized B2M mature sequence table from mhcseqs."""
    table: dict[str, str] = dict(_CANONICAL_B2M_BY_SPECIES)
    try:
        import mhcseqs

        rows = mhcseqs.load_sequences_dict()
        it = rows.values() if isinstance(rows, dict) else rows
        for row in it:
            if str(row.get("gene", "")).upper() != "B2M":
                continue
            seq = _clean_aa(row.get("mature_sequence") or row.get("sequence"))
            if not seq or len(seq) < 70:
                continue
            for sp_field in ("species", "species_prefix"):
                sp_val = str(row.get(sp_field, "")).strip().lower()
                if sp_val:
                    table.setdefault(sp_val, seq)
    except Exception:
        pass
    return table


def resolve_b2m_sequence(species: str | None = None) -> str:
    """Return canonical mature β2-microglobulin sequence for a vertebrate species."""
    raw_sp = str(species or "Homo sapiens").strip()
    sp = raw_sp.lower()
    alias_map = {
        "human": "homo sapiens",
        "hla": "homo sapiens",
        "mouse": "mus musculus",
        "h-2": "mus musculus",
        "h2": "mus musculus",
        "chicken": "gallus gallus",
        "cattle": "bos taurus",
        "bovine": "bos taurus",
        "pig": "sus scrofa",
        "swine": "sus scrofa",
        "dog": "canis lupus familiaris",
        "canine": "canis lupus familiaris",
        "rhesus": "macaca mulatta",
        "chimp": "pan troglodytes",
    }
    sp_norm = alias_map.get(sp, sp)
    # Prefer mhcseqs >= 2.56.3 curated 288-species vertebrate B2M table first
    try:
        import mhcseqs

        lookup_fn = getattr(mhcseqs, "lookup_b2m", None)
        if callable(lookup_fn):
            for cand in (raw_sp, sp_norm):
                if not cand:
                    continue
                rec = lookup_fn(cand)
                if rec is not None:
                    seq = _clean_aa(
                        getattr(rec, "mature_sequence", None) or getattr(rec, "sequence", None)
                    )
                    if seq and len(seq) >= 70:
                        return seq
    except Exception:  # noqa: BLE001
        pass

    tbl = _mhcseqs_b2m_index()
    if sp_norm in tbl:
        return tbl[sp_norm]
    # Prefix match on genus/species
    for k, v in tbl.items():
        if sp_norm and (k.startswith(sp_norm) or sp_norm.startswith(k)):
            return v
    return _CANONICAL_B2M_BY_SPECIES["homo sapiens"]


@lru_cache(maxsize=1024)
def _locus_ig_fallback(gene: str, mhc_class: str) -> str | None:
    """Resolve same-locus Ig stalk consensus for partial exon-2/3-only IPD submissions."""
    try:
        import mhcseqs

        probes = {
            "HLA-A": "HLA-A*02:01",
            "HLA-B": "HLA-B*07:02",
            "HLA-C": "HLA-C*07:01",
            "HLA-E": "HLA-E*01:01",
            "HLA-F": "HLA-F*01:01",
            "HLA-G": "HLA-G*01:01",
            "HLA-DRA": "HLA-DRA*01:01",
            "HLA-DRB1": "HLA-DRB1*01:01",
            "HLA-DQA1": "HLA-DQA1*01:01",
            "HLA-DQB1": "HLA-DQB1*02:01",
            "HLA-DPA1": "HLA-DPA1*01:03",
            "HLA-DPB1": "HLA-DPB1*04:01",
            "H2-K": "H2-K*b",
            "H2-D": "H2-D*b",
        }
        target = probes.get(gene.upper())
        if target:
            rec = mhcseqs.lookup(target)
            ig = _clean_aa(getattr(rec, "ig_domain", None))
            if ig:
                return ig
        default_probe = "HLA-A*02:01" if mhc_class == "I" else "HLA-DRB1*01:01"
        rec = mhcseqs.lookup(default_probe)
        return _clean_aa(getattr(rec, "ig_domain", None))
    except Exception:
        return None


_ONE_FIELD_ALLELE_RE = re.compile(r"^[A-Za-z0-9-]+[*]\d{1,3}$")
_H2_AB_PAIR_RE = re.compile(r"^H-?2-?AA\*([a-z0-9]+)/H?-?2?-?AB\*([a-z0-9]+)$", re.IGNORECASE)
_H2_EB_PAIR_RE = re.compile(r"^H-?2-?EA\*([a-z0-9]+)/H?-?2?-?EB\*([a-z0-9]+)$", re.IGNORECASE)


def _lookup_mhcseqs_canonical(raw: str) -> tuple[Any, str, str | None]:
    """Lookup an MHC allele in ``mhcseqs`` with auditable canonical fallback.

    Returns ``(record, resolved_name, resolution_note)``.
    """
    import mhcseqs

    s = str(raw).strip()
    try:
        return mhcseqs.lookup(s), s, None
    except Exception as first_err:
        # 1. Monomorphic HLA-E / HLA-G gene shorthand
        up = s.upper()
        if up == "HLA-E":
            return mhcseqs.lookup("HLA-E*01:01"), "HLA-E*01:01", "monomorphic_gene_fallback"
        if up == "HLA-G":
            return mhcseqs.lookup("HLA-G*01:01"), "HLA-G*01:01", "monomorphic_gene_fallback"
        # 2. Mouse H2 Class II heterodimer shorthand (e.g. H2-AA*b/AB*b -> H2-IAb)
        m_ab = _H2_AB_PAIR_RE.match(s)
        if m_ab and m_ab.group(1).lower() == m_ab.group(2).lower():
            cand = f"H2-IA{m_ab.group(1).lower()}"
            return mhcseqs.lookup(cand), cand, "h2_heterodimer_shorthand"
        m_eb = _H2_EB_PAIR_RE.match(s)
        if m_eb and m_eb.group(1).lower() == m_eb.group(2).lower():
            cand = f"H2-IE{m_eb.group(1).lower()}"
            return mhcseqs.lookup(cand), cand, "h2_heterodimer_shorthand"
        # 3. Clean 1-field allele group (e.g. SLA-1*07 -> SLA-1*07:01, HLA-A*01 -> HLA-A*01:01)
        if _ONE_FIELD_ALLELE_RE.match(s):
            cand = f"{s}:01"
            return mhcseqs.lookup(cand), cand, "one_field_canonical_01_fallback"
        raise first_err


def resolve_mhc(
    allele: str,
    *,
    species: str | None = None,
    require_4domain: bool = True,
) -> MHCInput:
    """Resolve an MHC allele string (single or α/β pair) into a 4-domain ``MHCInput``.

    Supports:
      - Class I: ``"HLA-A*02:01"``, ``"H2-Kb"``, ``"HLA-E*01:01"``, ``"SLA-1*07"``, or groove
        point mutants (e.g. ``"HLA-B*08:01 E76C"``) -> ``(α1, α2, α3, β2m)``.
      - Class II paired: ``"HLA-DQA1*05:01/HLA-DQB1*02:01"``, ``"H2-AA*b/AB*b"``
        -> ``(α1, β1, α2, β2)``.
      - Class II DRβ shorthand: ``"HLA-DRB1*01:01"`` -> auto-pairs with ``"HLA-DRA*01:01"``.
    """
    import mhcseqs

    raw = str(allele).strip()
    m_ab = _H2_AB_PAIR_RE.match(raw)
    m_eb = _H2_EB_PAIR_RE.match(raw)
    if m_ab and m_ab.group(1).lower() == m_ab.group(2).lower():
        raw_h = m_ab.group(1).lower()
        rec_a, _, _ = _lookup_mhcseqs_canonical(f"H2-Aa*{raw_h}")
        rec_b, _, _ = _lookup_mhcseqs_canonical(f"H2-Ab1*{raw_h}")
        g1 = _clean_aa(getattr(rec_a, "groove1", None) or getattr(rec_a, "groove2", None))
        g2 = _clean_aa(getattr(rec_b, "groove2", None) or getattr(rec_b, "groove1", None))
        s1 = _clean_aa(getattr(rec_a, "ig_domain", None))
        s2 = _clean_aa(getattr(rec_b, "ig_domain", None))
        if require_4domain:
            s1 = s1 or _locus_ig_fallback("HLA-DRA", "II")
            s2 = s2 or _locus_ig_fallback("HLA-DRB1", "II")
        if g1 and g2:
            sp1 = species or getattr(rec_a, "species", None) or "Mus musculus"
            sp2 = species or getattr(rec_b, "species", None) or "Mus musculus"
            out = MHCInput(
                groove1=g1,
                groove2=g2,
                mhc_class="II",
                species1=sp1,
                species2=sp2,
                grooves_on_same_chain=False,
                stalk1=s1,
                stalk2=s2,
                provenance={
                    "resolved_allele": f"H2-IA{raw_h}",
                    "reported_allele": raw,
                    "resolution_note": "h2_heterodimer_shorthand",
                },
            )
            out.validate()
            return out
    if m_eb and m_eb.group(1).lower() == m_eb.group(2).lower():
        raw_h = m_eb.group(1).lower()
        rec_a, _, _ = _lookup_mhcseqs_canonical(f"H2-Ea*{raw_h}")
        rec_b, _, _ = _lookup_mhcseqs_canonical(f"H2-Eb1*{raw_h}")
        g1 = _clean_aa(getattr(rec_a, "groove1", None) or getattr(rec_a, "groove2", None))
        g2 = _clean_aa(getattr(rec_b, "groove2", None) or getattr(rec_b, "groove1", None))
        s1 = _clean_aa(getattr(rec_a, "ig_domain", None))
        s2 = _clean_aa(getattr(rec_b, "ig_domain", None))
        if require_4domain:
            s1 = s1 or _locus_ig_fallback("HLA-DRA", "II")
            s2 = s2 or _locus_ig_fallback("HLA-DRB1", "II")
        if g1 and g2:
            sp1 = species or getattr(rec_a, "species", None) or "Mus musculus"
            sp2 = species or getattr(rec_b, "species", None) or "Mus musculus"
            out = MHCInput(
                groove1=g1,
                groove2=g2,
                mhc_class="II",
                species1=sp1,
                species2=sp2,
                grooves_on_same_chain=False,
                stalk1=s1,
                stalk2=s2,
                provenance={
                    "resolved_allele": f"H2-IE{raw_h}",
                    "reported_allele": raw,
                    "resolution_note": "h2_heterodimer_shorthand",
                },
            )
            out.validate()
            return out

    if (
        "/" in raw
        or "-" in raw
        and any(t in raw.upper() for t in ("DQA", "DPA", "DRA", "H2-AA", "H2-EA"))
    ):
        sep = "/" if "/" in raw else "-"
        parts = [p.strip() for p in raw.split(sep, 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            rec_a, res_a, note_a = _lookup_mhcseqs_canonical(parts[0])
            rec_b, res_b, note_b = _lookup_mhcseqs_canonical(parts[1])
            g1 = _clean_aa(getattr(rec_a, "groove1", None) or getattr(rec_a, "groove2", None))
            g2 = _clean_aa(getattr(rec_b, "groove2", None) or getattr(rec_b, "groove1", None))
            s1 = _clean_aa(getattr(rec_a, "ig_domain", None))
            s2 = _clean_aa(getattr(rec_b, "ig_domain", None))
            if require_4domain:
                s1 = s1 or _locus_ig_fallback(str(getattr(rec_a, "gene", "HLA-DRA")), "II")
                s2 = s2 or _locus_ig_fallback(str(getattr(rec_b, "gene", "HLA-DRB1")), "II")
            if not g1 or not g2:
                raise ValueError(
                    f"Could not extract paired Class II groove sequences for {allele!r}"
                )
            sp1 = species or getattr(rec_a, "species", None)
            sp2 = species or getattr(rec_b, "species", None)
            prov: dict[str, Any] = {"resolved_allele": f"{res_a}/{res_b}"}
            if note_a or note_b:
                prov["reported_allele"] = raw
                prov["resolution_note"] = note_a or note_b
            out = MHCInput(
                groove1=g1,
                groove2=g2,
                mhc_class="II",
                species1=sp1,
                species2=sp2,
                grooves_on_same_chain=False,
                stalk1=s1,
                stalk2=s2,
                provenance=prov,
            )
            out.validate()
            return out

    rec, resolved_raw, res_note = _lookup_mhcseqs_canonical(raw)
    mc = str(getattr(rec, "mhc_class", "") or "").upper()
    sp = species or getattr(rec, "species", None)
    if mc == "II" and not getattr(rec, "groove1", None) and getattr(rec, "groove2", None):
        # Single DRB chain -> pair with canonical HLA-DRA*01:01
        rec_a = mhcseqs.lookup("HLA-DRA*01:01")
        g1 = _clean_aa(getattr(rec_a, "groove1", None))
        g2 = _clean_aa(getattr(rec, "groove2", None))
        s1 = _clean_aa(getattr(rec_a, "ig_domain", None))
        s2 = _clean_aa(getattr(rec, "ig_domain", None))
        if require_4domain:
            s1 = s1 or _locus_ig_fallback("HLA-DRA", "II")
            s2 = s2 or _locus_ig_fallback(str(getattr(rec, "gene", "HLA-DRB1")), "II")
        if not g1 or not g2:
            raise ValueError(f"Could not resolve Class II α/β grooves for {allele!r}")
        prov_ii: dict[str, Any] = {"resolved_allele": resolved_raw}
        if res_note:
            prov_ii["reported_allele"] = raw
            prov_ii["resolution_note"] = res_note
        out = MHCInput(
            groove1=g1,
            groove2=g2,
            mhc_class="II",
            species1=getattr(rec_a, "species", None) or sp,
            species2=sp,
            grooves_on_same_chain=False,
            stalk1=s1,
            stalk2=s2,
            provenance=prov_ii,
        )
        out.validate()
        return out

    g1 = _clean_aa(getattr(rec, "groove1", None))
    g2 = _clean_aa(getattr(rec, "groove2", None))
    if not g1 or not g2:
        raise ValueError(f"Could not extract both MHC groove halves for {allele!r}")
    s1 = _clean_aa(getattr(rec, "ig_domain", None))
    if require_4domain:
        s1 = s1 or _locus_ig_fallback(str(getattr(rec, "gene", "HLA-A")), mc or "I")
    s2 = resolve_b2m_sequence(sp) if (mc == "I" or not mc) else None
    prov_i: dict[str, Any] = {"resolved_allele": resolved_raw}
    if res_note:
        prov_i["reported_allele"] = raw
        prov_i["resolution_note"] = res_note
    out = MHCInput(
        groove1=g1,
        groove2=g2,
        mhc_class=mc if mc in ("I", "II") else None,
        species1=sp,
        species2=sp,
        grooves_on_same_chain=(mc == "I") if mc in ("I", "II") else None,
        stalk1=s1,
        stalk2=s2,
        provenance=prov_i,
    )
    out.validate()
    return out


def ensure_4domain_mhc(mhc: MHCInput, *, default_species: str | None = None) -> MHCInput:
    """Hydrate missing membrane-proximal stalks and physical ``grooves_on_same_chain``."""
    mc_hint = (mhc.class_override or mhc.mhc_class or "").upper()
    inferred_sc = (
        mhc.grooves_on_same_chain
        if mhc.grooves_on_same_chain is not None
        else ((mc_hint == "I") if mc_hint in ("I", "II") else None)
    )
    if mhc.stalk1 and mhc.stalk2:
        if mhc.grooves_on_same_chain is not None or inferred_sc is None:
            return mhc
        return MHCInput(
            groove1=mhc.groove1,
            groove2=mhc.groove2,
            mhc_class=mhc.mhc_class,
            class_override=mhc.class_override,
            species1=mhc.species1,
            species2=mhc.species2,
            provenance=mhc.provenance,
            grooves_on_same_chain=inferred_sc,
            stalk1=mhc.stalk1,
            stalk2=mhc.stalk2,
        )
    prov_allele = (
        mhc.provenance.get("allele")
        or mhc.provenance.get("resolved_allele")
        or mhc.provenance.get("mhc_allele")
    )
    if prov_allele:
        try:
            resolved = resolve_mhc(str(prov_allele), species=mhc.species1 or default_species)
            sc_out = (
                mhc.grooves_on_same_chain
                if mhc.grooves_on_same_chain is not None
                else (
                    resolved.grooves_on_same_chain
                    if resolved.grooves_on_same_chain is not None
                    else inferred_sc
                )
            )
            return MHCInput(
                groove1=mhc.groove1,
                groove2=mhc.groove2,
                mhc_class=mhc.mhc_class or resolved.mhc_class,
                class_override=mhc.class_override,
                species1=mhc.species1 or resolved.species1,
                species2=mhc.species2 or resolved.species2,
                provenance=mhc.provenance,
                grooves_on_same_chain=sc_out,
                stalk1=mhc.stalk1 or resolved.stalk1,
                stalk2=mhc.stalk2 or resolved.stalk2,
            )
        except Exception:
            pass
    if mc_hint not in ("I", "II"):
        # Do NOT fabricate Class I human stalks or grooves_on_same_chain=True for unlabeled
        # or novel-class MHCs; preserve None so sequence-only models stay uncorrupted.
        return mhc
    mc = mc_hint
    s1 = mhc.stalk1 or _locus_ig_fallback("HLA-A" if mc == "I" else "HLA-DRA", mc)
    s2 = mhc.stalk2 or (
        resolve_b2m_sequence(mhc.species1 or default_species)
        if mc == "I"
        else _locus_ig_fallback("HLA-DRB1", "II")
    )
    return MHCInput(
        groove1=mhc.groove1,
        groove2=mhc.groove2,
        mhc_class=mhc.mhc_class,
        class_override=mhc.class_override,
        species1=mhc.species1,
        species2=mhc.species2,
        provenance=mhc.provenance,
        grooves_on_same_chain=(
            mhc.grooves_on_same_chain if mhc.grooves_on_same_chain is not None else (mc == "I")
        ),
        stalk1=s1,
        stalk2=s2,
    )
