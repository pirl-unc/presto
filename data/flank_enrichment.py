"""Automatic proteome flank lookup for any mass-spec, processing, or T-cell observation.

Centralizes source-protein flank resolution (`source_n`, `source_c`, `n_terminus`,
`c_terminus`, plus optional `protein_id`/`gene_name` provenance) so every ingestion
pipeline (`corpus_builder`, `quantitative_processing_ingestion`, `bulk_proteomics_ingestion`,
T-cell epitope ingestion) resolves flanks automatically rather than reimplementing or
omitting flank lookups.

Lookup cascade (strictly deterministic, canonical 20-AA validated):
  1. Hitlist `peptide_mappings.parquet` (8.1M pre-indexed `(peptide, proteome)` rows with
     `n_flank`, `c_flank`, `position`, `is_canonical_transcript`, `protein_id`, `gene_name`).
  2. Hitlist `primary_flanks.parquet` (if present in the bundle directory).
  3. Exact substring fallback against `host_protein_sequences.parquet` via a compact 7-mer
     inverted index (recovers mouse, viral, and unindexed human peptides automatically).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from .modular import Observation

_VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

# Endpoints that can carry biologically meaningful source-protein cleavage flanks.
# Synthetic purified binding / stability assays are intentionally excluded unless forced.
FLANK_ELIGIBLE_ENDPOINTS: frozenset[str] = frozenset(
    {
        "elution_observation",
        "elution_processing_observation",
        "untyped_mhc_ms_observation",
        "bulk_observation",
        "proteasome_cleavage",
        "tcell_response",
        "tcr_response",
    }
)


def _clean_flank(seq: str | None, max_len: int = 15, *, from_right: bool = False) -> str | None:
    if not seq:
        return None
    u = str(seq).strip().upper()
    if not u:
        return None
    u = u[-max_len:] if from_right else u[:max_len]
    if not u or not all(ch in _VALID_AA for ch in u):
        return None
    return u


def _normalize_species(species: str | None) -> str:
    s = str(species or "").strip().lower()
    if not s:
        return ""
    if "human" in s or "homo" in s:
        return "human"
    if "mouse" in s or "mus" in s or "murin" in s:
        return "mouse"
    return s


class FlankResolver:
    """Deterministic proteome flank resolver backed by Hitlist mapping tables + host proteomes."""

    def __init__(
        self,
        *,
        flank_len: int = 15,
        by_species: dict[tuple[str, str], tuple[str | None, str | None, bool, bool, str, str]]
        | None = None,
        fallback: dict[str, tuple[str | None, str | None, bool, bool, str, str]] | None = None,
        proteome_seqs: list[tuple[str, str, str]] | None = None,
    ) -> None:
        self.flank_len = int(flank_len)
        self._by_species = by_species or {}
        self._fallback = fallback or {}
        self._proteome_seqs = proteome_seqs or []  # [(norm_species, protein_id, seq), ...]
        self._kmer_idx: dict[str, list[int]] | None = None

    @classmethod
    def from_hitlist_dir(
        cls,
        bundle_dir: str | Path,
        *,
        host_proteome_parquet: str | Path | None = None,
        target_peptides: set[str] | None = None,
        flank_len: int = 15,
        enable_proteome_fallback: bool = True,
    ) -> FlankResolver:
        """Load Hitlist flank tables (optionally restricted to ``target_peptides`` for speed)."""
        import pyarrow.parquet as pq

        bdir = Path(bundle_dir)
        by_species: dict[tuple[str, str], tuple[str | None, str | None, bool, bool, str, str]] = {}
        fallback: dict[str, tuple[str | None, str | None, bool, bool, str, str]] = {}
        target_upper = {p.strip().upper() for p in target_peptides} if target_peptides else None

        def _insert(
            pep: str,
            sp_norm: str,
            nf: str | None,
            cf: str | None,
            nt: bool,
            ct: bool,
            pid: str,
            gene: str,
            prefer: bool = False,
        ) -> None:
            if nf is None and cf is None and not nt and not ct:
                return
            entry = (nf, cf, nt, ct, pid, gene)
            if sp_norm:
                k_sp = (pep, sp_norm)
                if prefer or k_sp not in by_species:
                    by_species[k_sp] = entry
            if prefer or pep not in fallback:
                fallback[pep] = entry

        # 1. Hitlist primary_flanks.parquet (curated 1-per-peptide primary mapping)
        pf_path = bdir / "primary_flanks.parquet"
        if pf_path.is_file():
            pf_cols = [
                c
                for c in (
                    "peptide",
                    "proteome_id",
                    "proteome",
                    "n_flank",
                    "c_flank",
                    "n_terminus",
                    "c_terminus",
                    "protein_id",
                    "gene_name",
                )
                if c in pq.ParquetFile(pf_path).schema_arrow.names
            ]
            t_pf = pq.read_table(pf_path, columns=pf_cols)
            cols_d = {c: t_pf[c].to_pylist() for c in pf_cols}
            n_rows = len(cols_d.get("peptide", ()))
            for i in range(n_rows):
                pep = str(cols_d["peptide"][i] or "").strip().upper()
                if not pep or (target_upper is not None and pep not in target_upper):
                    continue
                sp = _normalize_species(
                    cols_d["proteome_id"][i]
                    if "proteome_id" in cols_d
                    else cols_d.get("proteome", [""] * n_rows)[i]
                )
                nf = _clean_flank(
                    cols_d.get("n_flank", [None] * n_rows)[i], flank_len, from_right=True
                )
                cf = _clean_flank(
                    cols_d.get("c_flank", [None] * n_rows)[i], flank_len, from_right=False
                )
                nt = bool(cols_d.get("n_terminus", [False] * n_rows)[i]) or (
                    nf is None and cols_d.get("n_flank", [None] * n_rows)[i] == ""
                )
                ct = bool(cols_d.get("c_terminus", [False] * n_rows)[i]) or (
                    cf is None and cols_d.get("c_flank", [None] * n_rows)[i] == ""
                )
                pid = str(cols_d.get("protein_id", [""] * n_rows)[i] or "")
                gene = str(cols_d.get("gene_name", [""] * n_rows)[i] or "")
                _insert(pep, sp, nf, cf, nt, ct, pid, gene, prefer=True)

        # 2. Hitlist peptide_mappings.parquet (8.1M rows across canonical transcripts)
        pm_path = bdir / "peptide_mappings.parquet"
        if pm_path.is_file():
            pf_obj = pq.ParquetFile(pm_path)
            avail = set(pf_obj.schema_arrow.names)
            want = [
                c
                for c in (
                    "peptide",
                    "proteome",
                    "n_flank",
                    "c_flank",
                    "position",
                    "is_canonical_transcript",
                    "protein_id",
                    "gene_name",
                )
                if c in avail
            ]
            for rg_i in range(pf_obj.num_row_groups):
                tbl = pf_obj.read_row_group(rg_i, columns=want)
                peps = tbl["peptide"].to_pylist()
                nfs = tbl["n_flank"].to_pylist() if "n_flank" in avail else [None] * len(peps)
                cfs = tbl["c_flank"].to_pylist() if "c_flank" in avail else [None] * len(peps)
                sps = tbl["proteome"].to_pylist() if "proteome" in avail else [""] * len(peps)
                poss = tbl["position"].to_pylist() if "position" in avail else [None] * len(peps)
                cans = (
                    tbl["is_canonical_transcript"].to_pylist()
                    if "is_canonical_transcript" in avail
                    else [False] * len(peps)
                )
                pids = tbl["protein_id"].to_pylist() if "protein_id" in avail else [""] * len(peps)
                genes = tbl["gene_name"].to_pylist() if "gene_name" in avail else [""] * len(peps)
                for i, raw_p in enumerate(peps):
                    if not raw_p:
                        continue
                    pep = str(raw_p).strip().upper()
                    if target_upper is not None and pep not in target_upper:
                        continue
                    sp = _normalize_species(sps[i])
                    raw_nf = nfs[i]
                    raw_cf = cfs[i]
                    nf = _clean_flank(raw_nf, flank_len, from_right=True)
                    cf = _clean_flank(raw_cf, flank_len, from_right=False)
                    pos = poss[i]
                    nt = (pos == 0) or (raw_nf == "")
                    ct = raw_cf == ""
                    _insert(
                        pep,
                        sp,
                        nf,
                        cf,
                        nt,
                        ct,
                        str(pids[i] or ""),
                        str(genes[i] or ""),
                        prefer=bool(cans[i]),
                    )

        # 3. Optional host_protein_sequences.parquet fallback for unmapped peptides
        proteome_seqs: list[tuple[str, str, str]] = []
        hp_path = (
            Path(host_proteome_parquet)
            if host_proteome_parquet is not None
            else (bdir / "host_protein_sequences.parquet")
        )
        if enable_proteome_fallback and hp_path.is_file():
            t_hp = pq.read_table(hp_path, columns=["proteome_id", "protein_id", "sequence"])
            for sp_r, pid_r, seq_r in zip(
                t_hp["proteome_id"].to_pylist(),
                t_hp["protein_id"].to_pylist(),
                t_hp["sequence"].to_pylist(),
                strict=True,
            ):
                if seq_r and len(str(seq_r)) >= 7:
                    proteome_seqs.append(
                        (_normalize_species(sp_r), str(pid_r or ""), str(seq_r).strip().upper())
                    )

        return cls(
            flank_len=flank_len,
            by_species=by_species,
            fallback=fallback,
            proteome_seqs=proteome_seqs,
        )

    def _ensure_kmer_index(self) -> None:
        if self._kmer_idx is not None:
            return
        idx: dict[str, list[int]] = defaultdict(list)
        for p_i, (_sp, _pid, seq) in enumerate(self._proteome_seqs):
            # Stride-1 7-mer indexing on prefix/interior positions for exact substring lookup
            n = len(seq)
            seen_local: set[str] = set()
            for j in range(0, n - 6, 3):
                kmer = seq[j : j + 7]
                if kmer not in seen_local:
                    seen_local.add(kmer)
                    idx[kmer].append(p_i)
        self._kmer_idx = dict(idx)

    def lookup(
        self,
        peptide: str,
        *,
        species: str | None = None,
        use_proteome_fallback: bool = True,
    ) -> tuple[str | None, str | None, bool, bool, str, str] | None:
        """Resolve ``(source_n, source_c, n_terminus, c_terminus, protein_id, gene_name)``."""
        pep = str(peptide or "").strip().upper()
        if not pep:
            return None
        sp = _normalize_species(species)
        if sp:
            hit = self._by_species.get((pep, sp))
            if hit is not None:
                return hit
        hit = self._fallback.get(pep)
        if hit is not None:
            return hit
        if not use_proteome_fallback or not self._proteome_seqs or len(pep) < 7:
            return None

        self._ensure_kmer_index()
        assert self._kmer_idx is not None
        # Probe up to 3 offsets (0, 1, 2) to guarantee hitting the stride-3 7-mer index
        cand_ids: set[int] = set()
        max_off = min(3, len(pep) - 6)
        for off in range(max_off):
            hits = self._kmer_idx.get(pep[off : off + 7])
            if hits:
                cand_ids.update(hits)
        if not cand_ids:
            return None

        best: tuple[int, str | None, str | None, bool, bool, str] | None = None
        for p_i in cand_ids:
            p_sp, pid, seq = self._proteome_seqs[p_i]
            pos = seq.find(pep)
            if pos < 0:
                continue
            sp_rank = 0 if (sp and p_sp == sp) else (1 if p_sp == "human" else 2)
            end = pos + len(pep)
            nf = _clean_flank(
                seq[max(0, pos - self.flank_len) : pos], self.flank_len, from_right=True
            )
            cf = _clean_flank(seq[end : min(len(seq), end + self.flank_len)], self.flank_len)
            nt = pos == 0
            ct = end == len(seq)
            if best is None or sp_rank < best[0]:
                best = (sp_rank, nf, cf, nt, ct, pid)
                if sp_rank == 0:
                    break
        if best is None:
            return None
        _, nf, cf, nt, ct, pid = best
        res = (nf, cf, nt, ct, pid, "")
        if sp:
            self._by_species[(pep, sp)] = res
        self._fallback[pep] = res
        return res

    def enrich_observation(
        self,
        obs: Observation,
        *,
        force_all_endpoints: bool = False,
        use_proteome_fallback: bool = True,
    ) -> tuple[Observation, bool]:
        """Populate missing flanks on an eligible row without overwriting existing ones."""
        if not force_all_endpoints and obs.endpoint not in FLANK_ELIGIBLE_ENDPOINTS:
            return obs, False
        ctx = obs.context
        if ctx.source_n or ctx.source_c:
            return obs, False
        sp = None
        if obs.mhc:
            sp = obs.mhc[0].species1 or obs.mhc[0].species2
        if not sp:
            sp = obs.provenance.get("species") or obs.provenance.get("host")
        hit = self.lookup(obs.peptide, species=sp, use_proteome_fallback=use_proteome_fallback)
        if hit is None:
            return obs, False
        nf, cf, nt, ct, pid, gene = hit
        new_ctx = replace(
            ctx,
            source_n=nf,
            source_c=cf,
            n_terminus=nt if ctx.n_terminus is None else ctx.n_terminus,
            c_terminus=ct if ctx.c_terminus is None else ctx.c_terminus,
        )
        new_prov = dict(obs.provenance)
        if pid and "protein_id" not in new_prov:
            new_prov["protein_id"] = pid
        if gene and "gene_symbol" not in new_prov and "gene_name" not in new_prov:
            new_prov["gene_name"] = gene
        new_prov["flank_source"] = "auto_proteome_enrichment"
        return replace(obs, context=new_ctx, provenance=new_prov), True

    def enrich_observations(
        self,
        observations: Iterable[Observation],
        *,
        force_all_endpoints: bool = False,
        use_proteome_fallback: bool = True,
    ) -> tuple[list[Observation], dict[str, int]]:
        """Enrich a sequence of observations and return ``(enriched_list, stats)``."""
        out: list[Observation] = []
        stats = {"total": 0, "already_had_flanks": 0, "enriched": 0, "unmapped": 0, "skipped": 0}
        for obs in observations:
            stats["total"] += 1
            if not force_all_endpoints and obs.endpoint not in FLANK_ELIGIBLE_ENDPOINTS:
                stats["skipped"] += 1
                out.append(obs)
                continue
            if obs.context.source_n or obs.context.source_c:
                stats["already_had_flanks"] += 1
                out.append(obs)
                continue
            new_obs, did = self.enrich_observation(
                obs,
                force_all_endpoints=force_all_endpoints,
                use_proteome_fallback=use_proteome_fallback,
            )
            if did:
                stats["enriched"] += 1
            else:
                stats["unmapped"] += 1
            out.append(new_obs)
        return out, stats


def resolve_default_hitlist_bundle_dir() -> Path | None:
    """Locate the newest local Hitlist training corpus bundle if available."""
    root = Path.home() / ".hitlist" / "training_corpus"
    if not root.is_dir():
        return None
    candidates = sorted(
        (p for p in root.iterdir() if p.is_dir() and (p / "peptide_mappings.parquet").is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None
