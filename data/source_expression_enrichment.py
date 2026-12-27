"""Leak-free cell-line source-protein RNA expression enrichment (#236).

Reads Hitlist ``line_expression.parquet`` into a compact in-memory ``SourceExpressionIndex``.

Provides a compact in-memory ``SourceExpressionIndex`` mapping ``(line_key, gene_name/gene_id)``
to nonnegative RNA-seq ``tpm`` values (from Hitlist's 6.16M-row ``line_expression.parquet``) and
exposes an optional protein-ID -> gene-symbol lookup so BOTH real MS positives AND on-the-fly
proteome decoys receive authentic same-cell-line source-gene TPMs (paired with matched expression
dropout so standalone RNA-free inference stays calibrated and zero missingness shortcut forms).
"""

from __future__ import annotations

from dataclasses import replace as _dc_replace
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from .modular import Observation


def _norm_key(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "null", "") else s


class SourceExpressionIndex:
    """Compact ``(line_key, gene) -> tpm`` index backed by Hitlist ``line_expression.parquet``."""

    def __init__(
        self,
        by_line_gene: Mapping[str, Mapping[str, float]],
        *,
        protein_to_gene: Mapping[str, str] | None = None,
    ) -> None:
        self._by_line: dict[str, dict[str, float]] = {
            str(lk).strip().upper(): {str(g).strip().upper(): float(v) for g, v in gmap.items()}
            for lk, gmap in by_line_gene.items()
            if lk
        }
        self._line_tpms: dict[str, tuple[float, ...]] = {
            lk: tuple(gmap.values()) for lk, gmap in self._by_line.items() if gmap
        }
        self._pid_to_gene: dict[str, str] = {
            str(pid).strip(): str(g).strip().upper()
            for pid, g in (protein_to_gene or {}).items()
            if pid and g
        }

    @classmethod
    def build_protein_to_gene_map(
        cls,
        *parquet_paths: str | Path,
    ) -> dict[str, str]:
        """Extract ``protein_id -> gene_name/gene_id`` from Hitlist flank/proteome tables."""
        import pyarrow.parquet as pq

        out: dict[str, str] = {}
        for raw_p in parquet_paths:
            p = Path(raw_p)
            if not p.is_file():
                continue
            names = set(pq.read_schema(p).names)
            if "protein_id" not in names or ("gene_name" not in names and "gene_id" not in names):
                continue
            cols = [c for c in ("protein_id", "gene_name", "gene_id") if c in names]
            tbl = pq.read_table(p, columns=cols)
            pids = tbl["protein_id"].to_pylist()
            gns = tbl["gene_name"].to_pylist() if "gene_name" in cols else [None] * len(pids)
            gids = tbl["gene_id"].to_pylist() if "gene_id" in cols else [None] * len(pids)
            for pid, gn, gid in zip(pids, gns, gids, strict=True):
                pk = _norm_key(pid)
                if not pk:
                    continue
                g = _norm_key(gn) or _norm_key(gid)
                if g and pk not in out:
                    out[pk] = g.upper()
                    if "." in pk:
                        out.setdefault(pk.split(".", 1)[0], g.upper())
        return out

    @classmethod
    def from_hitlist_bundle(
        cls,
        bundle_dir: str | Path,
        *,
        allowed_line_keys: Sequence[str] | set[str] | None = None,
    ) -> SourceExpressionIndex:
        """Load ``line_expression.parquet`` + ``protein_id -> gene`` from a Hitlist bundle."""
        bdir = Path(bundle_dir)
        p2g = cls.build_protein_to_gene_map(
            bdir / "host_protein_sequences.parquet",
            bdir / "primary_flanks.parquet",
        )
        return cls.from_line_expression_parquet(
            bdir / "line_expression.parquet",
            allowed_line_keys=allowed_line_keys,
            protein_to_gene=p2g,
        )

    @classmethod
    def from_line_expression_parquet(
        cls,
        parquet_path: str | Path,
        *,
        allowed_line_keys: Sequence[str] | set[str] | None = None,
        protein_to_gene: Mapping[str, str] | None = None,
    ) -> SourceExpressionIndex:
        """Load ``(line_key, gene_name/gene_id) -> tpm`` from ``line_expression.parquet``."""
        import pyarrow.parquet as pq

        p = Path(parquet_path)
        if not p.is_file():
            return cls({}, protein_to_gene=protein_to_gene)
        schema_names = set(pq.read_schema(p).names)
        cols = [
            c
            for c in ("line_key", "parent_line_key", "gene_name", "gene_id", "tpm")
            if c in schema_names
        ]
        if "tpm" not in cols or ("line_key" not in cols and "parent_line_key" not in cols):
            return cls({}, protein_to_gene=protein_to_gene)

        allow_upper = (
            {str(k).strip().upper() for k in allowed_line_keys if str(k).strip()}
            if allowed_line_keys is not None
            else None
        )
        tbl = pq.read_table(p, columns=cols)
        data = {c: tbl[c].to_pylist() for c in cols}
        n = len(data["tpm"])
        by_line: dict[str, dict[str, float]] = {}

        for i in range(n):
            raw_tpm = data["tpm"][i]
            if raw_tpm is None:
                continue
            try:
                tpm = float(raw_tpm)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(tpm) or tpm < 0.0:
                continue
            lk = _norm_key(data["line_key"][i]).upper() if "line_key" in data else ""
            plk = _norm_key(data["parent_line_key"][i]).upper() if "parent_line_key" in data else ""
            cand_lines = [x for x in (lk, plk) if x]
            if allow_upper is not None:
                cand_lines = [x for x in cand_lines if x in allow_upper]
                if not cand_lines:
                    continue
            gn = _norm_key(data["gene_name"][i]).upper() if "gene_name" in data else ""
            gid = _norm_key(data["gene_id"][i]).upper() if "gene_id" in data else ""
            genes = [g for g in (gn, gid) if g]
            if not genes:
                continue
            for line_u in dict.fromkeys(cand_lines):
                gmap = by_line.setdefault(line_u, {})
                for g_u in genes:
                    # Prefer direct line_key match over parent_line_key fallback
                    if g_u not in gmap or line_u == lk:
                        gmap[g_u] = tpm
        return cls(by_line, protein_to_gene=protein_to_gene)

    @property
    def num_lines(self) -> int:
        return len(self._by_line)

    def has_line(self, line_key: str | None) -> bool:
        lk = _norm_key(line_key).upper()
        return bool(lk and lk in self._by_line)

    def has_protein_gene(self, protein_id: str | None) -> bool:
        pid = _norm_key(protein_id)
        if not pid:
            return False
        if pid in self._pid_to_gene:
            return True
        return ("." in pid) and (pid.split(".", 1)[0] in self._pid_to_gene)

    def sample_line_background_tpm(
        self, line_key: str | None, rng: random.Random | None = None
    ) -> float | None:
        """Sample an empirical background gene TPM from ``line_key`` (unmapped fallback)."""
        lk = _norm_key(line_key).upper()
        if not lk:
            return None
        vals = self._line_tpms.get(lk)
        if not vals:
            return None
        if rng is None:
            return vals[0]
        return vals[int(rng.random() * len(vals))]

    def lookup_tpm(
        self,
        line_key: str | None,
        *,
        gene_name: str | None = None,
        gene_id: str | None = None,
        protein_id: str | None = None,
    ) -> float | None:
        """Return nonnegative RNA TPM for ``(line_key, gene/protein)`` or ``None`` if absent."""
        lk = _norm_key(line_key).upper()
        if not lk:
            return None
        gmap = self._by_line.get(lk)
        if not gmap:
            return None
        for cand in (gene_name, gene_id):
            gu = _norm_key(cand).upper()
            if gu and gu in gmap:
                return gmap[gu]
        pid = _norm_key(protein_id)
        if pid:
            mapped = self._pid_to_gene.get(pid) or (
                self._pid_to_gene.get(pid.split(".", 1)[0]) if "." in pid else None
            )
            if mapped and mapped in gmap:
                return gmap[mapped]
        return None

    def lookup_decoy_tpm(
        self,
        line_key: str | None,
        *,
        protein_id: str | None = None,
        rng: random.Random | None = None,
    ) -> float | None:
        """Leak-free TPM lookup for a proteome decoy drawn from ``protein_id`` in ``line_key``.

        - Mapped ``protein_id`` present in ``line_key`` RNA-seq -> authentic gene TPM.
        - Mapped ``protein_id`` absent from ``line_key`` RNA-seq -> genuine ``0.0`` TPM.
        - Unmapped ``protein_id`` (e.g. Ensembl isoform missing gene link) -> unbiased draw
          from ``line_key``'s empirical gene TPM distribution (never fabricates fake ``0.0``!).
        """
        if not self.has_line(line_key):
            return None
        tpm = self.lookup_tpm(line_key, protein_id=protein_id)
        if tpm is not None:
            return tpm
        if self.has_protein_gene(protein_id):
            return 0.0
        return self.sample_line_background_tpm(line_key, rng=rng)

    def enrich_observations(
        self, observations: Sequence[Observation]
    ) -> tuple[list[Observation], dict[str, int]]:
        """Attach ``context.source_expression`` (TPM) wherever ``(line_key, gene)`` matches."""
        out: list[Observation] = []
        enriched = 0
        already_set = 0
        for obs in observations:
            if obs.context.source_expression is not None:
                out.append(obs)
                already_set += 1
                continue
            prov = obs.provenance or {}
            lk = (
                prov.get("expression_profile_id")
                or prov.get("line_key")
                or prov.get("cell_line_name")
            )
            tpm = self.lookup_tpm(
                str(lk) if lk else None,
                gene_name=str(prov.get("gene_name") or ""),
                gene_id=str(prov.get("gene_id") or ""),
                protein_id=str(
                    prov.get("source_protein")
                    or prov.get("protein_id")
                    or prov.get("source_protein_id")
                    or ""
                ),
            )
            if tpm is not None:
                out.append(
                    _dc_replace(
                        obs,
                        context=_dc_replace(
                            obs.context,
                            source_expression=round(float(tpm), 4),
                            source_expression_unit="tpm",
                        ),
                    )
                )
                enriched += 1
            else:
                out.append(obs)
        return out, {
            "total": len(observations),
            "already_set": already_set,
            "enriched": enriched,
        }

    def enrich_parquet_in_place(self, parquet_path: str | Path) -> dict[str, int]:
        """Stream-enrich a Presto ``row_json`` observation Parquet shard in-place."""
        import json

        import pyarrow as pa
        import pyarrow.parquet as pq

        p = Path(parquet_path)
        pf = pq.ParquetFile(p)
        if "row_json" not in pf.schema_arrow.names:
            return {"total": int(pf.metadata.num_rows), "already_set": 0, "enriched": 0}
        tmp = p.with_suffix(p.suffix + ".expr_tmp")
        total = already = enriched = 0
        writer: pq.ParquetWriter | None = None
        try:
            rj_idx = pf.schema_arrow.get_field_index("row_json")
            for rg_i in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg_i)
                rjs = tbl.column(rj_idx).to_pylist()
                new_rjs: list[str] = []
                for raw in rjs:
                    total += 1
                    rec = json.loads(raw)
                    ctx = rec.get("context") or {}
                    if ctx.get("source_expression") is not None:
                        already += 1
                        new_rjs.append(raw)
                        continue
                    prov = rec.get("provenance") or {}
                    lk = (
                        prov.get("expression_profile_id")
                        or prov.get("line_key")
                        or prov.get("cell_line_name")
                    )
                    tpm = self.lookup_tpm(
                        str(lk) if lk else None,
                        gene_name=str(prov.get("gene_name") or ""),
                        gene_id=str(prov.get("gene_id") or ""),
                        protein_id=str(
                            prov.get("source_protein")
                            or prov.get("protein_id")
                            or prov.get("source_protein_id")
                            or ""
                        ),
                    )
                    if tpm is not None:
                        ctx["source_expression"] = round(float(tpm), 4)
                        ctx["source_expression_unit"] = "tpm"
                        rec["context"] = ctx
                        enriched += 1
                        new_rjs.append(json.dumps(rec, separators=(",", ":")))
                    else:
                        new_rjs.append(raw)
                rj_field = pf.schema_arrow.field(rj_idx)
                out_tbl = tbl.set_column(
                    rj_idx,
                    rj_field,
                    pa.array(new_rjs, type=rj_field.type),
                )
                if writer is None:
                    writer = pq.ParquetWriter(tmp, out_tbl.schema, compression="zstd")
                writer.write_table(out_tbl)
        finally:
            if writer is not None:
                writer.close()
        if enriched > 0:
            tmp.replace(p)
        elif tmp.exists():
            tmp.unlink()
        return {"total": total, "already_set": already, "enriched": enriched}

    def save_compact(
        self,
        out_path: str | Path,
        *,
        allowed_line_keys: Sequence[str] | set[str] | None = None,
    ) -> Path:
        """Persist a compact gzip-JSON index (optionally filtered to observed cell lines)."""
        import gzip
        import json

        allow_u = (
            {str(k).strip().upper() for k in allowed_line_keys if str(k).strip()}
            if allowed_line_keys is not None
            else None
        )
        by_line = (
            {lk: gmap for lk, gmap in self._by_line.items() if lk in allow_u}
            if allow_u is not None
            else self._by_line
        )
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = {"by_line": by_line, "pid_to_gene": self._pid_to_gene}
        with gzip.open(dst, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        return dst

    @classmethod
    def load_compact(cls, path: str | Path) -> SourceExpressionIndex:
        """Load a compact gzip-JSON index saved by ``save_compact``."""
        import gzip
        import json

        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(
            payload.get("by_line") or {},
            protein_to_gene=payload.get("pid_to_gene") or {},
        )


__all__ = ["SourceExpressionIndex"]
