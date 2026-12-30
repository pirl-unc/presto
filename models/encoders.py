"""Sequence encoders for Presto.

Simple transformer-based sequence encoder with pooling options.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_DEFAULT_VOCAB_SIZE = 26


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """L2 normalize along specified dimension."""
    return x / (x.norm(dim=dim, keepdim=True) + eps)


class SinusoidalPE(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)
        self.pe: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        if seq_len <= self.pe.size(1):
            pe = self.pe[:, :seq_len]
        else:
            d_model = self.pe.size(2)
            position = torch.arange(0, seq_len, dtype=x.dtype, device=x.device).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=x.dtype, device=x.device)
                * (-math.log(10000.0) / d_model)
            )
            pe_ext = torch.zeros(seq_len, d_model, dtype=x.dtype, device=x.device)
            pe_ext[:, 0::2] = torch.sin(position * div_term)
            pe_ext[:, 1::2] = torch.cos(position * div_term)
            pe = pe_ext.unsqueeze(0)
        x = x + pe
        return self.dropout(x)


class LearnablePE(nn.Module):
    """Learnable positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        positions = torch.arange(x.size(1), device=x.device)
        x = x + self.pe(positions)
        return self.dropout(x)


class ConformerConvModule(nn.Module):
    """Lightweight Conformer depthwise separable conv module with exact pad masking (#282).

    Architecture: Pre-LN -> Pointwise(d -> 2d) -> GLU -> PadMask(0) -> DWConv1d(k) ->
    LayerNorm -> SiLU -> Pointwise(d -> d, zero-init) -> Dropout -> PadMask(0).
    Zeroing padded positions before the depthwise convolution guarantees exact invariance
    to ``FixedBucketPadder`` bucket widths on variable-length peptides.
    """

    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        k = int(kernel_size)
        if k < 3 or (k % 2) == 0:
            raise ValueError(f"ConformerConvModule requires odd kernel_size >= 3, got {k}")
        self.kernel_size = k
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, 2 * d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=k,
            padding=k // 2,
            groups=d_model,
            bias=False,
        )
        self.post_norm = nn.LayerNorm(d_model)
        self.pw_out = nn.Linear(d_model, d_model)
        # Small residual init (0.02) preserves step-0 Transformer stability while allowing
        # immediate step-1 gradient flow into dw_conv and pw_in.
        nn.init.normal_(self.pw_out.weight, std=0.02)
        nn.init.zeros_(self.pw_out.bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Apply masked local convolution residual to ``x: (B, L, d)``."""
        m = valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        h = self.pw_in(self.norm(x))
        h = F.glu(h, dim=-1) * m
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.post_norm(h))
        h = self.dropout(self.pw_out(h)) * m
        return x + h


class SequenceEncoder(nn.Module):
    """Transformer encoder for amino acid sequences.

    Encodes variable-length sequences to fixed-size representations.
    Supports both legacy N-terminal ``sinusoidal`` PE and shift-equivariant 1D ``rope``
    attention (with optional terminus-aware ``DualTerminusEncoder`` for MS/terminus heads).
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        pool: str = "mean",
        max_len: int = 512,
        vocab_size: Optional[int] = None,
        conformer_kernel_size: int = 0,
        pos_encoding: str = "sinusoidal",
        use_dual_terminus: bool = False,
        discrete_dual_terminus: bool = False,
        use_qk_norm: bool = False,
        use_rmsnorm: bool = False,
    ):
        """
        Args:
            d_model: Model dimension
            n_layers: Number of transformer layers
            n_heads: Number of attention heads
            d_ff: Feed-forward dimension (default: 4 * d_model)
            dropout: Dropout rate
            pool: Pooling mode - "mean", "cls", or "first"
            max_len: Maximum sequence length
            vocab_size: Vocabulary size (default: len(AA_VOCAB))
            pos_encoding: "sinusoidal" (N-term absolute) or "rope" (shift-equivariant 1D RoPE)
            use_dual_terminus: Add closed-terminus DualTerminusEncoder (e.g. for MS backbone)
            discrete_dual_terminus: Enable discrete d_N/d_C/length lookup tables in DualTerminus
            use_qk_norm: Apply per-head RMSNorm on Q and K in RoPE self-attention blocks
            use_rmsnorm: Use RMSNorm instead of LayerNorm in RoPE blocks and final norm
        """
        super().__init__()
        if pos_encoding not in ("sinusoidal", "rope"):
            raise ValueError(
                f"Unknown pos_encoding={pos_encoding!r}; expected 'sinusoidal' or 'rope'"
            )
        self.d_model = d_model
        self.pool = pool
        self.pos_encoding = str(pos_encoding)
        self.use_dual_terminus = bool(use_dual_terminus)
        self.discrete_dual_terminus = bool(discrete_dual_terminus)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_rmsnorm = bool(use_rmsnorm)

        vocab_size = vocab_size or _DEFAULT_VOCAB_SIZE
        d_ff = d_ff or 4 * d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.dual_term_enc: Optional[nn.Module] = None
        if self.use_dual_terminus:
            from .binding_interfaces import DualTerminusEncoder

            self.dual_term_enc = DualTerminusEncoder(
                d_model,
                suppress_open_groove=False,
                discrete_closed_slots=self.discrete_dual_terminus,
            )

        if self.pos_encoding == "rope":
            from .binding_interfaces import RoPESelfAttentionBlock

            self.pos_enc: nn.Module = nn.Dropout(p=dropout)
            self.rope_layers: Optional[nn.ModuleList] = nn.ModuleList(
                [
                    RoPESelfAttentionBlock(
                        d_model,
                        n_heads,
                        d_ff,
                        dropout=dropout,
                        use_qk_norm=self.use_qk_norm,
                        use_rmsnorm=self.use_rmsnorm,
                    )
                    for _ in range(n_layers)
                ]
            )
            self.transformer: Optional[nn.TransformerEncoder] = None
        else:
            self.pos_enc = SinusoidalPE(d_model, max_len, dropout)
            self.rope_layers = None
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=n_layers,
                enable_nested_tensor=False,  # keep norm_first without nested tensor warnings
            )
        self.conformer_kernel_size = int(conformer_kernel_size)
        self.conformer_convs: Optional[nn.ModuleList] = (
            nn.ModuleList(
                [
                    ConformerConvModule(
                        d_model, kernel_size=self.conformer_kernel_size, dropout=dropout
                    )
                    for _ in range(n_layers)
                ]
            )
            if self.conformer_kernel_size > 0
            else None
        )
        from .binding_interfaces import make_norm_layer

        self.norm: nn.Module = make_norm_layer(d_model, use_rmsnorm=self.use_rmsnorm)
        self.gradient_checkpointing: bool = False

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode sequences.

        Args:
            x: Token IDs (batch, seq_len)
            mask: Attention mask (batch, seq_len), 1 = attend, 0 = ignore
            lengths: Sequence lengths (batch,) - alternative to mask

        Returns:
            pooled: Pooled representation (batch, d_model)
            full: Full sequence representation (batch, seq_len, d_model)
        """
        B, L = x.shape

        # Build mask from lengths if provided
        if mask is None and lengths is not None:
            mask = torch.arange(L, device=x.device).expand(B, L) < lengths.unsqueeze(1)
            mask = mask.float()
        elif mask is None:
            # Infer from padding (idx=0)
            mask = (x != 0).float()

        # Check for empty sequences (all padding)
        seq_lengths = mask.sum(dim=1)  # (B,)
        has_content = seq_lengths > 0

        # Embed and add position (or shift-equivariant dropout + optional terminus features)
        h = self.embedding(x)  # (B, L, d_model)
        if self.dual_term_enc is not None:
            valid_f = mask.to(dtype=h.dtype).unsqueeze(-1)
            zeros_open = torch.zeros((B,), device=x.device, dtype=h.dtype)
            h = h + self.dual_term_enc(
                seq_lengths.to(dtype=torch.long).clamp_min(1),
                L,
                zeros_open,
                p_valid=valid_f,
            )
        h = self.pos_enc(h)

        # Create attention mask for transformer (True = ignore)
        # For empty sequences, set first position to attend to avoid NaN
        attn_mask = mask == 0
        # Fix: ensure at least one position is attended to per sequence
        attn_mask[:, 0] = attn_mask[:, 0] & has_content

        # Transform (with optional per-layer activation checkpointing for <=24 GB GPUs)
        if self.rope_layers is not None:
            use_ckpt = bool(
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and h.requires_grad
            )
            if self.conformer_convs is not None:
                for layer, conv_blk in zip(self.rope_layers, self.conformer_convs, strict=True):
                    if use_ckpt:
                        from torch.utils.checkpoint import checkpoint as _ckpt

                        h = _ckpt(
                            lambda z, _l=layer, _c=conv_blk, _am=attn_mask, _vm=mask: _c(
                                _l(z, _am), _vm
                            ),
                            h,
                            use_reentrant=False,
                        )
                    else:
                        h = layer(h, attn_mask)
                        h = conv_blk(h, mask)
            else:
                for layer in self.rope_layers:
                    if use_ckpt:
                        from torch.utils.checkpoint import checkpoint as _ckpt

                        h = _ckpt(
                            lambda z, _l=layer, _am=attn_mask: _l(z, _am),
                            h,
                            use_reentrant=False,
                        )
                    else:
                        h = layer(h, attn_mask)
        elif self.conformer_convs is not None:
            assert self.transformer is not None
            for layer, conv_blk in zip(self.transformer.layers, self.conformer_convs, strict=True):
                if (
                    self.gradient_checkpointing
                    and self.training
                    and torch.is_grad_enabled()
                    and h.requires_grad
                ):
                    from torch.utils.checkpoint import checkpoint as _ckpt

                    h = _ckpt(
                        lambda x, _l=layer, _c=conv_blk, _am=attn_mask, _vm=mask: _c(
                            _l(x, src_key_padding_mask=_am), _vm
                        ),
                        h,
                        use_reentrant=False,
                    )
                else:
                    h = layer(h, src_key_padding_mask=attn_mask)
                    h = conv_blk(h, mask)
            if self.transformer.norm is not None:
                h = self.transformer.norm(h)
        elif (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and h.requires_grad
        ):
            assert self.transformer is not None
            from torch.utils.checkpoint import checkpoint as _ckpt

            for layer in self.transformer.layers:
                h = _ckpt(
                    lambda x, _l=layer, _m=attn_mask: _l(x, src_key_padding_mask=_m),
                    h,
                    use_reentrant=False,
                )
            if self.transformer.norm is not None:
                h = self.transformer.norm(h)
        else:
            assert self.transformer is not None
            h = self.transformer(h, src_key_padding_mask=attn_mask)
        h = self.norm(h)

        # Pool
        if self.pool == "cls" or self.pool == "first":
            pooled = h[:, 0]
        else:  # mean
            # Masked mean pooling
            mask_expanded = mask.unsqueeze(-1)  # (B, L, 1)
            h_masked = h * mask_expanded
            pooled = h_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)

        # Zero out pooled representation for empty sequences
        pooled = pooled * has_content.unsqueeze(-1).float()

        return pooled, h


class MSDualTerminusAdapter(nn.Module):
    """Lightweight terminus-aware MS adapter branching off a shared pure-RoPE peptide stem.

    Receives per-residue states ``[B, L, d]`` from the shift-equivariant shared ``SequenceEncoder``,
    injects ``DualTerminusEncoder`` (b/y-ion N/C-terminus coordinates strictly downstream of the
    shared stem!), runs ``n_layers`` lightweight RoPE self-attention layers, and mean-pools.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int = 2,
        n_heads: int = 8,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        *,
        discrete_dual_terminus: bool = False,
        use_qk_norm: bool = False,
        use_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        from .binding_interfaces import (
            DualTerminusEncoder,
            RoPESelfAttentionBlock,
            make_norm_layer,
        )

        self.d_model = int(d_model)
        eff_dff = int(d_ff) if d_ff is not None else max(2 * self.d_model, 512)
        self.dual_term_enc = DualTerminusEncoder(
            self.d_model,
            suppress_open_groove=False,
            discrete_closed_slots=bool(discrete_dual_terminus),
        )
        self.in_drop = nn.Dropout(p=dropout)
        self.layers = nn.ModuleList(
            [
                RoPESelfAttentionBlock(
                    self.d_model,
                    n_heads,
                    eff_dff,
                    dropout=dropout,
                    use_qk_norm=bool(use_qk_norm),
                    use_rmsnorm=bool(use_rmsnorm),
                )
                for _ in range(max(1, int(n_layers)))
            ]
        )
        self.norm: nn.Module = make_norm_layer(self.d_model, use_rmsnorm=bool(use_rmsnorm))

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Transform ``states [B, L, d]`` + ``mask [B, L]`` (1=valid) -> ``pooled [B, d]``."""
        bs, l_len, _ = states.shape
        seq_lengths = mask.sum(dim=1)
        has_content = seq_lengths > 0
        valid_f = mask.to(dtype=states.dtype).unsqueeze(-1)
        zeros_open = torch.zeros((bs,), device=states.device, dtype=states.dtype)
        h = (
            states
            + self.dual_term_enc(
                seq_lengths.to(dtype=torch.long).clamp_min(1),
                l_len,
                zeros_open,
                p_valid=valid_f,
            )
        ) * valid_f
        h = self.in_drop(h)
        attn_mask = mask == 0
        attn_mask[:, 0] = attn_mask[:, 0] & has_content
        for layer in self.layers:
            h = layer(h, attn_mask)
        h = self.norm(h)
        pooled = (h * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        return pooled * has_content.to(dtype=pooled.dtype).unsqueeze(-1)


class ProjectionHead(nn.Module):
    """MLP projection head with L2 normalization.

    Used for contrastive learning objectives.
    """

    def __init__(self, d_in: int, d_out: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = hidden or d_in * 2
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project and L2 normalize.

        Args:
            x: (batch, d_in)
        Returns:
            (batch, d_out), L2 normalized
        """
        return l2_normalize(self.net(x))
