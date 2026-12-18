"""Architecture-based training FLOPs.

One multiply-add = two FLOPs. Embeddings, LM heads, normalization, bias,
activations, softmax, routing selection, optimizer updates and recomputation
are excluded. Linear/convolution contractions and learned gates ARE counted.
No parameter-count shortcut or automatic inference from a model name is used.
See assets/data/open_weight_models_on_261016/FLOPS_ESTIMATE.md for sources,
formula scopes, examples and differences from published compute conventions.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, Tuple


def _positive(name, value, *, zero=False, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (not zero and value == 0)
            or (integer and int(value) != value)):
        raise ValueError("{} must be a {}{} number".format(
            name, "nonnegative " if zero else "positive ", "integer " if integer else ""))
    return value


@dataclass(frozen=True)
class Workload:
    """Processed tokens and a histogram of actual independent sequence lengths.

    Histogram entries are (length, relative number of sequences), NOT token
    fractions. A packed block with cross-document attention disabled must be
    described by its constituent documents, not the packed maximum length.
    Counts are scaled to `tokens`; fractional final batches are an expectation.
    """
    tokens: float
    lengths: Tuple[Tuple[int, float], ...]

    def __post_init__(self):
        _positive("tokens", self.tokens)
        if not self.lengths:
            raise ValueError("At least one actual training sequence length is required")
        for length, count in self.lengths:
            _positive("sequence length", length, integer=True)
            _positive("sequence count", count)
        if not math.isfinite(sum(n * c for n, c in self.lengths)):
            raise ValueError("Sequence histogram overflows")

    @classmethod
    def uniform(cls, tokens, sequence_length):
        return cls(tokens, ((sequence_length, 1),))

    @classmethod
    def from_dict(cls, value):
        allowed = {"tokens", "sequence_length", "sequence_histogram", "name", "scope"}
        if set(value) - allowed:
            raise ValueError("Unknown workload fields: {}".format(set(value) - allowed))
        if ("sequence_length" in value) == ("sequence_histogram" in value):
            raise ValueError("Supply exactly one of sequence_length / sequence_histogram")
        lengths = value.get("sequence_histogram", ((value.get("sequence_length"), 1),))
        return cls(value["tokens"], tuple(tuple(x) for x in lengths))

    def sequences(self):
        scale = self.tokens / sum(length * count for length, count in self.lengths)
        return tuple((length, count * scale) for length, count in self.lengths)

    def sum_over_sequences(self, fn):
        return sum(count * fn(length) for length, count in self.sequences())


@dataclass
class Flops:
    """A component ledger. Backward is explicit to support detached indexers."""
    components: Dict[str, Dict[str, float]] = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def add(self, name, forward, backward_operands=2):
        _positive(name + " forward FLOPs", forward, zero=True)
        if backward_operands not in (0, 1, 2):
            raise ValueError("backward_operands must be 0, 1 or 2")
        row = self.components.setdefault(name, {"forward": 0.0, "backward": 0.0})
        row["forward"] += forward
        row["backward"] += forward * backward_operands
        return self

    def merge(self, other, prefix="", scale=1):
        _positive("scale", scale, zero=True)
        for key, value in other.components.items():
            row = self.components.setdefault(prefix + key, {"forward": 0.0, "backward": 0.0})
            for direction in ("forward", "backward"):
                row[direction] += scale * value[direction]
        for note in other.notes:
            if note not in self.notes:
                self.notes.append(note)
        return self

    @property
    def forward(self):
        return sum(x["forward"] for x in self.components.values())

    @property
    def backward(self):
        return sum(x["backward"] for x in self.components.values())

    @property
    def total(self):
        return self.forward + self.backward

    def to_dict(self):
        return {"forward": self.forward, "backward": self.backward, "total": self.total,
                "components": {k: dict(v, total=sum(v.values())) for k, v in self.components.items()},
                "notes": self.notes}


def _dims(**values):
    for name, value in values.items():
        _positive(name, value, integer=True)


def projection_flops(work, input_dim, output_dim, *, name="projection", backward_operands=2):
    _dims(input_dim=input_dim, output_dim=output_dim)
    return Flops().add(name, 2 * work.tokens * input_dim * output_dim, backward_operands)


def attention_pairs(work, *, mask="causal", window=None, top_k=None, exact=False):
    """Leading-term causal pairs S²/2 by default; exact=True includes diagonal.

    Window/top_k includes the current token. For a capped causal row count the
    leading term is S*w-w²/2, NOT S*w/2. For an arbitrary sparse mask use the
    explicit `pairs_per_token` argument of attn_flops / mla_flops instead.
    """
    if mask not in ("causal", "bidirectional"):
        raise ValueError("Unknown attention mask: " + str(mask))
    if window is not None and top_k is not None:
        raise ValueError("Window and top_k overlap cannot be inferred; supply explicit pairs")
    cap = window if window is not None else top_k
    if cap is not None:
        _dims(pair_cap=cap)
    if mask != "causal" and cap is not None:
        raise ValueError("Capped masks currently require causal attention")

    def count(s):
        if mask == "bidirectional":
            return s * s
        w = s if cap is None else min(s, cap)
        return (w * (w + 1) / 2 + (s - w) * w) if exact else (s * w - w * w / 2)
    return work.sum_over_sequences(count)


def _pairs(work, mask, window, top_k, exact, pairs_per_token):
    if pairs_per_token is not None:
        _positive("pairs_per_token", pairs_per_token, zero=True)
        if window is not None or top_k is not None:
            raise ValueError("Explicit pairs cannot be combined with a window/top_k")
        return work.tokens * pairs_per_token
    return attention_pairs(work, mask=mask, window=window, top_k=top_k, exact=exact)


def attn_flops(work, hidden_size, num_heads, head_dim, *, num_kv_heads=None,
               value_dim=None, mask="causal", window=None, top_k=None,
               exact=False, pairs_per_token=None, output_gate=False,
               relative_position_scores=False, reuse_kv=False, sink_tokens=0):
    """MHA / GQA / MQA, global / SWA / explicitly sparse attention.

    Train core = 6 * pairs * Hq * (dq+dv). With dq=dv and causal
    pairs=S²/2 this is 6 * number_of_sequences * S² * Hq * dq.
    With CLA only the producer pays K/V projection cost. Every reader pays
    for QK and AV, including its gradients into the shared K/V activations.
    Learned KV slots are visible in every row, outside the token mask.
    """
    kv = num_heads if num_kv_heads is None else num_kv_heads
    v = head_dim if value_dim is None else value_dim
    _dims(hidden_size=hidden_size, num_heads=num_heads, head_dim=head_dim,
          num_kv_heads=kv, value_dim=v)
    if num_heads % kv:
        raise ValueError("num_heads must be divisible by num_kv_heads")
    if not isinstance(reuse_kv, bool):
        raise ValueError("reuse_kv must be boolean")
    result = Flops()
    for name, a, b in (("q", hidden_size, num_heads * head_dim),
                       ("k", hidden_size, kv * head_dim),
                       ("v", hidden_size, kv * v), ("o", num_heads * v, hidden_size)):
        if reuse_kv and name in ("k", "v"):
            continue
        result.merge(projection_flops(work, a, b, name=name))
    pairs = _pairs(work, mask, window, top_k, exact, pairs_per_token)
    _positive("sink_tokens", sink_tokens, zero=True, integer=True)
    pairs += work.tokens * sink_tokens
    result.add("qk", 2 * pairs * num_heads * head_dim)
    result.add("av", 2 * pairs * num_heads * v)
    if relative_position_scores:
        result.add("q_relative_position", 2 * pairs * num_heads * head_dim)
    if output_gate:
        result.merge(projection_flops(work, hidden_size, num_heads * v, name="output_gate"))
    return result


def cross_attn_flops(work, hidden_size, encoder_hidden_size, encoder_length,
                     num_heads, head_dim, *, num_kv_heads=None, value_dim=None):
    """Decoder cross-attention; encoder blocks are counted in a separate call."""
    _dims(encoder_hidden_size=encoder_hidden_size, encoder_length=encoder_length)
    result = attn_flops(work, hidden_size, num_heads, head_dim,
                        num_kv_heads=num_kv_heads, value_dim=value_dim,
                        pairs_per_token=encoder_length)
    kv = num_heads if num_kv_heads is None else num_kv_heads
    v = head_dim if value_dim is None else value_dim
    source_tokens = work.sum_over_sequences(lambda _: encoder_length)
    source = Workload.uniform(source_tokens, encoder_length)
    for name, width in (("k", kv * head_dim), ("v", kv * v)):
        del result.components[name]
        result.merge(projection_flops(source, encoder_hidden_size, width, name=name))
    return result


def mlp_flops(work, hidden_size, intermediate_size, *, gated=True):
    """Two projections for GELU/ReLU FFN; three for SwiGLU/GeGLU."""
    result = projection_flops(work, hidden_size, intermediate_size, name="up")
    result.merge(projection_flops(work, intermediate_size, hidden_size, name="down"))
    if gated:
        result.merge(projection_flops(work, hidden_size, intermediate_size, name="gate"))
    return result


def moe_flops(work, hidden_size, expert_size, num_experts, top_k, *, gated=True,
              shared_experts=0, shared_expert_size=None, latent_size=None,
              shared_input="full", router_input="full", router="linear",
              routed_fraction=1.0, shared_gate=False):
    """Selected experts + all shared experts + router + optional latent adapter.

    `routed_fraction` is the surviving fraction of top-k assignments after token
    dropping (not capacity padding). Default is dropless. A single down/up
    adapter surrounds the routed expert sum; a full-width shared expert bypasses
    it. Shared expert width is per expert, never silently inferred.
    """
    _dims(hidden_size=hidden_size, expert_size=expert_size,
          num_experts=num_experts, top_k=top_k)
    _positive("shared_experts", shared_experts, zero=True, integer=True)
    _positive("routed_fraction", routed_fraction, zero=True)
    if top_k > num_experts or routed_fraction > 1:
        raise ValueError("top_k <= num_experts and routed_fraction <= 1 are required")
    if shared_input not in ("full", "latent") or router_input not in ("full", "latent"):
        raise ValueError("Input space must be full or latent")
    if latent_size is None and (shared_input == "latent" or router_input == "latent"):
        raise ValueError("A latent input requires latent_size")
    if router not in ("linear", "hash"):
        raise ValueError("Router must be linear or hash; use custom matmuls for other routers")
    latent = hidden_size if latent_size is None else latent_size
    _dims(latent_size=latent)
    result = Flops()
    if router == "linear":
        result.merge(projection_flops(work, hidden_size if router_input == "full" else latent,
                                      num_experts, name="router"))
    result.merge(mlp_flops(work, latent, expert_size, gated=gated), "routed.", top_k * routed_fraction)
    if latent_size is not None:
        result.merge(projection_flops(work, hidden_size, latent, name="latent_down"))
        result.merge(projection_flops(work, latent, hidden_size, name="latent_up"))
    if shared_experts:
        if shared_expert_size is None:
            raise ValueError("shared_expert_size is required for shared experts")
        result.merge(mlp_flops(work, hidden_size if shared_input == "full" else latent,
                               shared_expert_size, gated=gated), "shared.", shared_experts)
        if shared_gate:
            result.merge(projection_flops(work, hidden_size, shared_experts, name="shared_gate"))
    elif shared_expert_size is not None or shared_gate:
        raise ValueError("Shared configuration supplied with zero shared experts")
    if routed_fraction < 1:
        result.notes.append("Routed expert work discounts explicitly supplied dropped assignments.")
    return result


def mla_flops(work, hidden_size, num_heads, qk_nope_dim, qk_rope_dim,
              value_dim, kv_rank, *, q_rank=None, window=None, top_k=None,
              exact=False, pairs_per_token=None, output_gate=False, sink_tokens=0):
    """Unabsorbed TRAINING MLA. Low-rank norms and RoPE arithmetic excluded.

    The latent KV cache / absorbed inference path is not used to price training.
    RoPE dimensions still participate in QK matmuls even for a no-RoPE variant.
    """
    _dims(hidden_size=hidden_size, num_heads=num_heads, qk_nope_dim=qk_nope_dim,
          value_dim=value_dim, kv_rank=kv_rank)
    _positive("qk_rope_dim", qk_rope_dim, zero=True, integer=True)
    qdim = qk_nope_dim + qk_rope_dim
    result = Flops()
    if q_rank is None:
        result.merge(projection_flops(work, hidden_size, num_heads * qdim, name="q"))
    else:
        result.merge(projection_flops(work, hidden_size, q_rank, name="q_down"))
        result.merge(projection_flops(work, q_rank, num_heads * qdim, name="q_up"))
    result.merge(projection_flops(work, hidden_size, kv_rank + qk_rope_dim, name="kv_down_rope"))
    result.merge(projection_flops(work, kv_rank, num_heads * (qk_nope_dim + value_dim), name="kv_up"))
    result.merge(projection_flops(work, num_heads * value_dim, hidden_size, name="o"))
    pairs = _pairs(work, "causal", window, top_k, exact, pairs_per_token)
    _positive("sink_tokens", sink_tokens, zero=True, integer=True)
    pairs += work.tokens * sink_tokens
    result.add("qk", 2 * pairs * num_heads * qdim)
    result.add("av", 2 * pairs * num_heads * value_dim)
    if output_gate:
        result.merge(projection_flops(work, hidden_size, num_heads * value_dim, name="output_gate"))
    return result


def compressed_attn_flops(work, hidden_size, num_heads, head_dim, q_rank,
                          output_groups, output_rank, compression, *, window=128,
                          index_heads=64, index_dim=128, index_top_k=1024,
                          dense_mode=False, index_backward_operands=2,
                          selected_index_loss=False):
    """DeepSeek-V4 SWA + HCA/CSA, unabsorbed training projections.

    Mirrors Megatron's explicit forward ledger, with causal compressed-pair
    counts. Compression boundary rounding and elementwise pooling are omitted.
    Indexer differentiation is explicit; default is the Megatron training
    estimate (two gradients). selected_index_loss instead models a detached
    indexer trained on the retained pairs, as in DeepSeek-V3.2 Eq. 4.
    Neither convention identifies a private V4 training kernel.
    """
    _dims(hidden_size=hidden_size, num_heads=num_heads, head_dim=head_dim,
          q_rank=q_rank, output_groups=output_groups, output_rank=output_rank)
    if compression not in (0, 4, 128) or num_heads % output_groups:
        raise ValueError("Expected V4 compression 0/4/128 and divisible output groups")
    if selected_index_loss and (compression != 4 or dense_mode or index_backward_operands != 2):
        raise ValueError("Selected index loss requires a sparse CSA indexer and no gradient override")
    result = Flops()
    for name, a, b in (("q_down", hidden_size, q_rank),
                       ("q_up", q_rank, num_heads * head_dim),
                       ("kv", hidden_size, head_dim),
                       ("o_grouped", num_heads * head_dim, output_rank),
                       ("o_up", output_groups * output_rank, hidden_size)):
        result.merge(projection_flops(work, a, b, name=name))
    result.add("swa_qk_av", 4 * num_heads * head_dim * attention_pairs(work, window=window))
    if compression:
        overlap = 2 if compression == 4 else 1
        for name in ("compressed_kv", "compressed_gate"):
            result.merge(projection_flops(work, hidden_size, overlap * head_dim, name=name))
        sparse = compression == 4 and not dense_mode
        pairs = attention_pairs(work, top_k=index_top_k * compression if sparse else None) / compression
        result.add("compressed_qk_av", 4 * num_heads * head_dim * pairs)
        if sparse:
            _dims(index_heads=index_heads, index_dim=index_dim, index_top_k=index_top_k)
            for name, a, b in (("index_q", q_rank, index_heads * index_dim),
                               ("index_weight", hidden_size, index_heads),
                               ("index_kv", hidden_size, 2 * index_dim),
                               ("index_gate", hidden_size, 2 * index_dim)):
                result.merge(projection_flops(work, a, b, name=name,
                                               backward_operands=1 if selected_index_loss else index_backward_operands))
            result.add("index_scores", 2 * index_heads * index_dim * attention_pairs(work) / compression,
                       backward_operands=0 if selected_index_loss else index_backward_operands)
            if selected_index_loss:
                result.components["index_scores"]["backward"] = 4 * index_heads * index_dim * pairs
    result.notes.append("V4 compressed attention uses leading-order causal pairs; indexer backward follows an explicit scenario. Not measured kernel FLOPs.")
    return result


def mhc_flops(work, hidden_size, streams=4, *, readout=False):
    """mHC gates and residual mixing; norms/Sinkhorn/elementwise scales excluded."""
    _dims(hidden_size=hidden_size, streams=streams)
    outputs = streams if readout else streams * (streams + 2)
    result = projection_flops(work, streams * hidden_size, outputs, name="mix_gates")
    result.add("read", 2 * work.tokens * streams * hidden_size)
    if not readout:
        result.add("residual_mix", 2 * work.tokens * streams * streams * hidden_size)
    return result


def attention_residual_flops(work, hidden_size, sources):
    """K3 depth-attention score projection and weighted residual aggregation."""
    _dims(hidden_size=hidden_size, sources=sources)
    return Flops().add("scores", 2 * work.tokens * sources * hidden_size).add(
        "weighted_read", 2 * work.tokens * sources * hidden_size)


def dsa_indexer_flops(work, hidden_size, query_input_size, num_heads, head_dim,
                      *, train_indexer, sparse_loss_top_k=None, exact=False):
    """Detached-input DSA indexer; never indiscriminately multiply it by three.

    With an indexer loss, projections have wgrad but no input dgrad; score
    matmuls have dq/dk, optionally restricted to selected pairs. Without the
    indexer loss it is forward-only. Norm, ReLU, head reduction/top-k excluded.
    """
    _dims(hidden_size=hidden_size, query_input_size=query_input_size,
          num_heads=num_heads, head_dim=head_dim)
    result = Flops()
    for name, a, b in (("q", query_input_size, num_heads * head_dim),
                       ("k", hidden_size, head_dim), ("weights", hidden_size, num_heads)):
        result.merge(projection_flops(work, a, b, name=name,
                                      backward_operands=1 if train_indexer else 0))
    pairs = attention_pairs(work, exact=exact)
    result.add("scores", 2 * pairs * num_heads * head_dim, 0)
    if train_indexer:
        bwd_pairs = attention_pairs(work, top_k=sparse_loss_top_k, exact=exact)
        result.components["scores"]["backward"] = 4 * bwd_pairs * num_heads * head_dim
    elif sparse_loss_top_k is not None:
        raise ValueError("A sparse indexer loss requires train_indexer=True")
    return result


def msa_flops(work, hidden_size, num_heads, num_kv_heads, head_dim, index_dim,
              block_size, top_blocks):
    """MiniMax-M3 MSA, Algorithm 1. Current block uses one selection slot.

    Count valid causal pairs including the diagonal. Each complete past
    block contributes B tokens. A query in the current block reads only
    the visible prefix. Index Q/K are detached from the backbone and
    receive weight gradients. KL differentiates selected token scores.
    """
    _dims(index_dim=index_dim, block_size=block_size, top_blocks=top_blocks)

    def selected(s):
        full, tail = divmod(s, block_size)
        k = min(full, top_blocks - 1)
        past = k * (k - 1) // 2 + (full - k) * k
        return (past * block_size**2 + full * block_size * (block_size + 1) // 2
                + tail * k * block_size + tail * (tail + 1) // 2)

    pairs = work.sum_over_sequences(selected)
    result = attn_flops(work, hidden_size, num_heads, head_dim, num_kv_heads=num_kv_heads,
                        pairs_per_token=pairs / work.tokens)
    for key, width in (("index_q", num_kv_heads * index_dim), ("index_k", index_dim)):
        result.merge(projection_flops(work, hidden_size, width, name=key, backward_operands=1))
    result.add("index_scores", 2 * num_kv_heads * index_dim * attention_pairs(work, exact=True), 0)
    result.components["index_scores"]["backward"] = 4 * num_kv_heads * index_dim * pairs
    result.notes.append("MSA counts visible tokens in selected blocks, dense index search and selected KL score gradients.")
    return result


def _chunk_moments(work, chunk_size, padded):
    _dims(chunk_size=chunk_size)
    def moments(s):
        full, tail = divmod(s, chunk_size)
        sizes = [(chunk_size, full)]
        if tail:
            sizes.append((chunk_size if padded else tail, 1))
        return [sum(count * n ** power for n, count in sizes) for power in (1, 2, 3)]
    return tuple(work.sum_over_sequences(lambda s: moments(s)[i]) for i in range(3))


def lightning_attn_flops(work, hidden_size, num_heads, head_dim, *, value_dim=None,
                         output_gate=True, algorithm, chunk_size=None,
                         chunk_mask="causal", padded_chunks=False, exact=False):
    """MiniMax-style MHA linear attention, not GQA or quadratic softmax.

    Recurrent core: K^T V + Q state, 4*T*H*dk*dv forward FLOPs.
    Chunked core: same state contractions + masked intra-chunk QK and AV.
    `chunk_mask='dense'` reproduces Algorithm 1's literal full block matmuls;
    'causal' discounts the triangular mask. Neither claims kernel profiling.
    """
    v = head_dim if value_dim is None else value_dim
    result = attn_flops(work, hidden_size, num_heads, head_dim, value_dim=v,
                        pairs_per_token=0, output_gate=output_gate)
    del result.components["qk"], result.components["av"]
    if algorithm == "recurrent":
        if chunk_size is not None or padded_chunks:
            raise ValueError("Chunk settings do not apply to recurrent attention")
        result.add("state_update_read", 4 * work.tokens * num_heads * head_dim * v)
        result.notes.append("Recurrent linear-attention contraction budget; not chunk-kernel execution FLOPs.")
    elif algorithm == "chunked":
        t, squares, _ = _chunk_moments(work, chunk_size, padded_chunks)
        if chunk_mask not in ("causal", "dense"):
            raise ValueError("chunk_mask must be causal or dense")
        pairs = squares if chunk_mask == "dense" else (squares + (t if exact else 0)) / 2
        result.add("state_update_read", 4 * t * num_heads * head_dim * v)
        result.add("intra_qk", 2 * pairs * num_heads * head_dim)
        result.add("intra_av", 2 * pairs * num_heads * v)
        result.notes.append("Lightning chunked contractions include intra-chunk work; initial/final state matmuls are retained.")
    else:
        raise ValueError("Lightning algorithm must be recurrent or chunked")
    return result


def delta_attn_flops(work, hidden_size, num_heads, head_dim, *, value_dim=None,
                     algorithm, chunk_size=None, conv_kernel=0,
                     decay_gate_rank=None, output_gate_rank=None,
                     scalar_decay=False, output_gate=True, beta=True,
                     padded_chunks=False):
    """KDA / gated delta attention with explicit gate projections.

    Kimi §6.3 Eq.13 is a forward leading-term core budget (Eq.14's reference
    attention is also forward). `chunked` uses 6*T*d² + 3*T*C*d + T*C²
    per head, then accounts for two matmul gradients. This is NOT an exact
    count of the fused backward kernel or Appendix C's unoptimized pseudocode.
    """
    v = head_dim if value_dim is None else value_dim
    result = attn_flops(work, hidden_size, num_heads, head_dim, value_dim=v, pairs_per_token=0)
    del result.components["qk"], result.components["av"]
    _positive("conv_kernel", conv_kernel, zero=True, integer=True)
    if conv_kernel:
        result.add("short_conv", 2 * work.tokens * num_heads * (2 * head_dim + v) * conv_kernel)
    # A low-rank gate consists of two learned matmuls; gate nonlinearities are excluded.
    for name, rank, width in (("decay_gate", decay_gate_rank, num_heads if scalar_decay else num_heads * head_dim),
                              ("output_gate", output_gate_rank, num_heads * v)):
        if name == "output_gate" and not output_gate:
            if rank is not None:
                raise ValueError("output_gate_rank requires output_gate=True")
            continue
        if rank is None:
            result.merge(projection_flops(work, hidden_size, width, name=name))
        else:
            result.merge(projection_flops(work, hidden_size, rank, name=name + ".down"))
            result.merge(projection_flops(work, rank, width, name=name + ".up"))
    if beta:
        result.merge(projection_flops(work, hidden_size, num_heads, name="beta"))
    if algorithm == "recurrent":
        if chunk_size is not None or padded_chunks:
            raise ValueError("Chunk settings do not apply to recurrent attention")
        result.add("delta_state", 6 * work.tokens * num_heads * head_dim * v)
        result.notes.append("Recurrent delta-rule contraction budget; excludes chunk solve/WY work.")
    elif algorithm == "chunked":
        if v != head_dim:
            raise ValueError("KDA Eq.13 requires equal key/value head dimensions; use recurrent or custom matmuls")
        t, squares, cubes = _chunk_moments(work, chunk_size, padded_chunks)
        result.add("delta_state", 6 * t * num_heads * head_dim ** 2)
        result.add("chunk_interactions", 3 * squares * num_heads * head_dim)
        result.add("chunk_solve", cubes * num_heads)
        result.notes.append("KDA chunk core: Kimi Linear §6.3 Eq.13; backward estimated as twice forward, not measured.")
    else:
        raise ValueError("Delta algorithm must be recurrent or chunked")
    return result


def gated_deltanet_flops(work, hidden_size, num_key_heads, num_value_heads,
                         key_head_dim, value_head_dim, *, conv_kernel=4,
                         algorithm="chunked", chunk_size=64, padded_chunks=True):
    """Grouped Q/K Gated DeltaNet, following Qwen3-Next's released reference.

    Projections and convolution precede Q/K head repetition. State contractions
    use the value-head count. Chunk mode counts the explicit masked dense
    matmuls and row-wise WY solve in torch_chunk_gated_delta_rule (v4.57.1),
    not Kimi KDA's optimized leading-term formula or measured training kernels.
    Two matrix-gradient budgets are added; elementwise gates/norms are omitted.
    """
    _dims(hidden_size=hidden_size, num_key_heads=num_key_heads,
          num_value_heads=num_value_heads, key_head_dim=key_head_dim,
          value_head_dim=value_head_dim, conv_kernel=conv_kernel)
    if num_value_heads % num_key_heads:
        raise ValueError("Value heads must be divisible by key heads")
    qk, v = num_key_heads * key_head_dim, num_value_heads * value_head_dim
    result = Flops()
    for name, a, b in (("q", hidden_size, qk), ("k", hidden_size, qk),
                       ("v", hidden_size, v), ("output_gate", hidden_size, v),
                       ("beta", hidden_size, num_value_heads),
                       ("decay_gate", hidden_size, num_value_heads), ("o", v, hidden_size)):
        result.merge(projection_flops(work, a, b, name=name))
    result.add("short_conv", 2 * work.tokens * (2 * qk + v) * conv_kernel)
    if algorithm == "recurrent":
        t = work.tokens
        result.notes.append("DeltaNet recurrent contractions only; chunk/WY overhead excluded.")
    elif algorithm == "chunked":
        t, squares, cubes = _chunk_moments(work, chunk_size, padded_chunks)
        for name, dim in (("chunk_kk", key_head_dim), ("wy_v", value_head_dim),
                          ("wy_k", key_head_dim), ("chunk_qk", key_head_dim),
                          ("chunk_av", value_head_dim)):
            result.add(name, 2 * squares * num_value_heads * dim)
        # sum_{i=1}^{C-1} 2*i*i for the source's row * submatrix contraction.
        result.add("chunk_solve", num_value_heads * (2*cubes - 3*squares + t) / 3)
        result.notes.append("DeltaNet chunk budget: explicit masked dense reference matmuls + WY row solve; backward = 2x forward. Training kernel/chunk choice undisclosed.")
    else:
        raise ValueError("DeltaNet algorithm must be recurrent or chunked")
    for name in ("state_predict", "state_read", "state_write"):
        result.add(name, 2 * t * num_value_heads * key_head_dim * value_head_dim)
    return result


def kimi_linear_flops(work, hidden_size, num_heads, head_dim, *, algorithm="chunked",
                      chunk_size=64, conv_kernel=4, gate_rank=None, padded_chunks=False):
    """Kimi KDA module. The hybrid model's MLA/MoE layers are separate modules."""
    rank = head_dim if gate_rank is None else gate_rank
    return delta_attn_flops(work, hidden_size, num_heads, head_dim,
                            algorithm=algorithm, chunk_size=chunk_size,
                            conv_kernel=conv_kernel, decay_gate_rank=rank,
                            output_gate_rank=rank, padded_chunks=padded_chunks)


def mamba2_flops(work, hidden_size, inner_size, num_heads, state_dim, num_groups,
                 *, algorithm, chunk_size=None, conv_kernel=4,
                 padded_chunks=False, chunk_mask="causal"):
    """Mamba-2/SSD matmul-equivalent contractions, excluding elementwise scan.

    B,C are grouped. The reference SSD computes CB^T once per group BEFORE
    applying head-specific decays. State writes, reads and local mixing of X
    are per value head. 'causal' discounts both local products, 'dense' prices
    full squares, 'dense_cb' prices full CB^T and causal mixing of X.
    """
    _dims(hidden_size=hidden_size, inner_size=inner_size, num_heads=num_heads,
          state_dim=state_dim, num_groups=num_groups, conv_kernel=conv_kernel)
    if inner_size % num_heads or num_heads % num_groups:
        raise ValueError("inner_size/num_heads and num_heads/num_groups must be integral")
    result = projection_flops(work, hidden_size,
                              2 * inner_size + 2 * num_groups * state_dim + num_heads, name="in")
    result.merge(projection_flops(work, inner_size, hidden_size, name="out"))
    result.add("short_conv", 2 * work.tokens * (inner_size + 2 * num_groups * state_dim) * conv_kernel)
    if algorithm == "recurrent":
        if chunk_size is not None or padded_chunks or chunk_mask != "causal":
            raise ValueError("Chunk settings do not apply to recurrent SSD")
        t = work.tokens
    elif algorithm == "chunked":
        if chunk_mask not in ("causal", "dense_cb", "dense"):
            raise ValueError("Unknown SSD chunk mask")
        t, squares, _ = _chunk_moments(work, chunk_size, padded_chunks)
        cb_pairs = squares / 2 if chunk_mask == "causal" else squares
        mix_pairs = squares if chunk_mask == "dense" else squares / 2
        result.add("intra_cb", 2 * cb_pairs * num_groups * state_dim)
        result.add("intra_mix", 2 * mix_pairs * inner_size)
        result.notes.append("SSD: grouped CB^T and per-head mixing of X. Chunk mask: " + chunk_mask + ".")
    else:
        raise ValueError("SSD algorithm must be recurrent or chunked")
    result.add("state_update_read", 4 * t * inner_size * state_dim)
    result.notes.append("Mamba-2 excludes elementwise discretization and scan arithmetic. Chunk backward is a matmul estimate.")
    return result


def custom_matmuls_flops(work, operations, *, source):
    """Explicit extension for unsupported variants / MTP / compressed attention.

    Each operation supplies m,n,k,batches_per_token and backward_operands.
    Embedding/unembedding operations are intentionally prohibited.
    """
    if not source or not operations:
        raise ValueError("Custom operations require source and a nonempty operation list")
    result = Flops()
    for op in operations:
        if set(op) != {"name", "m", "n", "k", "batches_per_token", "backward_operands"}:
            raise ValueError("Custom matmul requires explicit name, m,n,k, batches_per_token, backward_operands")
        if any(x in op["name"].lower() for x in ("embed", "lm_head", "logit")):
            raise ValueError("Embedding/unembedding is outside this estimator's scope")
        _dims(m=op["m"], n=op["n"], k=op["k"])
        _positive("batches_per_token", op["batches_per_token"])
        result.add(op["name"], 2 * work.tokens * op["batches_per_token"] * op["m"] * op["n"] * op["k"],
                   op["backward_operands"])
    result.notes.append("Custom operator ledger: " + source)
    return result


MODULES = {"attention": attn_flops, "cross_attention": cross_attn_flops,
           "mlp": mlp_flops, "moe": moe_flops, "mla": mla_flops, "msa": msa_flops,
           "dsa_indexer": dsa_indexer_flops, "lightning": lightning_attn_flops,
           "kimi_linear": kimi_linear_flops, "gated_delta": delta_attn_flops,
           "gated_deltanet": gated_deltanet_flops,
           "mamba2": mamba2_flops, "custom_matmuls": custom_matmuls_flops,
           "compressed_attention": compressed_attn_flops, "mhc": mhc_flops,
           "attention_residual": attention_residual_flops}


def flops_estimate(model, *, tokens=None, sequence_length=None, phases=None):
    """Sum actual module operations over layers and training-length phases.

    model = {"name": ..., "layers": [{"repeat": L, "modules": [
        {"kind": "attention", ...}, {"kind": "moe", ...}]}]}
    No unknown dimensions or architecture kinds are silently approximated.
    """
    if set(model) - {"name", "layers", "sources", "scope"}:
        raise ValueError("Unknown model fields; supply module dimensions, not a parameter count")
    if not model.get("layers"):
        raise ValueError("Explicit layers/modules are required")
    if phases is None:
        phases = [{"tokens": tokens, "sequence_length": sequence_length}]
    elif tokens is not None or sequence_length is not None:
        raise ValueError("Supply phases OR tokens/sequence_length, not both")
    if not phases:
        raise ValueError("At least one training phase is required")
    total = Flops()
    phase_results = []
    total_tokens = 0
    for phase in phases:
        # Continued pre-training can change the number of auxiliary MTP blocks.
        # Phase-specific layers use the same explicit operator schema as the base model.
        work = Workload.from_dict({key: value for key, value in phase.items()
                                   if key not in ('layers', 'indexer_only')})
        phase_layers = phase.get('layers', model['layers'])
        if not phase_layers:
            raise ValueError('A phase must contain explicit layers/modules')
        budget = Flops()
        indexer_only = phase.get('indexer_only', False)
        if not isinstance(indexer_only, bool):
            raise ValueError("indexer_only must be a boolean")
        trained_indexer = False
        for index, layer in enumerate(phase_layers):
            if set(layer) - {"repeat", "modules", "name"}:
                raise ValueError("Unknown layer fields")
            repeat = layer.get("repeat", 1)
            _dims(repeat=repeat)
            if not layer.get("modules"):
                raise ValueError("Each layer must have explicit modules")
            for j, spec in enumerate(layer["modules"]):
                kwargs = dict(spec)
                kind = kwargs.pop("kind")
                if kind not in MODULES:
                    raise ValueError("Unsupported module: " + str(kind))
                try:
                    module = MODULES[kind](work, **kwargs)
                except (TypeError, ValueError) as error:
                    raise ValueError("Layer {} / {}: {}".format(index + 1, kind, error)) from error
                if indexer_only:
                    if kind == "dsa_indexer":
                        trained_indexer |= kwargs["train_indexer"]
                    else:
                        # A frozen teacher provides targets without a dgrad chain.
                        for row in module.components.values():
                            row["backward"] = 0
                budget.merge(module, "layer_group_{}.{}.{}.".format(index + 1, j + 1, kind), repeat)
        if indexer_only and not trained_indexer:
            raise ValueError("Indexer-only warmup needs a trainable DSA indexer")
        total.merge(budget)
        total_tokens += work.tokens
        phase_results.append({"name": phase.get("name", "phase_{}".format(len(phase_results) + 1)),
                              "tokens": work.tokens, "sequence_histogram": work.lengths,
                              "scope": phase.get("scope", ""), **budget.to_dict()})
    if not math.isfinite(total.total):
        raise ValueError("FLOPs overflow; check dimensions/token counts")
    categories = defaultdict(float)
    for key, row in total.components.items():
        categories[key.split(".")[2]] += sum(row.values())
    return {"model": model.get("name", "custom"), "tokens": total_tokens,
            "flops_per_token": total.total / total_tokens, **total.to_dict(),
            "by_module": dict(categories), "phases": phase_results,
            "scope": "Training matmul/contraction estimate; embedding and LM head excluded; no recomputation.",
            "model_scope": model.get("scope", ""), "sources": model.get("sources", [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON with model and phases")
    parser.add_argument("--model-id", help="Select one entry from model_flops_configs.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        if args.model_id:
            entry = next((m for m in config["models"] if m["id"] == args.model_id), None)
            if entry is None:
                raise ValueError("No complete config for model: " + args.model_id)
            config = {"model": entry["model"], "phases": entry["phases"]}
        result = flops_estimate(**config)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
