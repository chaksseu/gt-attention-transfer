"""Conditional, mass-preserving image-to-image attention transfer for SD3.5."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F

REGIONS = ("NN", "NE", "EN", "EE", "ALL")
COMPONENTS = ("none", "q", "k", "v", "qk", "qv", "kv", "qkv")


def region_indices(edit_mask, regions):
    """First letter selects query rows. Second letter selects key/value columns."""
    if (
        not regions
        or len(set(regions)) != len(regions)
        or not set(regions) <= set(REGIONS)
    ):
        raise ValueError("Specify one or more distinct II regions.")
    if "ALL" in regions:
        if len(regions) != 1:
            raise ValueError("ALL uses one joint image region. Use ALL alone.")
        image = torch.arange(edit_mask.numel(), device=edit_mask.device)
        return [(image, image)]
    ids = {"N": torch.where(~edit_mask)[0], "E": torch.where(edit_mask)[0]}
    pairs = [(ids[r], ids[c]) for r, c in regions]
    if any(not len(r) or not len(c) for r, c in pairs):
        raise ValueError("The mask leaves a selected region empty at patch resolution.")
    return pairs


def transfer(target, source, pairs, components):
    """Inputs are (Q,K,V) in [batch, heads, tokens, channels] layout.

    Keep the original attention mass for each selected key group, per row and
    head. Only replace that group's contribution to the attention output.
    """
    q, k, v = (x.float() for x in target)
    scale = q.shape[-1] ** -0.5
    prob = ((q @ k.transpose(-1, -2)) * scale).softmax(-1)
    out = prob @ v
    for rows, cols in pairs:
        base = prob[..., rows[:, None], cols]
        old = v.index_select(2, cols)
        values = source[2].index_select(2, cols).float() if "v" in components else old
        if "q" in components or "k" in components:
            queries = (
                (source[0] if "q" in components else q).index_select(2, rows).float()
            )
            keys = (source[1] if "k" in components else k).index_select(2, cols).float()
            logits = (queries @ keys.transpose(-1, -2)) * scale
            weights = logits.softmax(-1) * base.sum(-1, keepdim=True)
        else:
            weights = base
        out[:, :, rows] += weights @ values - base @ old
    return out


def project(attn, image, text):
    """Use the model's own Q/K norms, including the added text projections."""

    def heads(x, norm):
        x = x.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        return norm(x) if norm is not None else x

    def joint(x, y, nx=None, ny=None):
        return torch.cat([heads(x, nx), heads(y, ny)], dim=2)

    return (
        joint(attn.to_q(image), attn.add_q_proj(text), attn.norm_q, attn.norm_added_q),
        joint(attn.to_k(image), attn.add_k_proj(text), attn.norm_k, attn.norm_added_k),
        joint(attn.to_v(image), attn.add_v_proj(text)),
    )


class JointTransfer:
    """One source pass (batch 1) followed by one CFG edit pass (batch 2)."""

    def __init__(self, original, pairs, components):
        self.original = original
        self.pairs = pairs
        self.components = components
        self.source = None

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None
    ):
        if attention_mask is not None or encoder_hidden_states is None:
            raise ValueError(
                "Expected SD3.5 joint attention without an attention mask."
            )
        batch, n_image, _ = hidden_states.shape
        qkv = project(attn, hidden_states, encoder_hidden_states)
        if batch == 1 and self.source is None:
            self.source = tuple(x[:, :, :n_image] for x in qkv)
            return self.original(attn, hidden_states, encoder_hidden_states)
        if batch != 2 or self.source is None:
            raise RuntimeError("Expected alternating source and CFG passes.")

        uncond = F.scaled_dot_product_attention(*(x[:1] for x in qkv))
        cond = transfer(
            tuple(x[1:] for x in qkv), self.source, self.pairs, self.components
        )
        self.source = None
        both = torch.cat([uncond, cond.to(uncond.dtype)]).transpose(1, 2).flatten(2)
        image, text = both[:, :n_image], both[:, n_image:]
        image = attn.to_out[1](attn.to_out[0](image))
        if not attn.context_pre_only:
            text = attn.to_add_out(text)
        return image, text


@contextmanager
def install(model, pairs, components):
    """Leave secondary self-attention layers and the no-transfer baseline native."""
    if components not in COMPONENTS:
        raise ValueError("Unknown transfer components")
    if components == "none":
        yield
        return
    original = model.attn_processors
    processors = {
        name: JointTransfer(proc, pairs, components)
        if name.endswith(".attn.processor")
        else proc
        for name, proc in original.items()
    }
    if sum(isinstance(p, JointTransfer) for p in processors.values()) != len(
        model.transformer_blocks
    ):
        raise ValueError("Unexpected joint-attention layout.")
    try:
        model.set_attn_processor(processors)
        yield
    finally:
        model.set_attn_processor(original)
