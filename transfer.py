"""Conditional, mass-preserving image-to-image attention transfer for SD3.5."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F

REGIONS = ("NN", "NE", "EN", "EE", "ALL")
LOGIT_MODES = ("logit", "logit-v")
BASELINES = ("none", "none-native")
COMPONENTS = (*BASELINES, "q", "k", "v", "qk", "qv", "kv", "qkv", *LOGIT_MODES)


def validate(components, logit_strength, value_strength):
    if components not in COMPONENTS:
        raise ValueError("Unknown transfer components")
    if not 0 <= logit_strength <= 1 or not 0 <= value_strength <= 1:
        raise ValueError("Transfer strengths must be in [0, 1].")
    if logit_strength != 1 and components not in LOGIT_MODES:
        raise ValueError("Logit strength requires logit or logit-v.")
    if value_strength != 1 and (components in BASELINES or "v" not in components):
        raise ValueError("Value strength requires a component containing V.")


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


def transfer(target, source, pairs, components, logit_strength=1.0, value_strength=1.0):
    """Inputs are (Q,K,V) in [batch, heads, tokens, channels] layout.

    Keep the original attention mass for each selected key group, per row and
    head. Only replace that group's contribution to the attention output.
    """
    q, k, v = (x.float() for x in target)
    scale = q.shape[-1] ** -0.5
    prob = ((q @ k.transpose(-1, -2)) * scale).softmax(-1)
    out = prob @ v
    if components in BASELINES:
        return out
    use_logits = components in LOGIT_MODES
    for rows, cols in pairs:
        base = prob[..., rows[:, None], cols]
        old = v.index_select(2, cols)
        values = old
        if "v" in components:
            donor = source[2].index_select(2, cols).float()
            values = (
                donor if value_strength == 1 else torch.lerp(old, donor, value_strength)
            )

        def scores(query, key):
            u = query.index_select(2, rows).float()
            w = key.index_select(2, cols).float()
            return (u @ w.transpose(-1, -2)) * scale

        weights = base
        if use_logits and logit_strength > 0:
            # Mix scaled scores BEFORE the regional softmax, never probabilities.
            logits = scores(source[0], source[1])
            if logit_strength < 1:
                logits = torch.lerp(scores(q, k), logits, logit_strength)
            weights = logits.softmax(-1) * base.sum(-1, keepdim=True)
        elif "q" in components or "k" in components:
            logits = scores(
                source[0] if "q" in components else q,
                source[1] if "k" in components else k,
            )
            weights = logits.softmax(-1) * base.sum(-1, keepdim=True)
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

    def __init__(self, original, pairs, components, logit_strength, value_strength):
        self.original = original
        self.pairs = pairs
        self.components = components
        self.logit_strength = logit_strength
        self.value_strength = value_strength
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
        if batch == 1 and self.source is None and self.components != "none":
            self.source = tuple(x[:, :, :n_image] for x in qkv)
            return self.original(attn, hidden_states, encoder_hidden_states)
        if batch != 2 or (self.source is None and self.components != "none"):
            raise RuntimeError("Expected alternating source and CFG passes.")

        uncond = F.scaled_dot_product_attention(*(x[:1] for x in qkv))
        cond = transfer(
            tuple(x[1:] for x in qkv),
            self.source,
            self.pairs,
            self.components,
            self.logit_strength,
            self.value_strength,
        )
        self.source = None
        both = torch.cat([uncond, cond.to(uncond.dtype)]).transpose(1, 2).flatten(2)
        image, text = both[:, :n_image], both[:, n_image:]
        image = attn.to_out[1](attn.to_out[0](image))
        if not attn.context_pre_only:
            text = attn.to_add_out(text)
        return image, text


@contextmanager
def install(model, pairs, components, logit_strength=1.0, value_strength=1.0):
    """Use the same FP32 conditional attention for the baseline and edits."""
    validate(components, logit_strength, value_strength)
    if components == "none-native":
        yield
        return
    original = model.attn_processors
    processors = {
        name: JointTransfer(proc, pairs, components, logit_strength, value_strength)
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
