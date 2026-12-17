"""Small CPU checks. No checkpoints, data, or network required."""

import unittest

import torch
from PIL import Image

from inputs import patch_mask
from transfer import BASELINES, COMPONENTS, install, region_indices, transfer, validate


class TransferTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.edit = torch.tensor([False, True, True, False])
        self.target = tuple(torch.randn(1, 2, 6, 4) for _ in range(3))
        self.source = tuple(torch.randn(1, 2, 4, 4) for _ in range(3))

    def test_patch_threshold(self):
        mask = Image.new("L", (512, 512))
        mask.paste(255, (0, 0, 8, 16))
        mask.paste(255, (16, 0, 23, 16))
        self.assertEqual(patch_mask(mask).nonzero().flatten().tolist(), [0])

    def test_invalid_regions(self):
        for regions in (["ALL", "NN"], ["NN", "NN"], [], ["XX"]):
            with self.assertRaises(ValueError):
                region_indices(self.edit, regions)

    def test_all_components_against_rowwise_calculation(self):
        q, k, v = self.target
        base = ((q @ k.transpose(-2, -1)) / 2).softmax(-1)
        for regions in (["NE"], ["NN", "EE"], ["NN", "NE", "EN", "EE"], ["ALL"]):
            pairs = region_indices(self.edit, regions)
            for flags in COMPONENTS:
                if flags in BASELINES:
                    continue
                actual = transfer(self.target, self.source, pairs, flags)
                expected = base @ v
                flags = {"logit": "qk", "logit-v": "qkv"}.get(flags, flags)
                sq, sk, sv = [
                    s if flag in flags else t
                    for flag, s, t in zip("qkv", self.source, self.target)
                ]
                for rows, cols in pairs:
                    for i in rows.tolist():
                        logits = (sq[:, :, i, None] * sk[:, :, cols]).sum(-1) / 2
                        old = base[:, :, i, cols]
                        new = old.sum(-1, keepdim=True) * logits.softmax(-1)
                        expected[:, :, i] += (
                            new.unsqueeze(-1) * sv[:, :, cols]
                            - old.unsqueeze(-1) * v[:, :, cols]
                        ).sum(-2)
                torch.testing.assert_close(actual, expected)

    def test_logit_and_value_interpolation(self):
        q, k, v = self.target
        sq, sk, sv = self.source
        pairs = region_indices(self.edit, ["NE"])
        base = ((q @ k.transpose(-1, -2)) / 2).softmax(-1)
        for alpha, beta in [(0, 0), (0.25, 0.75), (0.5, 0.5), (0.5, 1), (1, 0), (1, 1)]:
            expected = base @ v
            for row in (0, 3):
                # A row-wise reference, with different query and key regions.
                target = (q[:, :, row, None] * k[:, :, 1:3]).sum(-1) / 2
                donor = (sq[:, :, row, None] * sk[:, :, 1:3]).sum(-1) / 2
                w = ((1 - alpha) * target + alpha * donor).softmax(-1)
                old = base[:, :, row, 1:3]
                w = w * old.sum(-1, keepdim=True)
                values = (1 - beta) * v[:, :, 1:3] + beta * sv[:, :, 1:3]
                expected[:, :, row] += (
                    w.unsqueeze(-1) * values - old.unsqueeze(-1) * v[:, :, 1:3]
                ).sum(-2)
            actual = transfer(self.target, self.source, pairs, "logit-v", alpha, beta)
            torch.testing.assert_close(actual, expected)
            if beta == 0:
                torch.testing.assert_close(
                    transfer(self.target, self.source, pairs, "logit", alpha), expected
                )

    def test_logit_endpoints(self):
        pairs = region_indices(self.edit, ["NN", "EN", "EE"])
        args = (self.target, self.source, pairs)
        for a, b in [("logit", "qk"), ("logit-v", "qkv")]:
            torch.testing.assert_close(
                transfer(*args, a), transfer(*args, b), rtol=0, atol=0
            )
        torch.testing.assert_close(transfer(*args, "logit", 0), transfer(*args, "none"))
        torch.testing.assert_close(transfer(*args, "logit-v", 0), transfer(*args, "v"))

    def test_invalid_strengths(self):
        for args in [
            ("logit", -0.1, 1),
            ("logit-v", 1, 1.1),
            ("qk", 0.5, 1),
            ("logit", 1, 0.5),
            ("logit", float("nan"), 1),
        ]:
            with self.assertRaises(ValueError):
                validate(*args)

    def test_sd3_processor_and_restoration(self):
        from diffusers import SD3Transformer2DModel

        model = SD3Transformer2DModel(
            sample_size=4,
            num_layers=2,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            caption_projection_dim=16,
            pooled_projection_dim=16,
            pos_embed_max_size=4,
            dual_attention_layers=(0,),
            qk_norm="rms_norm",
        ).eval()

        def inputs(batch):
            return dict(
                hidden_states=torch.randn(batch, 16, 4, 4),
                timestep=torch.ones(batch),
                encoder_hidden_states=torch.randn(batch, 3, 16),
                pooled_projections=torch.randn(batch, 16),
            )

        source, edit = inputs(1), inputs(2)
        original = model.attn_processors
        pairs = region_indices(self.edit, ["NN"])
        with torch.inference_mode():
            native = model(**edit).sample
            with install(model, [], "none-native"):
                self.assertEqual(model.attn_processors, original)
            with install(model, [], "none"):
                baseline = model(**edit).sample
            torch.testing.assert_close(native, baseline)
            for mode, strength in [("qkv", 1), ("logit", 0.5), ("logit-v", 1)]:
                with install(model, pairs, mode, strength):
                    model(**source)
                    result = model(**edit).sample
                torch.testing.assert_close(native[0], result[0])
                self.assertFalse(torch.allclose(native[1], result[1]))
            with install(model, pairs, "logit", 0):
                model(**source)
                torch.testing.assert_close(
                    model(**edit).sample, baseline, rtol=0, atol=0
                )
            with self.assertRaises(RuntimeError), install(model, pairs, "qkv"):
                model(**edit)
        self.assertEqual(model.attn_processors, original)


if __name__ == "__main__":
    unittest.main()
