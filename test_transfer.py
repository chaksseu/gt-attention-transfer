"""Small CPU checks. No checkpoints, data, or network required."""

import unittest

import torch
from PIL import Image

from inputs import patch_mask
from transfer import COMPONENTS, install, region_indices, transfer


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
            for flags in COMPONENTS[1:]:
                actual = transfer(self.target, self.source, pairs, flags)
                expected = base @ v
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
            with install(model, pairs, "qkv"):
                model(**source)
                result = model(**edit).sample
            torch.testing.assert_close(native[0], result[0])
            self.assertFalse(torch.allclose(native[1], result[1]))
            with self.assertRaises(RuntimeError), install(model, pairs, "qkv"):
                model(**edit)
        self.assertEqual(model.attn_processors, original)


if __name__ == "__main__":
    unittest.main()
