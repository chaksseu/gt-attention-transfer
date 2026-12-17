"""Edit one 512 x 512 image with a ground-truth mask and SD3.5 Medium."""

import argparse
from pathlib import Path

from PIL import Image
import torch

from inputs import patch_mask, pie_sample
from transfer import BASELINES, COMPONENTS, REGIONS, install, region_indices, validate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--mask", type=Path, help="White = edit, black = preserve")
    parser.add_argument("--source-prompt")
    parser.add_argument("--target-prompt")
    parser.add_argument("--pie-root", type=Path)
    parser.add_argument("--sample-id", help="PIE-Bench key, including leading zeros")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    parser.add_argument(
        "--offline", action="store_true", help="Use local model files only"
    )
    parser.add_argument("--components", choices=COMPONENTS, default="qkv")
    parser.add_argument(
        "--logit-strength",
        type=float,
        default=1.0,
        help="Source fraction before softmax for logit or logit-v (0 to 1)",
    )
    parser.add_argument(
        "--value-strength",
        type=float,
        default=1.0,
        help="Source fraction for V when selected (0 to 1)",
    )
    parser.add_argument("--regions", nargs="+", choices=REGIONS, default=["NN"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=33)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--output", type=Path, required=True, help="New PNG file")
    args = parser.parse_args()
    try:
        validate(args.components, args.logit_strength, args.value_strength)
    except ValueError as exc:
        parser.error(str(exc))
    custom = (args.image, args.mask, args.source_prompt, args.target_prompt)
    if args.pie_root or args.sample_id:
        if not (args.pie_root and args.sample_id) or any(custom):
            parser.error(
                "Use --pie-root and --sample-id together, without custom inputs."
            )
    elif not all(custom):
        parser.error("Supply --image, --mask, --source-prompt and --target-prompt.")
    if args.steps < 1 or not 0 <= args.cfg < float("inf"):
        parser.error("Expected positive steps and finite nonnegative CFG.")
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new .png output path.")
    return args


@torch.inference_mode()
def edit(
    pipe,
    image,
    src,
    tgt,
    pairs,
    components,
    steps,
    cfg,
    seed,
    logit_strength=1.0,
    value_strength=1.0,
):
    """Run a source-conditioned pass and a noise-to-image editing step at each sigma."""
    device = pipe._execution_device
    vae = pipe.vae
    model = pipe.transformer
    dtype = model.dtype
    positive, negative, pooled, neg_pool = pipe.encode_prompt(
        tgt, None, None, device=device, do_classifier_free_guidance=True
    )
    context = torch.cat((negative, positive))
    pool = torch.cat((neg_pool, pooled))
    if components not in BASELINES:
        source, _, source_pool, _ = pipe.encode_prompt(
            src, None, None, device=device, do_classifier_free_guidance=False
        )
        pixels = pipe.image_processor.preprocess(image).to(device, vae.dtype)
        latent = vae.encode(pixels).latent_dist.mode()
        clean = ((latent - vae.config.shift_factor) * vae.config.scaling_factor).float()

    rng = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn((1, 16, 64, 64), generator=rng).to(device)
    x = eps
    pipe.scheduler.set_timesteps(steps, device=device)
    sigmas = pipe.scheduler.sigmas.tolist()
    if sigmas[0] != 1 or sigmas[-1] != 0:
        raise ValueError("Expected a flow schedule from sigma=1 to sigma=0.")

    def predict(state, times, tokens, summary):
        return model(
            hidden_states=state.to(dtype),
            timestep=times,
            encoder_hidden_states=tokens,
            pooled_projections=summary,
            return_dict=False,
        )[0].float()

    with install(model, pairs, components, logit_strength, value_strength):
        for i, t in enumerate(pipe.scheduler.timesteps):
            if components not in BASELINES:
                # Processors retain features only until the following edit pass.
                predict(torch.lerp(clean, eps, sigmas[i]), t[None], source, source_pool)
            u, c = predict(x.expand(2, -1, -1, -1), t.expand(2), context, pool).chunk(2)
            x = x + (sigmas[i + 1] - sigmas[i]) * (u + cfg * (c - u))

    if not torch.isfinite(x).all():
        raise ArithmeticError("Non-finite final latent")
    decoded = vae.decode(
        x.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor,
        return_dict=False,
    )[0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0]


def main():
    args = parse_args()
    if args.pie_root:
        image, mask, src, tgt = pie_sample(args.pie_root, args.sample_id)
    else:
        image = Image.open(args.image).convert("RGB")
        mask = Image.open(args.mask).convert("L")
        src, tgt = args.source_prompt, args.target_prompt
    if image.size != (512, 512) or image.size != mask.size:
        raise ValueError("Use a matching 512 x 512 image and mask.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This runner requires a CUDA GPU with bfloat16 support.")
    pairs = (
        region_indices(patch_mask(mask).cuda(), args.regions)
        if args.components not in BASELINES
        else []
    )
    from diffusers import StableDiffusion3Pipeline

    torch.backends.cuda.matmul.allow_tf32 = True
    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        local_files_only=args.offline,
        use_safetensors=True,
    ).to("cuda")
    if (
        len(pipe.transformer.transformer_blocks) != 24
        or pipe.transformer.config.patch_size != 2
    ):
        raise ValueError("Use an SD3.5 Medium checkpoint.")
    result = edit(
        pipe,
        image,
        src,
        tgt,
        pairs,
        args.components,
        args.steps,
        args.cfg,
        args.seed,
        args.logit_strength,
        args.value_strength,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        result.save(stream, format="PNG")


if __name__ == "__main__":
    main()
