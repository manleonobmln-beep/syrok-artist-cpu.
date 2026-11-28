import io
import os
import sys

import numpy as np
import pytest
from PIL import Image
from transformers import CLIPTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from image_checks import ImageValidationError, validate_image  # noqa: E402
from prompt_utils import compress_prompt  # noqa: E402

tok = CLIPTokenizer.from_pretrained("IDKiro/sdxs-512-dreamshaper", subfolder="tokenizer")


def count(text):
    return len(tok(text, add_special_tokens=False).input_ids)


LONG = (
    "natural light, detailed anime illustration .. sequential animation keyframe 8 of 8. "
    "final aftermath: both characters remain standing at a distance, altered poses, "
    "drifting particles and dramatic quiet. keep the same two character identities, faces, "
    "hairstyles, outfits, colors, proportions, art style and background throughout the sequence. "
    "anime illustration, readable silhouettes, consistent lighting. "
    "this is one frame in the same continuous scene."
)


def test_short_prompt_untouched():
    r = compress_prompt("a red fox in snow", count)
    assert not r["changed"] and r["prompt"] == "a red fox in snow"


def test_long_prompt_fits_and_keeps_scene_details():
    assert count(LONG) > 75
    r = compress_prompt(LONG, count)
    assert r["final_tokens"] <= 75 and r["changed"] and not r["truncated"]
    for keep in ("natural light", "both characters remain standing", "drifting particles", "readable silhouettes"):
        assert keep in r["prompt"]
    assert "keyframe" not in r["prompt"] and "throughout" not in r["prompt"]
    assert any("keyframe 8 of 8" in d for d in r["dropped"])


def test_very_long_prompt_drops_whole_phrases_only():
    text = "a dragon over a castle, " + ", ".join(f"banner number {i} fluttering" for i in range(60))
    r = compress_prompt(text, count)
    assert r["final_tokens"] <= 75
    assert r["prompt"].startswith("dragon over castle")  # fillers (a/the) removed only when over budget
    assert all(p.strip().endswith("fluttering") or p.strip() == "dragon over castle" for p in r["prompt"].split(","))


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(b, format="PNG")
    return b.getvalue()


def gradient():
    x = np.linspace(0, 255, 128)
    img = np.stack([np.tile(x, (128, 1)), np.tile(x[::-1], (128, 1)), np.tile(x[:, None], (1, 128))], axis=2)
    img = img + np.random.default_rng(0).normal(0, 2, img.shape)
    return np.clip(img, 0, 255)


def test_accepts_smooth_image():
    m = validate_image(png(gradient()), "png", (128, 128))
    assert m["passed"] and m["width"] == 128


@pytest.mark.parametrize("arr,why", [
    (np.full((64, 64, 3), 120), "flat"),
    (np.random.default_rng(1).integers(0, 256, (128, 128, 3)), "noise"),
])
def test_rejects_degenerate(arr, why):
    with pytest.raises(ImageValidationError):
        validate_image(png(arr), "png", arr.shape[:2])


def test_rejects_wrong_format_size_and_garbage():
    data = png(gradient())
    with pytest.raises(ImageValidationError):
        validate_image(data, "jpeg")
    with pytest.raises(ImageValidationError):
        validate_image(data, "png", (256, 256))
    with pytest.raises(ImageValidationError):
        validate_image(b"not an image", "png")
