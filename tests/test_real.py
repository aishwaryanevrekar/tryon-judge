import numpy as np
import pytest
from PIL import Image, ImageDraw

from synth import real
from synth.generate import GenConfig

GREY = (120, 120, 120)


def marked(anchor=(500, 500), along=120):
    """A grey photo with a red dot on the anchor and a blue dot ``along`` pixels down the axis."""
    im = Image.new("RGB", (1000, 1000), GREY)
    d = ImageDraw.Draw(im)
    for (x, y), c in ((anchor, (255, 0, 0)), ((anchor[0], anchor[1] + along), (0, 0, 255))):
        d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=c)
    return im


def centre(im, color):
    a = np.asarray(im).astype(int)
    ys, xs = np.nonzero(np.abs(a - color).sum(-1) < 90)
    return np.array([xs.mean(), ys.mean()])


def row(kind="ring"):
    return {"file": "p.jpg", "kind": kind, "anchor": [500, 500], "axis": [0.0, 1.0], "width": 90, "source": "s", "person": "s:1"}


@pytest.mark.parametrize("turn", [-170, -90, -45, 30, 90, 135, 179])
def test_anchor_and_axis_turn_with_the_photo(turn):
    im, anchor, axis, ref, used = real.crop(np.random.default_rng(3), marked(), row(), 640, False, turn)
    assert used == turn and im.size == (640, 640) and type(ref) is float
    assert np.linalg.norm(centre(im, (255, 0, 0)) - anchor) < 2.5
    towards = centre(im, (0, 0, 255)) - centre(im, (255, 0, 0))
    assert towards / np.linalg.norm(towards) @ axis > 0.999
    assert np.linalg.norm(towards) == pytest.approx(120 * ref / 90, rel=0.02)


@pytest.mark.parametrize("turn", [-135, -45, 17, 90, 160])
def test_no_empty_corners(turn):
    for seed in range(20):
        im, anchor, *_ = real.crop(np.random.default_rng(seed), Image.new("RGB", (415, 415), GREY), row() | {"anchor": [208, 208], "width": 90}, 640, False, turn)
        assert (np.asarray(im) == GREY).all()
        assert (np.abs(anchor - 320) < 0.2 * 640).all()


def test_stays_upright_when_the_anchor_is_at_the_edge():
    r = row() | {"anchor": [500, 90]}
    a = real.crop(np.random.default_rng(1), marked((500, 90)), r, 640, False, 45)
    b = real.crop(np.random.default_rng(1), marked((500, 90)), r, 640, False)
    assert a[4] == 0 and a[0].tobytes() == b[0].tobytes()


@pytest.mark.parametrize("split,kind,turned", [("train", "ring", True), ("val", "bracelet", True), ("test_seen", "ring", False),
                                               ("test_unseen", "bracelet", False), ("train", "earring", False), ("train", "necklace", False),
                                               ("val", "bindi", False)])
def test_only_training_and_validation_hands_are_turned(tmp_path, split, kind, turned):
    (tmp_path / "img").mkdir()
    marked().save(tmp_path / "img" / "p.jpg")
    cfg = GenConfig(size=128)
    seen = ["turn_deg" in real.frame(split, i, [row(kind)], tmp_path, cfg)[1] for i in range(6)]
    assert all(seen) if turned else not any(seen)
