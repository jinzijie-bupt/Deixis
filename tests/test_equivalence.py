"""Exact comparisons with the worker and trainer functions on CPU."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from deixis import pi05, pointer, scoring, xvla

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / folder) for folder in ("pointer", "xvla", "pi05", "libero")]
sys.path.append(str(ROOT / "reproduce"))
import decisions
import outcomes
import pi05_crop
import pi05_mask
import reference_frame
import train_pointer
import wrist

rng = np.random.default_rng(42)
frame = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
front = frame[:224, :224]
matrix = np.array([[190.0, 0, 128, 1], [0, 191, 128, -2], [0, 0, 1, 0], [0, 0, 0, 1]])
equal = np.testing.assert_array_equal


@pytest.mark.parametrize("answer", ["(0,1000)", "[-2.3, 1010]", "here ( 8, 9.2 )", "[0,0] (500,500)", "no point"])
def test_pointer(answer):
    pair = train_pointer.parse_pt(answer)
    assert pointer.parse_pt(answer) == pair
    if pair:
        for n in pair:
            assert pointer.denorm(n) == train_pointer.denorm(n)
            assert pointer.norm(n) == train_pointer.norm(n)
        assert pointer.parse_answer(answer) == tuple(map(train_pointer.denorm, pair))
    else:
        assert np.isnan(pointer.parse_answer(answer)).all()
    for role in ["pick", "place"]:
        assert pointer.messages(answer, role) == train_pointer.messages(answer, role)


def test_inference(monkeypatch):
    class Processor:
        tokenizer = SimpleNamespace()

        def apply_chat_template(self, messages, **options):
            assert options == dict(tokenize=False, add_generation_prompt=True)
            return messages[0]["content"][1]["text"]

        def __call__(self, text, images, padding, return_tensors):
            assert text == [
                self.apply_chat_template(
                    train_pointer.messages("test", role), tokenize=False, add_generation_prompt=True
                )
                for role in ("pick", "place")
            ]
            assert self.tokenizer.padding_side == "left"
            for image in images:
                equal(np.array(image), np.array(resized))
            return {"input_ids": torch.zeros(2, 3)}

        def batch_decode(self, tokens, skip_special_tokens):
            assert tokens.shape == (2, 1) and skip_special_tokens
            return ["(250, 125)", "[512.5, 1000]"]

    class Model:
        def generate(self, input_ids, max_new_tokens, do_sample):
            assert max_new_tokens == 24 and not do_sample
            return torch.ones(2, 4)

    monkeypatch.setattr(torch.Tensor, "cuda", lambda t: t)
    image = Image.fromarray(frame)
    resized = image.resize((512, 512), Image.Resampling.BICUBIC)
    proc, model = Processor(), Model()
    args = proc, model, [resized] * 2, ["test"] * 2, ["pick", "place"]
    expected = train_pointer.infer(*args)
    assert pointer.infer(*args) == expected
    assert list(pointer.predict(proc, model, image, "test").values()) == expected[0]


@pytest.mark.parametrize("uv", [(0.0, 0.0), (1.0, 1.0), (0.45, 0.73), (0.5, 0.5)])
def test_reference_frame(uv):
    cfg = reference_frame.make_config(crop_frac=2.0, mask_frac=0.0, z0=0.0458114250759321)
    assert xvla.uv_to_pix256(uv) == reference_frame.uv_to_pix256(uv)
    equal(xvla.crop(frame, uv, xvla.DEFAULT), reference_frame.crop(frame, uv, cfg))
    for depth in [np.zeros((256, 256)), rng.integers(0, 1111, (256, 256))]:
        z = decisions.depth_height(uv, depth, matrix)
        assert xvla.depth_height(uv, depth, matrix) == z
        origin = reference_frame.origin(uv, False, cfg, matrix, z)
        equal(xvla.reference(uv, depth, matrix), origin)
        equal(xvla.origin(uv, False, cfg, matrix, z), origin)
        if z is not None:
            equal(xvla.backproject(uv, matrix, z), reference_frame.backproject(uv, matrix, z))
        prop, act = rng.random(20), rng.random((30, 20))
        for a, b in zip(xvla.to_frame(prop, act, origin), reference_frame.to_frame(prop, act, origin)):
            equal(a, b)
        equal(xvla.restore(act, origin), decisions.restore(act.copy(), origin))
        args = prop, act, 10, 15, np.array([0.05, -0.04])
        for a, b in zip(xvla.approach_warp(*args), reference_frame.approach_warp(*args)):
            equal(a, b)


@pytest.mark.parametrize("mode", ["none", "abs"])
def test_tokens(mode):
    model = SimpleNamespace(
        point_module=SimpleNamespace(v_norm=torch.nn.LayerNorm(6)),
        gt_heat=lambda p: torch.softmax(p.repeat(1, 3), dim=1),
        tokens=lambda p, z: torch.cat([p, z], dim=1),
    )
    args = (
        model,
        torch.arange(72.0).reshape(2, 6, 6),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        {"uv_token": mode},
    )
    assert torch.equal(xvla.point_tokens(*args), reference_frame.u1_pointer_tokens(*args))


@pytest.mark.parametrize("command", [-1.0, 0.0, 0.5, 0.50001, 1.0])
@pytest.mark.parametrize("pick", [None, (0.5, 0.5), (0.99, 0.01), (np.nan, 0.0)])
def test_policy_views(command, pick):
    assert xvla.active_role(command) == decisions.role(command)
    action = np.full(7, command)
    closed = wrist.closed(action)
    assert pi05.closed(action) == closed
    place = (0.5, 0.55)
    p = [0.1, -0.2, 0.8]
    equal(pi05.project_px(matrix, p), pi05_mask.project_px(matrix, p))
    equal(pi05.ee_uv(matrix, p), pi05_mask.ee_uv(matrix, p))
    role, uv = pi05_crop.crop_target(closed, pick, place)
    assert pi05.crop_target(closed, pick, place) == (role, uv)
    for ee in [(0.0, 0.0), (0.5, 0.5), (0.5 + 68 / 256, 0.5)]:
        image, fraction = pi05_mask.apply_mask(front, pick, place, ee)
        actual, ratio = pi05.mask(front, pick, place, ee)
        equal(actual, image)
        assert ratio == fraction
        equal(pi05.wrist(front, pick, place, ee, closed), wrist.wrist(front, pick, place, ee, closed))
    for image in [frame, frame[::2, ::2]]:
        actual, meta = pi05.crop_view(image, uv, role)
        expected, info = pi05_crop.crop_view(image, uv, role)
        equal(actual, expected)
        assert meta == info
        if info["ok"]:
            raw, geom = pi05_crop.crop_native(image, uv, role)
            sample, geo = pi05.crop_native(image, uv, role)
            equal(raw, sample)
            assert geom == geo
            equal(pi05.bilinear(raw, 224), pi05_crop.bilinear(raw, 224))


def test_outcomes():
    env = SimpleNamespace(
        evaluate_conditions=lambda _: {"a": 1, "b": 1},
        env=SimpleNamespace(_check_success=lambda: False, _eval_predicate=lambda _: True),
    )
    for bench, job in [
        ("cf", dict(conditions=["a", "b"], faithful="b")),
        ("pro", {}),
        ("pro", dict(distractor="a", dest="plate")),
    ]:
        args = env, job, bench, True, {"a": False, "b": True}
        assert scoring.score_episode(*args) == decisions.score(*args)


def test_bootstrap():
    left = [
        dict(task_id=i, initial_state=j, seed=s, env_seed=7, success=int(i > j or s == 2))
        for i in range(3)
        for j in range(4)
        for s in range(3)
    ]
    right = [dict(row, success=int(row["seed"] == 1)) for row in reversed(left)]
    keys = ("task_id", "initial_state", "seed")
    args = left, right, keys, lambda r: (r["task_id"], r["initial_state"]), ("env_seed",)
    assert scoring.keyed(left, keys) == outcomes.keyed(left, keys)
    groups = outcomes.paired(*args)
    assert scoring.paired(*args) == groups
    assert scoring.interval(groups) == outcomes.interval(groups)
    assert scoring.paired_bootstrap(left, right) == outcomes.interval(groups, mode="choices")
    with pytest.raises(AssertionError):
        scoring.paired_bootstrap(left, right[:-1])


def test_loader(monkeypatch):
    calls = []
    processor = object()
    model = SimpleNamespace(cuda=lambda: calls.append("cuda") or model)

    def factory(value):
        def load(*args, **kwargs):
            calls.append((args, kwargs))
            return value

        return SimpleNamespace(from_pretrained=load)

    transformers = SimpleNamespace(AutoProcessor=factory(processor), Qwen3VLForConditionalGeneration=factory(model))
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    expected = train_pointer.load("checkpoint")
    reference = calls.copy()
    calls.clear()
    assert pointer.load("checkpoint") == expected
    assert calls == reference


def test_original_image_size():
    assert pointer.parse_answer("[250, 500]", (640, 480)) == (159.5, 239.5)


def test_point_command(tmp_path, monkeypatch, capsys):
    import json
    import runpy

    source = tmp_path / "scene.png"
    overlay = tmp_path / "overlay.png"
    Image.new("RGB", (640, 480)).save(source)
    monkeypatch.setattr(pointer, "load", lambda path: (None, SimpleNamespace(eval=lambda: None)))

    def infer(proc, model, images, texts, roles):
        assert [im.size for im in images] == [(512, 512)] * 2
        assert texts == ["move cup"] * 2
        assert tuple(roles) == ("pick", "place")
        return None, ["(250, 500)", "(750, 500)"]

    monkeypatch.setattr(pointer, "infer", infer)
    script = str(ROOT / "scripts/point.py")
    monkeypatch.setattr(sys, "argv", [script, str(source), "move cup", "--overlay", str(overlay)])
    runpy.run_path(script, run_name="__main__")
    assert json.loads(capsys.readouterr().out) == {"pick": [159.5, 239.5], "place": [479.5, 239.5]}
    with Image.open(overlay) as im:
        assert im.size == (640, 480)
        colors = {rgb for count, rgb in im.getcolors(maxcolors=640 * 480)}
        assert {(255, 0, 255), (0, 255, 255)} <= colors
