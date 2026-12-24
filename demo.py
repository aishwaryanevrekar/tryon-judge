# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "torchvision", "transformers>=5.2", "peft>=0.18", "accelerate", "pillow", "pillow-heif", "numpy", "mediapipe", "gradio>=6", "huggingface_hub"]
# ///
"""TryOn-Judge on your own computer (Apple, NVIDIA or plain CPU).

    uv run demo.py                    opens a page in the browser: put jewellery on your own photo, or drop in a try-on picture
    uv run demo.py photo.jpg ...      prints the verdict for each picture and saves photo_judged.jpg next to it

The trained part is read from model/lora; the base model (about 4.5 GB) is downloaded once on the first run.
Everything runs on this computer. Pictures you mark as correct or wrong are kept in my_tries/ and are not sent anywhere.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train.measure_first import MODEL, PROMPT, to_standard  # noqa: E402

SIZE = 640
TRIES = ROOT / "my_tries"
WORDS = {"floating_offset": "It is not where it belongs", "wrong_scale": "Wrong size", "wrong_rotation": "Tilted the wrong way",
         "missing_occlusion": "A part that should be hidden is showing"}


@lru_cache(1)
def load(adapter: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading the model on {dev} ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32 if dev == "cpu" else torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload().to(dev).eval()
    return model, AutoProcessor.from_pretrained(adapter), dev


def judge(img, adapter: str) -> dict:
    """Verdict, defects, probability of a fault, the model's own measurements and the picture with the faulty item boxed."""
    import torch
    from PIL import Image, ImageDraw

    model, proc, dev = load(adapter)
    img = img.convert("RGB")
    text = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
                                    add_generation_prompt=True, tokenize=False)
    enc = proc(images=[img.resize((SIZE, SIZE), Image.BICUBIC)], text=[text], add_special_tokens=False, return_tensors="pt").to(dev)
    t = time.time()
    with torch.inference_mode():
        o = model.generate(**enc, max_new_tokens=160, do_sample=False, output_scores=True, return_dict_in_generate=True)
    new = o.sequences[0, enc["input_ids"].shape[1]:].tolist()
    tok = getattr(proc, "tokenizer", proc)
    raw = tok.decode(new, skip_special_tokens=True).strip()
    ids = [tok.encode(v, add_special_tokens=False)[0] for v in ("pass", "fail")]
    k = next((k for k in range(len(new) - 1, -1, -1) if new[k] in ids), None)
    p = None if k is None else float(torch.softmax(o.scores[k][0, ids].float().cpu(), 0)[1])
    try:
        std, m = json.loads(to_standard(raw)), json.loads(raw)
    except json.JSONDecodeError:
        return {"verdict": "unreadable answer", "raw": raw, "image": img, "seconds": time.time() - t}
    if std.get("bbox"):
        w, h = img.size
        b, img = std["bbox"], img.copy()
        ImageDraw.Draw(img).rectangle([b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000], outline=(236, 50, 60), width=max(3, w // 160))
    return {"verdict": std["verdict"], "defects": std["defects"], "p_fail": p, "reason": std["reason"], "measured": m, "image": img, "seconds": time.time() - t}


def explain(r: dict) -> str:
    if "measured" not in r:
        return f"### The answer could not be read\n\n{r['raw']}"
    m, sure = r["measured"], r["p_fail"] if r["verdict"] == "fail" else 1 - (r["p_fail"] or 0)
    L = [f"### {m['kind'].replace('_', ' ').capitalize()}: {'looks right' if r['verdict'] == 'pass' else 'has a fault'}  ({100 * sure:.0f}% sure)", ""]
    L += [f"- {WORDS[d]}" for d in r["defects"]]
    L += ["", f"Measured: {m['offset']} body-part widths from its place, {m['scale']} times the natural size"
          + (f", {m['tilt']} degrees off" if m["tilt"] is not None else "") + f". Took {r['seconds']:.0f} s."]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pictures", nargs="*", type=Path)
    ap.add_argument("--adapter", default=str(ROOT / "model" / "lora"))
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args()
    from PIL import Image
    from pillow_heif import register_heif_opener

    register_heif_opener()  # iPhone photos
    for f in a.pictures:
        r = judge(Image.open(f), a.adapter)
        r["image"].save(f.with_name(f.stem + "_judged.jpg"))
        print(f"\n{f.name}\n{explain(r)}")
    if a.pictures:
        return
    load(a.adapter)
    build_page(a.adapter).launch(inbrowser=not a.no_open)


def keep(r: dict, right: bool, real: list[str], note: str, folder: Path = TRIES) -> int:
    """Save one marked picture; returns how many there are now."""
    folder.mkdir(exist_ok=True)
    log = folder / "tries.jsonl"
    n = len(log.read_text().splitlines()) if log.exists() else 0
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{n:04d}.png"
    r["input"].save(folder / name)
    faults = r["defects"] if right else [k for k, v in WORDS.items() if v in real]
    row = {"image": name, "judge_was_right": right, "real_faults": faults, "real_verdict": "fail" if faults else "pass", "note": note,
           "judge": {k: r.get(k) for k in ("verdict", "defects", "p_fail", "measured", "raw")}, "drawn": r.get("drawn")}
    with log.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return n + 1


def build_page(adapter: str):
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    import gradio as gr

    from synth import studio
    from synth.real import KINDS

    names = {k: k.replace("_", " ").capitalize() for k in KINDS}
    ask = lambda k: f"The photo needs {studio.SEE[k]}."  # noqa: E731

    def verdict(img, drawn=None):
        r = judge(img, adapter)
        r.setdefault("defects", [])
        r.update(input=img, drawn=drawn)
        text = explain(r)
        if drawn is not None:
            truth = ", ".join(WORDS[d].lower() for d in drawn["defects"]) or "nothing wrong"
            text += f"\n\nWhat was really drawn: **{truth}**."
        return r["image"], text, r, ""

    def on_photo(photo, kind, clicks, move, scale, tilt, back, look):
        if photo is None:
            raise gr.Error("Add a photo first.")
        try:
            im = studio.tidy(photo)
            pic, p = studio.draw(im, studio.locate(im, kind, clicks), move, scale, tilt, not back, int(look))
        except ValueError as e:
            raise gr.Error(str(e)) from None
        return verdict(pic, p)

    def finished(img):
        if img is None:
            raise gr.Error("Add a picture first.")
        return verdict(studio.tidy(img, 1600))

    def click(clicks, evt):
        clicks = [*clicks, list(evt.index)][-2:]
        return clicks, f"Points marked: {len(clicks)} of 2"

    click.__annotations__["evt"] = gr.SelectData  # gradio is imported late, so it could not read this from the signature

    def mark(r, right, real, note):
        if not r:
            raise gr.Error("Judge a picture first.")
        if not right and set(real) == {WORDS[d] for d in r["defects"]}:
            raise gr.Error("Tick what is really wrong with the picture, or untick everything if it looks right.")
        n = keep(r, right, real, note)
        return f"Saved. You have marked {n} picture{'s' if n != 1 else ''}, kept in {TRIES}", None, [], ""

    with gr.Blocks(title="TryOn-Judge") as page:
        last, clicks = gr.State(None), gr.State([])
        gr.Markdown("# TryOn-Judge\nPut jewellery on your own photo, or drop in a finished try-on picture. The judge says whether it looks right and what is wrong. Everything stays on this computer.")
        with gr.Row():
            with gr.Column():
                with gr.Tab("On my photo"):
                    kind = gr.Radio([(v, k) for k, v in names.items()], value="ring", label="Product")
                    hint = gr.Markdown(ask("ring"))
                    photo = gr.Image(type="pil", label="Your photo", sources=["upload", "webcam", "clipboard"], buttons=["fullscreen"])
                    points = gr.Markdown("", visible=False)
                    move = gr.Slider(-1.5, 1.5, 0, step=0.05, label="Move sideways (0 is the right place)")
                    scale = gr.Slider(0.5, 2, 1, step=0.05, label="Size (1 is natural)")
                    tilt = gr.Slider(-75, 75, 0, step=5, label="Tilt in degrees (studs and round bindis do not tilt)")
                    back = gr.Checkbox(label="Show the hidden back part (ring, bracelet, necklace)")
                    look = gr.Slider(0, 50, 0, step=1, label="Design")
                    go = gr.Button("Put it on and judge it", variant="primary")
                with gr.Tab("A finished try-on picture"):
                    done = gr.Image(type="pil", label="Try-on picture, cropped around the jewellery", sources=["upload", "clipboard"], buttons=["fullscreen"])
                    go2 = gr.Button("Judge it", variant="primary")
                    ex = sorted(str(p) for p in (ROOT / "demo_pictures").glob("*.jpg"))
                    if ex:
                        gr.Examples(ex, done)
            with gr.Column():
                out, said = gr.Image(type="pil", label="Result (a red box marks a faulty item)", buttons=["download", "fullscreen"]), gr.Markdown()
                gr.Markdown("### Was the judge right?")
                yes = gr.Button("Correct")
                real = gr.CheckboxGroup(list(WORDS.values()), label="If it was wrong: what is really wrong with the picture? Tick nothing if it looks right.")
                note = gr.Textbox(label="Note (optional)")
                no = gr.Button("Wrong")
                saved = gr.Markdown()
        kind.change(lambda k: (ask(k), [], gr.update(visible=k == "earring", value="Points marked: 0 of 2")), kind, [hint, clicks, points])
        photo.change(lambda: ([], "Points marked: 0 of 2"), None, [clicks, points])
        photo.select(click, clicks, [clicks, points])
        go.click(on_photo, [photo, kind, clicks, move, scale, tilt, back, look], [out, said, last, saved])
        go2.click(finished, done, [out, said, last, saved])
        yes.click(lambda r, n: mark(r, True, [], n), [last, note], [saved, last, real, note])
        no.click(lambda r, x, n: mark(r, False, x, n), [last, real, note], [saved, last, real, note])
    return page


if __name__ == "__main__":
    main()
