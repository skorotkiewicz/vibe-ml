#!/usr/bin/env python3
"""make_colab.py - generate a self-contained Colab notebook for vibe-writing LoRA.

Embeds vibe_data.py, finetune_vibe.py and vibe_write.py from this directory
into the notebook via %%writefile cells, so nothing else needs uploading.

  python make_colab.py    # writes vibe_finetune_colab.ipynb
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def embed(fname):
    src = (HERE / fname).read_text(encoding="utf-8")
    return code(f"%%writefile {fname}\n{src}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="vibe_finetune_colab.ipynb")
    args = ap.parse_args(argv)

    for f in ("vibe_data.py", "finetune_vibe.py", "vibe_write.py"):
        if not (HERE / f).exists():
            sys.exit(f"missing {f} next to make_colab.py")

    intro = (
        "# Vibe writing LM - LoRA fine-tune\n\n"
        "Teach a small Qwen model to translate blind keyboard mashes into prose.\n\n"
        "1. Runtime > Change runtime type > GPU (T4 is enough for a 0.8B LoRA).\n"
        "2. Run all cells. Training takes roughly 15-30 min on a T4.\n"
        "3. The last cells test the model and download the adapter zip.\n\n"
        "If the default model repo id is unavailable, set MODEL_ID to a small "
        "Qwen you can access, for example Qwen/Qwen3-0.6B."
    )
    install = "!nvidia-smi\n!pip -q install -U transformers peft trl datasets accelerate"
    config = (
        'MODEL_ID = "Qwen/Qwen3.5-0.8B"  # fallback: "Qwen/Qwen3-0.6B"\n'
        "EXAMPLES = 4000\n"
        "EPOCHS = 2\n"
        "BATCH, ACCUM, LR, MAX_LEN = 8, 2, 2e-4, 512\n"
        'OUT = "vibe-lora"\n'
        'CORPUS = None      # optional: upload your own .txt, then set e.g. "my_writing.txt"\n'
        "USE_DRIVE = False  # True: also copy the adapter zip to Google Drive"
    )
    build = (
        "import vibe_data\n"
        'argv = ["build", "--out", "vibe_train.jsonl", "--examples", str(EXAMPLES)]\n'
        'if CORPUS: argv += ["--corpus", CORPUS]\n'
        "vibe_data.main(argv)"
    )
    train = (
        "import finetune_vibe\n"
        "finetune_vibe.main([\n"
        '    "--model", MODEL_ID, "--data", "vibe_train.jsonl", "--out", OUT,\n'
        '    "--epochs", str(EPOCHS), "--batch", str(BATCH), "--accum", str(ACCUM),\n'
        '    "--lr", str(LR), "--max-len", str(MAX_LEN),\n'
        "])"
    )
    test = (
        "import torch\n"
        "from transformers import AutoTokenizer\n"
        "from peft import PeftModel\n"
        "from finetune_vibe import load_causal_lm\n"
        "from vibe_data import build_messages, detect_mood, render_chat\n\n"
        "tok = AutoTokenizer.from_pretrained(OUT)\n"
        'base = load_causal_lm(MODEL_ID, torch.float16, "auto")\n'
        "m = PeftModel.from_pretrained(base, OUT).eval()\n\n"
        'for mash in ["asdf jkl; asdfgh jkl; asdf jkl;",\n'
        '             "QWERT!! ASDF!! ZXCV!! QWER!!",\n'
        '             "uiop jkl; bnm, uiop jkl; bnm,..."]:\n'
        "    mood = detect_mood(mash)\n"
        "    prompt = render_chat(tok, build_messages(mash, mood), add_generation_prompt=True)\n"
        '    ids = tok(prompt, return_tensors="pt").to(m.device)\n'
        '    print("mash:", mash, "| mood:", mood)\n'
        "    out = m.generate(**ids, max_new_tokens=160, do_sample=True,\n"
        "                     temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)\n"
        '    print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True), "\\n")'
    )
    interactive = (
        "# Optional: mash with your eyes closed, press Enter to decode. /quit to stop.\n"
        "import vibe_write\n"
        'vibe_write.main(["--model", MODEL_ID, "--adapter", OUT])'
    )
    save = (
        "import shutil\n"
        'shutil.make_archive("vibe-lora", "zip", OUT)\n'
        "if USE_DRIVE:\n"
        "    from google.colab import drive\n"
        '    drive.mount("/content/drive")\n'
        '    shutil.copy("vibe-lora.zip", "/content/drive/MyDrive/vibe-lora.zip")\n'
        "try:\n"
        "    from google.colab import files\n"
        '    files.download("vibe-lora.zip")\n'
        "except ImportError:\n"
        '    print("saved vibe-lora.zip")'
    )

    cells = [
        md(intro), code(install),
        embed("vibe_data.py"), embed("finetune_vibe.py"), embed("vibe_write.py"),
        code(config), code(build), code(train),
        md("## Quick test"), code(test),
        md("## Write by vibe"), code(interactive),
        md("## Download the adapter"), code(save),
    ]
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    Path(args.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out} ({len(cells)} cells)")
    print("open it in Colab, pick a GPU runtime, run all")


if __name__ == "__main__":
    main()
