#!/usr/bin/env python3
"""vibe_write.py - close your eyes, mash the keyboard, press Enter.

  python vibe_write.py --adapter vibe-lora
  python vibe_write.py --adapter vibe-lora --merge-out vibe-merged
"""
import argparse
import json
import sys
from pathlib import Path

from vibe_data import MOODS, build_messages, detect_mood, render_chat

GREEN, DIM, BOLD, RESET = "\033[32m", "\033[2m", "\033[1m", "\033[0m"

HELP = """/help            show commands
/mood            show current mood mode
/mood <name>     force mood (calm joyful melancholy angry dreamy chaotic)
/mood auto       detect mood from the mash again
/temp <0.1-2.0>  set sampling temperature
/save            append the last mash/text pair to the training file
/quit            exit"""


def base_from_adapter(adapter):
    cfg = Path(adapter) / "adapter_config.json"
    if cfg.exists():
        return json.loads(cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="base model id; default: read from adapter config")
    ap.add_argument("--adapter", default="vibe-lora")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--mood", default=None, choices=MOODS)
    ap.add_argument("--max-new", type=int, default=0, help="0 = scale with mash length")
    ap.add_argument("--merge-out", default=None, help="merge LoRA into base, save, exit")
    ap.add_argument("--save-file", default="vibe_saved.jsonl")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args(argv)

    g, d, b, r = ("", "", "", "") if args.no_color else (GREEN, DIM, BOLD, RESET)

    import torch
    from transformers import AutoTokenizer, TextStreamer
    from finetune_vibe import load_causal_lm

    model_id = args.model or base_from_adapter(args.adapter) or "Qwen/Qwen3.5-0.8B"
    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    print(f"{d}loading {model_id} ...{r}")
    tok_src = args.adapter if Path(args.adapter).exists() else model_id
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_causal_lm(model_id, dtype, "auto" if cuda else None)

    adapter = Path(args.adapter)
    if adapter.exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
        print(f"{d}adapter: {adapter}{r}")
    else:
        print(f"{d}no adapter found at {adapter}, running the base model{r}")

    if args.merge_out:
        if not hasattr(model, "merge_and_unload"):
            sys.exit("nothing to merge: no adapter loaded")
        merged = model.merge_and_unload()
        merged.save_pretrained(args.merge_out)
        tok.save_pretrained(args.merge_out)
        print(f"merged model saved to {args.merge_out}")
        return

    model.eval()
    forced = args.mood
    last = None
    print(f"{b}{g}vibe writer{r} {d}mash blindly, press Enter. /help for commands.{r}")

    while True:
        try:
            mash = input(f"{g}vibe>{r} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not mash:
            continue
        if mash.startswith("/"):
            cmd = mash.split()
            if cmd[0] in ("/quit", "/exit"):
                break
            elif cmd[0] == "/help":
                print(HELP)
            elif cmd[0] == "/mood":
                if len(cmd) == 1:
                    print(f"mood mode: {forced or 'auto'}")
                elif cmd[1] == "auto":
                    forced = None
                elif cmd[1] in MOODS:
                    forced = cmd[1]
                else:
                    print("moods:", " ".join(MOODS))
            elif cmd[0] == "/temp" and len(cmd) > 1:
                try:
                    args.temp = max(0.1, min(2.0, float(cmd[1])))
                    print(f"temperature: {args.temp}")
                except ValueError:
                    print("usage: /temp 0.9")
            elif cmd[0] == "/save" and last:
                with open(args.save_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(last, ensure_ascii=False) + "\n")
                print(f"{d}appended to {args.save_file} (reuse as training data){r}")
            else:
                print(HELP)
            continue

        mood = forced or detect_mood(mash)
        prompt = render_chat(tok, build_messages(mash, mood), add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        max_new = args.max_new or max(48, min(512, int(len(mash) / 2.2) + 32))
        streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        print(f"{d}[{mood}]{r} {g}", end="", flush=True)
        try:
            with torch.no_grad():
                out = model.generate(
                    **ids, max_new_tokens=max_new, do_sample=True,
                    temperature=args.temp, top_p=args.top_p, repetition_penalty=1.05,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id, streamer=streamer,
                )
            text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            last = {"mash": mash, "mood": mood, "text": text}
        except KeyboardInterrupt:
            pass
        print(r)


if __name__ == "__main__":
    main()
