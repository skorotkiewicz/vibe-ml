#!/usr/bin/env python3
"""finetune_vibe.py - LoRA fine-tune a small Qwen model to decode vibe typing.

float16 mixed precision on GPU, float32 on CPU. Version-agnostic by design:
trainer/config keywords are filtered through inspect.signature, alias names
are probed, LoRA targets are discovered from the model itself, and it falls
back to transformers.Trainer if trl is absent.

  python finetune_vibe.py --model Qwen/Qwen3.5-0.8B --data vibe_train.jsonl --out vibe-lora
"""
import argparse
import inspect
import json
from pathlib import Path

from vibe_data import SYSTEM, build_messages, render_chat


def sig_params(obj):
    """Parameter names of a callable/class, or None if it accepts **kwargs."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return set(sig.parameters)


def fit_kwargs(obj, kwargs):
    names = sig_params(obj)
    return {k: v for k, v in kwargs.items() if names is None or k in names}


def pick(obj, aliases, value):
    """Return the first alias the target actually supports."""
    names = sig_params(obj)
    for a in aliases:
        if names is None or a in names:
            return {a: value}
    return {}


def load_causal_lm(model_id, dtype, device_map):
    from transformers import AutoModelForCausalLM
    common = dict(device_map=device_map, trust_remote_code=True)
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **common)
    except (TypeError, ValueError):
        # older transformers uses torch_dtype
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **common)


def find_linear_targets(model):
    """Discover LoRA targets from the actual architecture, no hardcoded names."""
    import torch.nn as nn
    skip = {"lm_head", "score", "classifier"}
    names = set()
    for name, mod in model.named_modules():
        leaf = name.split(".")[-1]
        if isinstance(mod, nn.Linear) and leaf not in skip:
            names.add(leaf)
    return sorted(names)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B",
                    help="HF repo id; if unavailable try Qwen/Qwen3-0.6B")
    ap.add_argument("--data", default="vibe_train.jsonl")
    ap.add_argument("--out", default="vibe-lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer

    cuda = torch.cuda.is_available()
    # float16 on every GPU, including T4 / pre-Ampere cards with no bf16 support
    dtype = torch.float16 if cuda else torch.float32
    # fp32 master weights + fp16 autocast + GradScaler is the stable fp16 recipe
    load_dtype = torch.float32
    print(f"device: {'cuda' if cuda else 'cpu'} | compute: {dtype} | weights: {load_dtype}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_causal_lm(args.model, load_dtype, "auto" if cuda else None)
    if args.grad_ckpt and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    targets = find_linear_targets(model)
    print("lora targets:", targets)
    from peft import LoraConfig
    lora = LoraConfig(**fit_kwargs(LoraConfig, dict(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=args.alpha,
        lora_dropout=args.dropout, target_modules=targets, bias="none",
    )))

    from datasets import load_dataset
    ds = load_dataset("json", data_files=args.data, split="train")

    def to_text(ex):
        msgs = build_messages(ex["mash"], ex["mood"])
        msgs.append({"role": "assistant", "content": ex["text"]})
        return {"text": render_chat(tok, msgs)}

    ds = ds.map(to_text, remove_columns=ds.column_names)

    train_kwargs = dict(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=10, save_strategy="no", report_to=[], seed=args.seed,
        fp16=dtype == torch.float16, bf16=False,
        gradient_checkpointing=args.grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    try:
        from trl import SFTConfig, SFTTrainer
        cfg_kwargs = dict(train_kwargs, packing=False, dataset_text_field="text")
        # trl renamed max_seq_length -> max_length across versions
        cfg_kwargs.update(pick(SFTConfig, ["max_seq_length", "max_length"], args.max_len))
        cfg = SFTConfig(**fit_kwargs(SFTConfig, cfg_kwargs))
        tr_kwargs = dict(model=model, args=cfg, train_dataset=ds, peft_config=lora)
        # trl renamed tokenizer -> processing_class across versions
        tr_kwargs.update(pick(SFTTrainer, ["processing_class", "tokenizer"], tok))
        trainer = SFTTrainer(**fit_kwargs(SFTTrainer, tr_kwargs))
    except ImportError:
        print("trl not found, falling back to transformers.Trainer")
        from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments
        from peft import get_peft_model
        model = get_peft_model(model, lora)
        ds = ds.map(lambda ex: tok(ex["text"], truncation=True, max_length=args.max_len),
                    remove_columns=ds.column_names)
        ta = TrainingArguments(**fit_kwargs(TrainingArguments, train_kwargs))
        trainer = Trainer(**fit_kwargs(Trainer, dict(
            model=model, args=ta, train_dataset=ds,
            data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
        )))

    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    Path(args.out, "vibe_meta.json").write_text(
        json.dumps({"base_model": args.model, "system": SYSTEM}, indent=2), encoding="utf-8")
    print(f"\nadapter saved to {args.out}")
    print(f"try it: python vibe_write.py --adapter {args.out}")


if __name__ == "__main__":
    main()
