#!/usr/bin/env python3
"""OpenAI-compatible API server for vibe-lora fine-tuned models.

  python vibe_server.py --model qwen35-08b/ --adapter vibe-lora --port 8000
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

app = FastAPI(title="vibe-ml API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
tokenizer = None
device = None
dtype = None
system_prompt = None


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float = 0.9
    top_p: float = 0.95
    max_tokens: int = 512
    stream: bool = False
    repetition_penalty: float = 1.05


class ChatCompletionChoice(BaseModel):
    index: int
    message: Message
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: dict = Field(default_factory=dict)


def load_model(model_id: str, adapter_path: str, device_arg: str = "auto"):
    global model, tokenizer, device, dtype, system_prompt

    if device_arg == "auto":
        cuda = torch.cuda.is_available()
    elif device_arg == "cuda":
        if not torch.cuda.is_available():
            print("CUDA requested but not available, falling back to CPU")
            cuda = False
        else:
            cuda = True
    elif device_arg == "cpu":
        cuda = False
    else:
        raise ValueError(f"Invalid device: {device_arg}. Use auto, cpu, or cuda")

    device = "cuda" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32

    print(f"Loading tokenizer from {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model {model_id} on {device} with {dtype}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if cuda else None,
        trust_remote_code=True,
    )

    adapter = Path(adapter_path)
    if adapter.exists():
        print(f"Loading LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, str(adapter))
    else:
        print(f"WARNING: No adapter found at {adapter_path}, running base model")

    model.eval()

    # Try to load system prompt from adapter meta
    meta_path = adapter / "vibe_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        system_prompt = meta.get("system", "")
    else:
        system_prompt = ""

    print("Model ready")


def build_prompt(messages: list[Message], mood: Optional[str] = None) -> str:
    """Build prompt in the same format as vibe_write.py"""
    from vibe_data import SYSTEM, build_messages, detect_mood, render_chat

    # Extract the last user message as "mash"
    user_msgs = [m for m in messages if m.role == "user"]
    if not user_msgs:
        raise ValueError("No user message found")
    mash = user_msgs[-1].content

    # Detect mood from the mash if not specified
    mood = mood or detect_mood(mash)

    # Build messages using vibe_data format
    msgs = build_messages(mash, mood)

    # Override system prompt if we have one from training
    if system_prompt:
        msgs[0] = {"role": "system", "content": system_prompt}

    return render_chat(tokenizer, msgs, add_generation_prompt=True)


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        prompt = build_prompt(req.messages)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_kwargs = dict(
        max_new_tokens=req.max_tokens,
        do_sample=True,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    import time
    created = int(time.time())

    if req.stream:
        from fastapi.responses import StreamingResponse

        async def generate():
            from transformers import TextIteratorStreamer
            from threading import Thread

            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            gen_kwargs["streamer"] = streamer

            thread = Thread(target=model.generate, kwargs=dict(inputs=inputs, **gen_kwargs))
            thread.start()

            for token in streamer:
                chunk = {
                    "id": f"chatcmpl-{created}",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

            thread.join()
            final_chunk = {
                "id": f"chatcmpl-{created}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()

    prompt_tokens = inputs["input_ids"].shape[1]
    completion_tokens = len(generated)

    return ChatCompletionResponse(
        id=f"chatcmpl-{created}",
        created=created,
        model=req.model,
        choices=[ChatCompletionChoice(index=0, message=Message(role="assistant", content=text))],
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    )


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "vibe-lora",
                "object": "model",
                "created": 0,
                "owned_by": "user",
            }
        ],
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B", help="Base model path or HF ID")
    ap.add_argument("--adapter", default="vibe-lora", help="LoRA adapter path")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device to run on")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    load_model(args.model, args.adapter, args.device)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()