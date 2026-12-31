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
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

app = FastAPI(title="vibe-ml API", version="1.0.0")

# Simple web UI at root
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>vibe-ml</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 0 auto; padding: 2rem 1rem; background: #0d0d0d; color: #e0e0e0; line-height: 1.6; }
    h1 { font-weight: 300; letter-spacing: 0.1em; text-transform: lowercase; margin-bottom: 0.5rem; }
    .subtitle { color: #666; margin-bottom: 2rem; font-size: 0.9rem; }
    .input-wrap { position: relative; margin-bottom: 1rem; }
    textarea { width: 100%; min-height: 100px; padding: 1rem; background: #1a1a1a; border: 1px solid #333; border-radius: 8px; color: #e0e0e0; font-family: inherit; font-size: 1rem; resize: vertical; outline: none; }
    textarea:focus { border-color: #444; }
    .controls { display: flex; gap: 1rem; align-items: center; margin-bottom: 1.5rem; flex-wrap: wrap; }
    label { font-size: 0.85rem; color: #888; }
    input[type=range] { flex: 1; min-width: 120px; }
    button { padding: 0.75rem 1.5rem; background: #222; border: 1px solid #333; border-radius: 6px; color: #e0e0e0; font-family: inherit; font-size: 1rem; cursor: pointer; transition: background 0.15s, border-color 0.15s; }
    button:hover { background: #2a2a2a; border-color: #444; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .action-btn { padding: 0.5rem 1rem; font-size: 0.85rem; background: #1a1a1a; }
    .action-btn:hover { background: #333; }
    .output { background: #1a1a1a; border: 1px solid #333; border-radius: 8px; padding: 1.5rem; min-height: 120px; white-space: pre-wrap; word-wrap: break-word; }
    .output.empty { color: #555; font-style: italic; }
    .input-echo { color: #666; font-size: 0.85rem; margin-bottom: 0.75rem; padding-bottom: 0.75rem; border-bottom: 1px solid #222; white-space: pre-wrap; }
    .response { color: #e0e0e0; white-space: pre-wrap; word-wrap: break-word; }
    .mood-badge { display: inline-block; padding: 0.2rem 0.6rem; background: #222; border: 1px solid #333; border-radius: 999px; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 1rem; }
    .streaming .output { border-color: #444; }
    .footer { margin-top: 2rem; text-align: center; color: #444; font-size: 0.8rem; }
  </style>
</head>
<body>
  <h1>vibe-ml</h1>
  <p class="subtitle">type anything. press enter. see what comes back.</p>

  <div class="input-wrap">
    <textarea id="input" placeholder="mash the keyboard..."></textarea>
  </div>

  <div class="controls">
    <label>temperature <span id="tempVal">0.9</span></label>
    <input type="range" id="temp" min="0.1" max="2.0" step="0.1" value="0.9">
    <button id="send">generate</button>
  </div>

  <div id="output" class="output empty">&mdash; waiting for input &mdash;</div>

  <p class="footer">vibe-ml &middot; <a href="/v1/models" style="color:#666;">/v1/models</a> &middot; <a href="/health" style="color:#666;">/health</a></p>

  <script>
    const input = document.getElementById('input');
    const output = document.getElementById('output');
    const sendBtn = document.getElementById('send');
    const tempSlider = document.getElementById('temp');
    const tempVal = document.getElementById('tempVal');

    tempSlider.oninput = () => tempVal.textContent = tempSlider.value;

    let lastGeneration = null;
    let isSpeaking = false;

    function setSpeaking(state) {
      isSpeaking = state;
      const btn = document.getElementById('speakBtn');
      if (btn) {
        btn.textContent = state ? 'Stop' : 'Speak';
        btn.title = state ? 'Stop speaking' : 'Speak';
      }
    }

    function speak(text) {
      if ('speechSynthesis' in window) {
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 0.95;
        utter.pitch = 1.0;
        utter.onend = () => setSpeaking(false);
        utter.onerror = () => setSpeaking(false);
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(utter);
        setSpeaking(true);
      }
    }

    function stopSpeak() {
      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
      setSpeaking(false);
    }

    async function sendFeedback(liked) {
      if (!lastGeneration) return;
      try {
        await fetch('/v1/feedback', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mash: lastGeneration.mash,
            text: lastGeneration.text,
            mood: lastGeneration.mood,
            liked: liked
          })
        });
        const likeBtn = document.getElementById('likeBtn');
        const dislikeBtn = document.getElementById('dislikeBtn');
        if (likeBtn) { likeBtn.disabled = true; likeBtn.style.opacity = '0.5'; }
        if (dislikeBtn) { dislikeBtn.disabled = true; dislikeBtn.style.opacity = '0.5'; }
        const votedBtn = document.getElementById(liked ? 'likeBtn' : 'dislikeBtn');
        if (votedBtn) votedBtn.style.opacity = '1';
      } catch (e) {}
    }

    async function generate() {
      const text = input.value.trim();
      if (!text) return;

      sendBtn.disabled = true;
      sendBtn.textContent = 'generating...';
      output.classList.remove('empty');
      const escaped = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      output.innerHTML = '<div class="input-echo">' + escaped + '</div><div class="response"></div>';
      const responseEl = output.querySelector('.response');

      try {
        const res = await fetch('/v1/vibe', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: 'vibe-lora',
            messages: [{ role: 'user', content: text }],
            temperature: parseFloat(tempSlider.value),
            max_tokens: 512
          })
        });

        if (!res.ok) throw new Error(await res.text());

        const data = await res.json();
        lastGeneration = { mash: text, text: data.text, mood: data.mood };

        // Show mood badge
        responseEl.insertAdjacentHTML('beforebegin',
          '<span class="mood-badge" style="display:inline-block;">' + data.mood + '</span>');

        // Typewriter effect for response
        let i = 0;
        const fullText = data.text;
        function typeNext() {
          if (i < fullText.length) {
            responseEl.textContent += fullText[i++];
            output.scrollTop = output.scrollHeight;
            setTimeout(typeNext, 12);
          } else {
            // Add action buttons after generation
            responseEl.insertAdjacentHTML('afterend', `
              <div class="actions" style="margin-top:1rem; display:flex; gap:0.5rem; flex-wrap:wrap;">
                <button id="likeBtn" class="action-btn" title="Like & save for training">Like</button>
                <button id="dislikeBtn" class="action-btn" title="Dislike & save for training">Dislike</button>
                <button id="speakBtn" class="action-btn" title="Speak">Speak</button>
                <button id="remixBtn" class="action-btn" title="Use as new input">Remix</button>
              </div>`);
            document.getElementById('likeBtn').onclick = () => sendFeedback(true);
            document.getElementById('dislikeBtn').onclick = () => sendFeedback(false);
            document.getElementById('speakBtn').onclick = () => speak(fullText);
            document.getElementById('remixBtn').onclick = () => { input.value = fullText; generate(); };
          }
        }
        typeNext();

      } catch (err) {
        responseEl.textContent = 'error: ' + err.message;
        output.classList.add('empty');
      } finally {
        sendBtn.disabled = false;
        sendBtn.textContent = 'generate';
        input.value = '';
      }
    }

    sendBtn.onclick = generate;
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        generate();
      }
    });
  </script>
</body>
</html>"""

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


@app.get("/", response_class=HTMLResponse)
async def root():
    return HTML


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

            thread = Thread(target=model.generate, kwargs=dict(**inputs, **gen_kwargs))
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


@app.post("/v1/vibe")
async def vibe(req: ChatCompletionRequest):
    """Simple vibe endpoint: returns mood, text, tokens."""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        prompt = build_prompt(req.messages)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Extract mood from prompt building
    from vibe_data import detect_mood
    user_msgs = [m for m in req.messages if m.role == "user"]
    mash = user_msgs[-1].content if user_msgs else ""
    mood = detect_mood(mash)

    gen_kwargs = dict(
        max_new_tokens=req.max_tokens,
        do_sample=True,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()

    prompt_tokens = inputs["input_ids"].shape[1]
    completion_tokens = len(generated)

    return {
        "mood": mood,
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


@app.post("/v1/feedback")
async def feedback(data: dict):
    """Save liked/disliked generation for active learning."""
    from pathlib import Path
    import json
    from datetime import datetime

    mash = data.get("mash")
    text = data.get("text")
    mood = data.get("mood")
    liked = data.get("liked")
    if not mash or not text or mood is None or liked is None:
        raise HTTPException(status_code=400, detail="mash, text, mood, liked required")

    Path("vibe_feedback").mkdir(exist_ok=True)
    fname = Path("vibe_feedback") / f"feedback_{datetime.now().strftime('%Y%m%d')}.jsonl"
    with open(fname, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "mash": mash,
            "text": text,
            "mood": mood,
            "liked": liked,
            "timestamp": datetime.now().isoformat(),
        }, ensure_ascii=False) + "\n")

    return {"status": "saved", "file": str(fname)}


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