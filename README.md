# vibe-ml

Fine-tune Qwen3.5-0.8B on a custom writing style using LoRA.

## Quick Start

```bash
pip install -U torch transformers peft trl datasets accelerate --extra-index-url https://download.pytorch.org/whl/cpu
```

### Train

```bash
python vibe_data.py build --examples 4000
python finetune_vibe.py --model Qwen/Qwen3.5-0.8B --out vibe-lora
```

### Generate

```bash
# Using HF model ID
python vibe_write.py --adapter vibe-lora

# Using local model path
python vibe_write.py --model qwen35-08b/ --adapter vibe-lora
```

### Colab

```bash
python make_colab.py   # then upload vibe_finetune_colab.ipynb to Colab
```

## Files

| File | Purpose |
|------|---------|
| `vibe_data.py` | Build training dataset |
| `finetune_vibe.py` | LoRA fine-tuning script |
| `vibe_write.py` | Text generation with adapter |
| `make_colab.py` | Generate Colab notebook |
| `vibe_finetune_colab.ipynb` | Ready-to-run Colab notebook |