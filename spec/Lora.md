# Technical Specification & Implementation Guide: Local QLoRA / PEFT Fine-Tuning & Ollama Deployment Pipeline

## 1. Objective & Scope

Add an isolated, reproducible **QLoRA / PEFT fine-tuning and local serving pipeline** alongside the existing `nano-llm` repository without modifying any existing codebase files or unit tests.

### Key Goals
1. **Zero Modification to Existing Files:** Leave `model.py`, `tokenizer.py`, `train.py`, `export_hf.py`, `test_model.py`, `run-masked.ps1`, and `examples/` untouched so the from-scratch educational transformer pipeline remains clean and self-contained.
2. **Pretrained Base Model Adaptation:** Fine-tune a small pretrained causal language model (e.g., `0.5B`–`3B` parameters such as `Qwen/Qwen2.5-1.5B-Instruct` or `meta-llama/Llama-3.2-1B-Instruct`) using **4-bit NormalFloat (`NF4`) QLoRA** via Hugging Face `peft` and `bitsandbytes`.
3. **Compatible Dialogue Format & Loss Masking:** Consume blank-line-delimited (`\n\n`) `Human:` / `Assistant:` dialogue corpora (matching `examples/shuffled_qa.txt` and `examples/personal_finance_chat.txt`) and apply **assistant-only target loss masking** (`-100` on prompt tokens).
4. **Local GGUF Export & Ollama Serving:** Merge trained LoRA adapter weights back into standard dense weights (`merge_and_unload()`), convert to GGUF via `llama.cpp` (`convert_hf_to_gguf.py`), optionally quantize (`Q4_K_M`), and register locally in **Ollama**.

---

## 2. System Architecture & Pipeline Flow

```text
+-------------------------------------------------------------------------+
| 1. Corpus Ingestion & Formatting (qlora_dataset.py)                     |
|    - Read UTF-8 Human:/Assistant: blocks separated by blank lines       |
|    - Deterministic shuffle + 90/10 train/validation split               |
|    - Tokenize & apply -100 target loss masking to prompt tokens         |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 2. 4-Bit QLoRA Fine-Tuning (train_qlora.py)                             |
|    - Load pretrained base model in 4-bit NF4 (bitsandbytes)             |
|    - Freeze base weights; inject LoRA adapters (q,k,v,o,gate,up,down)   |
|    - Train with AdamW, gradient accumulation, & gradient norm clipping  |
|    - Save lightweight PEFT adapter & tokenizer to output directory        |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 3. Adapter Merge & HF Serialization (merge_and_export.py)               |
|    - Load base model in fp16/bf16 + attach PEFT adapter                 |
|    - Execute merge_and_unload() -> W_merged = W_base + (alpha/r) * B*A  |
|    - Export standard Hugging Face checkpoint directory                  |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 4. GGUF Conversion & Local Inference (llama.cpp + Ollama)               |
|    - Convert merged HF model -> F16 GGUF via convert_hf_to_gguf.py      |
|    - Quantize F16 GGUF -> Q4_K_M GGUF via llama-quantize                |
|    - Register via Modelfile (`ollama create`) & run (`ollama run`)      |
+-------------------------------------------------------------------------+
```

---

## 3. Hardware & Environment Constraints

| Target Environment | Recommended Training Mode | Base Model Size Ceiling | Sequence & Batch Guidelines |
| :--- | :--- | :--- | :--- |
| **CUDA GPU (8 GB VRAM)** | 4-bit QLoRA (`NF4` + double quant, `fp16`/`bf16` compute) | `0.5B` – `1.5B` (up to `3B` with gradient checkpointing) | `max_length`: `256`–`512`, `batch_size`: `1`–`2`, `grad_accum`: `8`–`16` |
| **CUDA GPU (12+ GB VRAM)** | 4-bit QLoRA or `bf16` LoRA | `1.5B` – `7B` | `max_length`: `512`–`2048`, `batch_size`: `2`–`4`, `grad_accum`: `4`–`8` |
| **Non-CUDA / 8 GB Unified Memory** | Standard LoRA (`load_in_4bit=False`, `fp16`/`bf16`) or inference-only GGUF | `<= 1.5B` (training) / `<= 3B` `Q4_K_M` (inference) | Keep context windows compact (`<= 512`) to avoid swap pressure |

> **Note:** `bitsandbytes` 4-bit quantization requires a CUDA-enabled PyTorch installation. When running on CPU or Apple Silicon without CUDA `bitsandbytes` support, disable 4-bit loading (`load_in_4bit=False`) and run standard LoRA.

---

## 4. Repository File & Module Specification

All new artifacts live alongside existing files in the repository root (with generated checkpoints/adapters added to `.gitignore`):

```text
nano-llm/
├── model.py                  # [EXISTING - UNTOUCHED] From-scratch MinimalLLM
├── tokenizer.py              # [EXISTING - UNTOUCHED] Educational BPE / GPT-2 wrapper
├── train.py                  # [EXISTING - UNTOUCHED] From-scratch training loop
├── export_hf.py              # [EXISTING - UNTOUCHED] From-scratch HF Llama exporter
├── test_model.py             # [EXISTING - UNTOUCHED] Unit tests
├── examples/                 # [EXISTING - UNTOUCHED] Dialogue datasets
├── qlora_requirements.txt    # [NEW] Pinned PEFT/QLoRA dependencies
├── qlora_dataset.py          # [NEW] Dialogue parser, loss masker, & collate_fn
├── train_qlora.py            # [NEW] QLoRA training & validation script
├── merge_and_export.py       # [NEW] Adapter merge & HF export script
└── run-qlora.ps1             # [NEW - OPTIONAL] End-to-end PowerShell automation script
```

### 4.1 `qlora_requirements.txt`
* **Purpose:** Define dependencies required for PEFT/QLoRA fine-tuning separately from the minimal CPU `torch` setup.
* **Packages:** `torch>=2.3.0`, `transformers>=4.45.0`, `peft>=0.13.0`, `accelerate>=1.0.0`, `bitsandbytes>=0.44.0`.

### 4.2 `qlora_dataset.py`
* **Purpose:** Parse dialogue files and produce PyTorch tensors with assistant-only loss masking.
* **Functional Requirements:**
  1. **Block Splitting (`load_dialogue_blocks`):** Read UTF-8 text file, split on double newlines (`\n\n`), strip leading/trailing whitespace, and discard empty blocks.
  2. **Role Formatting (`format_block`):**
     * Convert lines starting with `Human:` into `### User:\n<content>`.
     * Convert lines starting with `Assistant:` into `### Assistant:\n<content>`.
     * Preserve unprefixed continuation lines under the active speaker turn.
  3. **Assistant-Only Loss Masking (`MaskedDialogueDataset`):**
     * Locate the `### Assistant:\n` boundary.
     * Tokenize the full formatted block (appending `tokenizer.eos_token`) up to `max_length`.
     * Copy `input_ids` into `labels` and overwrite indices `0 .. len(prompt_ids) - 1` with `-100` when `mask_prompt=True`.
     * Skip any truncated sample where all `labels` equal `-100` (no assistant tokens fit within `max_length`).
  4. **Dynamic Batch Collation (`make_collate_fn`):**
     * Right-pad `input_ids` with `tokenizer.pad_token_id`.
     * Right-pad `attention_mask` with `0`.
     * Right-pad `labels` with `-100`.

### 4.3 `train_qlora.py`
* **Purpose:** Execute 4-bit QLoRA supervised fine-tuning and save the resulting adapter.
* **CLI Arguments:**
  * `--base-model` (required): Hugging Face model ID or local model directory.
  * `--text-file` (required): Path to UTF-8 dialogue corpus.
  * `--output-dir` (default: `./qlora-adapter`): Destination folder for adapter weights and tokenizer.
  * `--max-length` (default: `512`): Maximum token sequence length.
  * `--batch-size` (default: `2`): Per-step micro-batch size.
  * `--grad-accum` (default: `8`): Gradient accumulation steps before optimizer step.
  * `--epochs` (default: `3`): Number of training epochs.
  * `--lr` (default: `2e-4`): Peak learning rate for `AdamW`.
  * `--lora-r` (default: `16`): LoRA low-rank dimension $r$.
  * `--lora-alpha` (default: `32`): LoRA scaling factor $\alpha$.
  * `--lora-dropout` (default: `0.05`): Dropout probability on LoRA layers.
  * `--no-mask-prompt` (flag): Disable prompt loss masking and train on all tokens.
  * `--seed` (default: `42`): Random seed for deterministic shuffling and initialization.
* **Model & Adapter Configuration:**
  * Quantization: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)` with `bfloat16` (if supported) or `float16` compute dtype.
  * Prepare k-bit model via `prepare_model_for_kbit_training(model)` and set `model.config.use_cache = False`.
  * `LoraConfig`: `task_type="CAUSAL_LM"`, `bias="none"`, targeting `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`.
* **Training & Evaluation Loop:**
  * Deterministically shuffle blocks with `--seed` and split `90%` train / `10%` validation.
  * Optimize only parameters where `param.requires_grad == True` using `AdamW`.
  * Apply gradient norm clipping (`max_norm=1.0`) on every accumulation step.
  * Evaluate held-out validation loss and perplexity ($\exp(\text{val\_loss})$) at the end of each epoch.
  * Persist adapter weights and tokenizer via `model.save_pretrained(output_dir)` and `tokenizer.save_pretrained(output_dir)`.

### 4.4 `merge_and_export.py`
* **Purpose:** Merge trained LoRA deltas into base model weights for standard GGUF conversion.
* **CLI Arguments:**
  * `--base-model` (required): Base model ID or local path used during training.
  * `--adapter-dir` (required): Saved LoRA adapter directory from `train_qlora.py`.
  * `--merged-dir` (default: `./merged-hf`): Output directory for merged Hugging Face model.
  * `--dtype` (default: `float16`, choices: `["float16", "bfloat16", "float32"]`): Precision for merged weights.
* **Execution Steps:**
  1. Load base model in `--dtype` without 4-bit quantization.
  2. Load adapter via `PeftModel.from_pretrained(base_model, adapter_dir)`.
  3. Merge weights via `merged_model = peft_model.merge_and_unload()`.
  4. Save model (`safe_serialization=True`) and tokenizer to `--merged-dir`.

---

## 5. Complete Reference Implementation Code

### 5.1 `qlora_requirements.txt`

```text
torch>=2.3.0
transformers>=4.45.0
peft>=0.13.0
accelerate>=1.0.0
bitsandbytes>=0.44.0
```

### 5.2 `qlora_dataset.py`

```python
from pathlib import Path
from typing import List, Dict
import torch
from torch.utils.data import Dataset


def load_dialogue_blocks(text_file: str) -> List[str]:
    raw = Path(text_file).read_text(encoding="utf-8")
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
    return blocks


def format_block(block: str) -> str:
    # Normalizes role prefixes while preserving multi-line continuations
    lines = block.splitlines()
    formatted = []
    for line in lines:
        if line.startswith("Human:"):
            formatted.append("### User:\n" + line[len("Human:"):].strip())
        elif line.startswith("Assistant:"):
            formatted.append("### Assistant:\n" + line[len("Assistant:"):].strip())
        else:
            formatted.append(line)
    return "\n".join(formatted).strip()


class MaskedDialogueDataset(Dataset):
    def __init__(self, blocks: List[str], tokenizer, max_length: int = 512, mask_prompt: bool = True):
        self.samples: List[Dict[str, torch.Tensor]] = []
        response_marker = "### Assistant:\n"

        for block in blocks:
            text = format_block(block)
            if response_marker not in text:
                continue

            prompt_part, _ = text.split(response_marker, 1)
            prompt_with_header = prompt_part + response_marker

            full_enc = tokenizer(
                text + (tokenizer.eos_token or ""),
                truncation=True,
                max_length=max_length,
                padding=False,
            )
            input_ids = full_enc["input_ids"]
            labels = list(input_ids)

            if mask_prompt:
                prompt_ids = tokenizer(
                    prompt_with_header,
                    truncation=True,
                    max_length=max_length,
                    padding=False,
                    add_special_tokens=True,
                )["input_ids"]
                mask_len = min(len(prompt_ids), len(labels))
                for i in range(mask_len):
                    labels[i] = -100

            if any(token_id != -100 for token_id in labels):
                self.samples.append({
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []

        for item in batch:
            seq_len = item["input_ids"].size(0)
            pad_len = max_len - seq_len
            input_ids_batch.append(
                torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            )
            attention_mask_batch.append(
                torch.cat([torch.ones(seq_len, dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])
            )
            labels_batch.append(
                torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
            )

        return {
            "input_ids": torch.stack(input_ids_batch),
            "attention_mask": torch.stack(attention_mask_batch),
            "labels": torch.stack(labels_batch),
        }

    return collate
```

### 5.3 `train_qlora.py`

```python
import argparse
import math
import random
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from qlora_dataset import load_dialogue_blocks, MaskedDialogueDataset, make_collate_fn


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning on a pretrained base model")
    parser.add_argument("--base-model", type=str, required=True, help="HF model ID or local path, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--text-file", type=str, required=True, help="Path to UTF-8 Human:/Assistant: dialogue corpus")
    parser.add_argument("--output-dir", type=str, default="./qlora-adapter", help="Directory to save LoRA adapter")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--no-mask-prompt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def evaluate_val_loss(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item()
        total_batches += 1
    model.train()
    return total_loss / max(total_batches, 1)


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit bitsandbytes QLoRA. Use a CUDA device or adapt for non-4bit LoRA.")

    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    blocks = load_dialogue_blocks(args.text_file)
    random.shuffle(blocks)
    split_idx = max(1, int(0.9 * len(blocks)))
    train_blocks = blocks[:split_idx]
    val_blocks = blocks[split_idx:] if split_idx < len(blocks) else blocks[-1:]

    train_ds = MaskedDialogueDataset(train_blocks, tokenizer, max_length=args.max_length, mask_prompt=not args.no_mask_prompt)
    val_ds = MaskedDialogueDataset(val_blocks, tokenizer, max_length=args.max_length, mask_prompt=not args.no_mask_prompt)

    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            running_loss += outputs.loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

        val_loss = evaluate_val_loss(model, val_loader, device)
        avg_train_loss = running_loss / max(len(train_loader), 1)
        print(
            f"Epoch {epoch}/{args.epochs} | Step {global_step} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PPL: {math.exp(min(val_loss, 20)):.2f}"
        )

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved QLoRA adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
```

### 5.4 `merge_and_export.py`

```python
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser(description="Merge QLoRA adapter into base model for GGUF conversion")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--adapter-dir", type=str, required=True)
    parser.add_argument("--merged-dir", type=str, default="./merged-hf")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    return parser.parse_args()


def main():
    args = parse_args()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, use_fast=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged_model = peft_model.merge_and_unload()

    merged_model.save_pretrained(args.merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.merged_dir)
    print(f"Merged model written to {args.merged_dir}")


if __name__ == "__main__":
    main()
```

---

## 6. End-to-End Execution & Ollama Workflow

### Step 1: Install QLoRA Dependencies
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\qlora_requirements.txt
```

### Step 2: Train QLoRA Adapter
```powershell
.\.venv\Scripts\python.exe .\train_qlora.py `
  --base-model "Qwen/Qwen2.5-1.5B-Instruct" `
  --text-file ".\examples\shuffled_qa.txt" `
  --output-dir ".\qlora-finance-adapter" `
  --max-length 512 `
  --batch-size 2 `
  --grad-accum 8 `
  --epochs 3
```

### Step 3: Merge Adapter into Hugging Face Format
```powershell
.\.venv\Scripts\python.exe .\merge_and_export.py `
  --base-model "Qwen/Qwen2.5-1.5B-Instruct" `
  --adapter-dir ".\qlora-finance-adapter" `
  --merged-dir ".\merged-finance-hf" `
  --dtype float16
```

### Step 4: Convert to GGUF & Quantize (`llama.cpp`)
```powershell
.\.venv\Scripts\python.exe ..\llama.cpp\convert_hf_to_gguf.py .\merged-finance-hf --outfile .\merged-finance-f16.gguf --outtype f16
..\llama.cpp\build\bin\Release\llama-quantize.exe .\merged-finance-f16.gguf .\merged-finance-Q4_K_M.gguf Q4_K_M
```

### Step 5: Import & Run in Ollama
Create a local `Modelfile`:
```dockerfile
FROM ./merged-finance-Q4_K_M.gguf
PARAMETER temperature 0.3
```
Register and run:
```powershell
ollama create qlora-finance -f .\Modelfile
ollama run qlora-finance
```

---

## 7. Verification & Acceptance Criteria

1. **Repository Integrity:** Existing unit tests pass unchanged (`python -m unittest -v`).
2. **Masking Verification:** Sample batches from `qlora_dataset.py` confirm prompt tokens have `labels == -100` while assistant reply tokens retain valid vocabulary IDs.
3. **Trainable Parameter Efficiency:** `model.print_trainable_parameters()` confirms only LoRA adapter weights are trainable (typically `< 2%`–`5%` of total parameters).
4. **Convergence Stability:** Training and validation losses decrease without `NaN` or out-of-memory (OOM) errors within target VRAM limits.
5. **Local Inference:** Merged GGUF model loads cleanly in `ollama run` and generates coherent responses matching the trained `### User:` / `### Assistant:` prompt format.
