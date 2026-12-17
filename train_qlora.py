import argparse
import math
import random

import torch
from torch.utils.data import DataLoader

from qlora_dataset import MaskedDialogueDataset, load_dialogue_blocks, make_collate_fn


TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained causal language model with LoRA or QLoRA."
    )
    parser.add_argument("--base-model", required=True, help="Hugging Face model ID or local model directory.")
    parser.add_argument("--text-file", required=True, help="UTF-8 Human:/Assistant: dialogue corpus.")
    parser.add_argument("--output-dir", default="./qlora-adapter")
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
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "xpu", "cpu"),
        default="auto",
        help="auto selects CUDA, then PyTorch XPU, then CPU.",
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "4bit", "none"),
        default="auto",
        help="auto uses NF4 QLoRA on CUDA and standard LoRA elsewhere.",
    )
    return parser.parse_args(argv)


def _available_devices():
    xpu = getattr(torch, "xpu", None)
    return {
        "cuda": torch.cuda.is_available(),
        "xpu": xpu is not None and xpu.is_available(),
        "cpu": True,
    }


def _select_device(requested):
    available = _available_devices()
    if requested == "auto":
        for name in ("cuda", "xpu", "cpu"):
            if available[name]:
                return torch.device(name)
    elif available[requested]:
        return torch.device(requested)
    else:
        raise RuntimeError(
            f"PyTorch device '{requested}' is not available. "
            "Vulkan support in llama.cpp does not enable Transformers training."
        )


def _load_training_dependencies():
    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "QLoRA/LoRA training dependencies are missing. Install them with "
            "`python -m pip install -r qlora_requirements.txt`."
        ) from exc
    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )


def _compute_dtype(device):
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if device.type == "xpu":
        if hasattr(torch.xpu, "is_bf16_supported") and torch.xpu.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


@torch.no_grad()
def evaluate_val_loss(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in val_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        if not torch.isfinite(outputs.loss).item():
            raise FloatingPointError("Validation loss became non-finite.")
        token_count = (batch["labels"][:, 1:] != -100).sum().item()
        if token_count:
            total_loss += outputs.loss.item() * token_count
            total_tokens += token_count
    model.train()
    if total_tokens == 0:
        raise ValueError("Validation data has no supervised assistant target tokens.")
    return total_loss / total_tokens


def main(argv=None):
    args = parse_args(argv)
    if args.max_length < 2:
        raise ValueError("--max-length must be at least 2.")
    if min(args.batch_size, args.grad_accum, args.epochs, args.lora_r, args.lora_alpha) <= 0:
        raise ValueError("batch-size, grad-accum, epochs, lora-r, and lora-alpha must be positive.")
    if args.lr <= 0:
        raise ValueError("--lr must be positive.")
    if not 0 <= args.lora_dropout < 1:
        raise ValueError("--lora-dropout must be in the range [0, 1).")

    device = _select_device(args.device)
    use_4bit = args.quantization == "4bit" or (
        args.quantization == "auto" and device.type == "cuda"
    )
    if use_4bit and device.type != "cuda":
        raise RuntimeError("4-bit bitsandbytes QLoRA requires a CUDA device.")
    if device.type == "cuda" and args.quantization == "auto":
        mode = "4-bit NF4 QLoRA"
    else:
        mode = "standard LoRA"
    print(f"Using {device} with {mode}.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    ) = _load_training_dependencies()

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        use_fast=True,
        fix_mistral_regex=True,
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for exact assistant-only loss masking.")
    if tokenizer.eos_token is None or tokenizer.eos_token_id is None:
        raise ValueError("The selected tokenizer must define an EOS token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = _compute_dtype(device)
    model_kwargs = {
        "torch_dtype": dtype,
        "device_map": {"": 0 if device.type == "cuda" else str(device)},
    }
    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    else:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        ),
    )
    model.print_trainable_parameters()

    blocks = load_dialogue_blocks(args.text_file)
    if len(blocks) < 2:
        raise ValueError("At least two blank-line-separated dialogue blocks are required.")
    random.Random(args.seed).shuffle(blocks)
    split_idx = min(max(1, int(0.9 * len(blocks))), len(blocks) - 1)
    train_blocks, val_blocks = blocks[:split_idx], blocks[split_idx:]

    train_dataset = MaskedDialogueDataset(
        train_blocks,
        tokenizer,
        max_length=args.max_length,
        mask_prompt=not args.no_mask_prompt,
    )
    val_dataset = MaskedDialogueDataset(
        val_blocks,
        tokenizer,
        max_length=args.max_length,
        mask_prompt=not args.no_mask_prompt,
    )
    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr)
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_tokens = 0
        batches_in_group = 0
        group_size = min(args.grad_accum, len(train_loader))

        for batch_index, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            if not torch.isfinite(outputs.loss).item():
                raise FloatingPointError(
                    f"Training loss became non-finite at epoch {epoch}, batch {batch_index}."
                )
            loss = outputs.loss / group_size
            loss.backward()

            token_count = (batch["labels"][:, 1:] != -100).sum().item()
            running_loss += outputs.loss.item() * token_count
            running_tokens += token_count
            batches_in_group += 1

            is_group_end = batches_in_group == group_size
            is_epoch_end = batch_index == len(train_loader)
            if is_group_end or is_epoch_end:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
                if not torch.isfinite(grad_norm).item():
                    raise FloatingPointError(
                        f"Gradient norm became non-finite at epoch {epoch}, batch {batch_index}."
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                batches_in_group = 0
                if not is_epoch_end:
                    group_size = min(args.grad_accum, len(train_loader) - batch_index)

        val_loss = evaluate_val_loss(model, val_loader, device)
        avg_train_loss = running_loss / running_tokens if running_tokens else float("nan")
        val_perplexity = math.exp(min(val_loss, 20))
        print(
            f"Epoch {epoch}/{args.epochs} | Step {global_step} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val PPL: {val_perplexity:.2f}"
        )

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
