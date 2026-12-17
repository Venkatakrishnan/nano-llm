import argparse
from pathlib import Path

import torch


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge a trained PEFT LoRA adapter into its base model."
    )
    parser.add_argument("--base-model", required=True, help="Hugging Face model ID or local model directory.")
    parser.add_argument("--adapter-dir", required=True, help="Directory containing the PEFT adapter.")
    parser.add_argument("--merged-dir", default="./merged-hf")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Merging requires transformers and peft. Install them with "
            "`python -m pip install -r qlora_requirements.txt`."
        ) from exc

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    output_dir = Path(args.merged_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
    )
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged_model = peft_model.merge_and_unload()
    merged_model.save_pretrained(output_dir, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.adapter_dir,
        use_fast=True,
        fix_mistral_regex=True,
    )
    tokenizer.save_pretrained(output_dir)
    print(f"Merged model and tokenizer written to {output_dir}")


if __name__ == "__main__":
    main()
