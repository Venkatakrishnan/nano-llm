from pathlib import Path

import torch
from torch.utils.data import Dataset


def load_dialogue_blocks(text_file):
    raw = Path(text_file).read_text(encoding="utf-8")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    return [block.strip() for block in normalized.split("\n\n") if block.strip()]


def _format_block_with_assistant_spans(block):
    parts = []
    assistant_spans = []
    length = 0
    active_assistant = False

    def append(text):
        nonlocal length
        parts.append(text)
        length += len(text)

    for line in block.splitlines():
        if line.startswith("Human:"):
            if parts:
                append("\n")
            append("### User:\n")
            append(line[len("Human:") :].strip())
            active_assistant = False
        elif line.startswith("Assistant:"):
            if parts:
                append("\n")
            append("### Assistant:\n")
            answer = line[len("Assistant:") :].strip()
            start = length
            append(answer)
            assistant_spans.append((start, length))
            active_assistant = True
        else:
            start = length
            if parts:
                append("\n")
            continuation = line.strip()
            append(continuation)
            if active_assistant:
                assistant_spans.append((start, length))

    return "".join(parts).strip(), assistant_spans


def format_block(block):
    formatted, _ = _format_block_with_assistant_spans(block)
    return formatted


class MaskedDialogueDataset(Dataset):
    def __init__(self, blocks, tokenizer, max_length=512, mask_prompt=True):
        if max_length < 2:
            raise ValueError("max_length must be at least 2 for causal-language-model training.")
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer must define an EOS token.")

        self.samples = []
        eos_token_id = tokenizer.eos_token_id

        for block in blocks:
            text, assistant_spans = _format_block_with_assistant_spans(block)
            if not any(start < end for start, end in assistant_spans):
                continue

            encoded = tokenizer(
                text,
                add_special_tokens=True,
                return_offsets_mapping=True,
                padding=False,
                truncation=False,
            )
            input_ids = list(encoded["input_ids"])
            offsets = list(encoded["offset_mapping"])
            if len(input_ids) != len(offsets):
                raise ValueError("Tokenizer input IDs and offset mappings have different lengths.")

            truncated = len(input_ids) >= max_length
            input_ids = input_ids[:max_length]
            offsets = offsets[:max_length]
            appended_eos = False
            if not truncated:
                input_ids.append(eos_token_id)
                offsets.append((len(text), len(text)))
                appended_eos = True

            labels = []
            final_turn_is_assistant = bool(
                assistant_spans and assistant_spans[-1][1] >= len(text)
            )
            for index, (token_id, (start, end)) in enumerate(zip(input_ids, offsets)):
                is_assistant_target = any(
                    start < span_end and end > span_start
                    for span_start, span_end in assistant_spans
                )
                if (
                    appended_eos
                    and final_turn_is_assistant
                    and index == len(input_ids) - 1
                ):
                    is_assistant_target = True
                labels.append(
                    token_id if not mask_prompt or is_assistant_target else -100
                )

            if any(label != -100 for label in labels[1:]):
                self.samples.append(
                    {
                        "input_ids": torch.tensor(input_ids, dtype=torch.long),
                        "labels": torch.tensor(labels, dtype=torch.long),
                    }
                )

        if not self.samples:
            raise ValueError(
                "No dialogue samples contain assistant target tokens within max_length."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def make_collate_fn(pad_token_id):
    if pad_token_id is None:
        raise ValueError("A pad token ID is required for batch collation.")

    def collate(batch):
        if not batch:
            raise ValueError("Cannot collate an empty batch.")
        max_len = max(item["input_ids"].size(0) for item in batch)
        input_ids_batch = []
        attention_mask_batch = []
        labels_batch = []

        for item in batch:
            seq_len = item["input_ids"].size(0)
            pad_len = max_len - seq_len
            input_ids_batch.append(
                torch.cat(
                    (
                        item["input_ids"],
                        torch.full((pad_len,), pad_token_id, dtype=torch.long),
                    )
                )
            )
            attention_mask_batch.append(
                torch.cat(
                    (
                        torch.ones(seq_len, dtype=torch.long),
                        torch.zeros(pad_len, dtype=torch.long),
                    )
                )
            )
            labels_batch.append(
                torch.cat(
                    (
                        item["labels"],
                        torch.full((pad_len,), -100, dtype=torch.long),
                    )
                )
            )

        return {
            "input_ids": torch.stack(input_ids_batch),
            "attention_mask": torch.stack(attention_mask_batch),
            "labels": torch.stack(labels_batch),
        }

    return collate
