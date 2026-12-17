import unittest

import torch

from qlora_dataset import (
    MaskedDialogueDataset,
    format_block,
    make_collate_fn,
)


class CharacterTokenizer:
    eos_token_id = 2
    eos_token = "<eos>"
    pad_token_id = 0

    def __call__(
        self,
        text,
        add_special_tokens=True,
        **options,
    ):
        if options.get("return_offsets_mapping") is not True:
            raise AssertionError("Dataset must request token offsets for exact loss masking.")
        if options.get("padding") is not False or options.get("truncation") is not False:
            raise AssertionError("Dataset should tokenize unpadded text before applying its context limit.")
        input_ids = [ord(character) + 10 for character in text]
        offsets = [(index, index + 1) for index in range(len(text))]
        if add_special_tokens:
            input_ids.insert(0, 1)
            offsets.insert(0, (0, 0))
        return {"input_ids": input_ids, "offset_mapping": offsets}


class QloraDatasetTests(unittest.TestCase):
    def test_fast_tokenizer_offsets_keep_assistant_targets_only(self):
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
            from transformers import PreTrainedTokenizerFast
        except ModuleNotFoundError:
            self.skipTest("Hugging Face tokenizers are optional in the base environment.")

        text = (
            "Human: where can I save?\n"
            "Assistant: compare insured savings accounts.\n\n"
            "Human: what should I check?\n"
            "Assistant: review fees and withdrawal rules."
        )
        backend = Tokenizer(models.BPE(unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(
            [text],
            trainers.BpeTrainer(
                vocab_size=300,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                special_tokens=["[UNK]", "<|bos|>", "<|eos|>"],
            ),
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="[UNK]",
            bos_token="<|bos|>",
            eos_token="<|eos|>",
            pad_token="<|eos|>",
        )

        sample = MaskedDialogueDataset([text], tokenizer, max_length=256)[0]
        formatted = format_block(text)
        offsets = tokenizer(
            formatted,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )["offset_mapping"]
        prompt_span = (formatted.index("where can I save?"), formatted.index("where can I save?") + len("where can I save?"))
        answer_span = (
            formatted.index("compare insured savings accounts."),
            formatted.index("compare insured savings accounts.") + len("compare insured savings accounts."),
        )
        prompt_indices = [
            index
            for index, (start, end) in enumerate(offsets)
            if start < prompt_span[1] and end > prompt_span[0]
        ]
        answer_indices = [
            index
            for index, (start, end) in enumerate(offsets)
            if start < answer_span[1] and end > answer_span[0]
        ]

        self.assertTrue(prompt_indices)
        self.assertTrue(answer_indices)
        self.assertTrue(torch.all(sample["labels"][prompt_indices] == -100))
        self.assertTrue(torch.all(sample["labels"][answer_indices] != -100))

    def test_format_block_preserves_continuations_and_roles(self):
        block = (
            "Human: first question\n"
            "context continuation\n"
            "Assistant: first answer\n"
            "answer continuation\n"
            "Human: second question\n"
            "Assistant: second answer"
        )

        self.assertEqual(
            format_block(block),
            "### User:\nfirst question\ncontext continuation\n"
            "### Assistant:\nfirst answer\nanswer continuation\n"
            "### User:\nsecond question\n### Assistant:\nsecond answer",
        )

    def test_masks_each_user_turn_and_trains_all_assistant_turns(self):
        block = (
            "Human: first question\n"
            "Assistant: first answer\n"
            "Human: second question\n"
            "Assistant: second answer\n"
            "assistant continuation"
        )
        dataset = MaskedDialogueDataset([block], CharacterTokenizer(), max_length=512)
        sample = dataset[0]
        formatted = format_block(block)
        supervised_text = "".join(
            chr(token_id - 10)
            for token_id, label in zip(
                sample["input_ids"].tolist(),
                sample["labels"].tolist(),
            )
            if label != -100 and token_id > 10
        )

        self.assertIn("first answer", supervised_text)
        self.assertIn("second answer", supervised_text)
        self.assertIn("second answer\nassistant continuation", supervised_text)
        self.assertNotIn("first question", supervised_text)
        self.assertNotIn("second question", supervised_text)
        self.assertIn("### User:", formatted)
        self.assertEqual(sample["labels"][-1].item(), CharacterTokenizer.eos_token_id)

    def test_discards_samples_truncated_before_assistant_targets(self):
        block = "Human: " + ("long prompt " * 20) + "\nAssistant: answer"
        with self.assertRaisesRegex(ValueError, "No dialogue samples"):
            MaskedDialogueDataset([block], CharacterTokenizer(), max_length=16)

    def test_collation_right_pads_inputs_masks_and_labels(self):
        dataset = MaskedDialogueDataset(
            [
                "Human: short\nAssistant: yes",
                "Human: longer prompt\nAssistant: longer answer",
            ],
            CharacterTokenizer(),
            max_length=128,
        )
        batch = make_collate_fn(0)([dataset[0], dataset[1]])

        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertEqual(batch["attention_mask"].shape, batch["input_ids"].shape)
        self.assertEqual(batch["labels"].shape, batch["input_ids"].shape)
        self.assertTrue(torch.all(batch["labels"][batch["attention_mask"] == 0] == -100))
        self.assertEqual(batch["attention_mask"][0, -1].item(), 0)
        self.assertEqual(batch["attention_mask"][1, -1].item(), 1)


if __name__ == "__main__":
    unittest.main()
