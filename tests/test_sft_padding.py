import unittest
from unittest.mock import Mock

import torch

from finetune.finetune import DataCollatorForSupervisedDataset, IGNORE_INDEX, SFTDataset


class PaddingTest(unittest.TestCase):
    def test_padding_uses_token_id_instead_of_encoded_prefix(self):
        tokenizer = Mock(pad_token="<pad>", pad_token_id=0)
        # Some tokenizers add a beginning-of-sequence token during encode().
        tokenizer.encode.return_value = [1, 0]
        tokenizer.apply_chat_template.return_value = [1, 2, 3, 4]
        tokenizer.convert_tokens_to_ids.side_effect = {"<|extra_0|>": 2, "<|eos|>": 4}.__getitem__
        dataset = SFTDataset.__new__(SFTDataset)
        dataset.tokenizer = tokenizer
        dataset.model_size = "7B"
        dataset.max_seq_length = 4
        row = dataset.encode_data({"messages": []})
        self.assertEqual(row["attention_mask"].tolist(), [True] * 4)

        short = {"input_ids": torch.tensor([1, 4]), "labels": torch.tensor([IGNORE_INDEX, 4])}
        batch = DataCollatorForSupervisedDataset(tokenizer)([row, short])
        self.assertEqual(batch["input_ids"][1].tolist(), [1, 4, 0, 0])
        self.assertEqual(batch["labels"][1].tolist(), [IGNORE_INDEX, 4, IGNORE_INDEX, IGNORE_INDEX])
        self.assertEqual(batch["attention_mask"][1].tolist(), [True, True, False, False])
        tokenizer.encode.assert_not_called()

    def test_end_tokens_can_share_the_padding_id(self):
        tokenizer = Mock(pad_token="<eos>", pad_token_id=4)
        tokenizer.encode.return_value = [4]
        rows = [
            {"input_ids": torch.tensor(tokens), "labels": torch.tensor(tokens)}
            for tokens in ([1, 4], [1, 3, 4])
        ]
        batch = DataCollatorForSupervisedDataset(tokenizer)(rows)
        self.assertEqual(batch["input_ids"].tolist(), [[1, 4, 4], [1, 3, 4]])
        self.assertEqual(batch["attention_mask"].tolist(), [[True, True, False], [True, True, True]])
