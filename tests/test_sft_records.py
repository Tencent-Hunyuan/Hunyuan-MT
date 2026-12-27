import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from finetune.finetune import SFTDataset


class DatasetRecordTests(unittest.TestCase):
    def test_blank_lines_and_utf8_signature_do_not_change_records(self):
        rows = [{"messages": [{"role": "user", "content": text}]} for text in ("你好", "hello")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            for encoding in ("utf-8", "utf-8-sig"):
                for padding in ("", " \n\t\n"):
                    with self.subTest(encoding=encoding, padding=padding):
                        text = padding.join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
                        path.write_text(text + padding, encoding=encoding)
                        dataset = SFTDataset(path, tokenizer=None)
                        dataset.encode_data = Mock(side_effect=lambda data: data)
                        self.assertEqual(len(dataset), len(rows))
                        self.assertEqual([dataset[i] for i in range(len(dataset))], rows)

    def test_nonblank_invalid_json_still_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text("not json\n", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                SFTDataset(path, tokenizer=None)[0]
