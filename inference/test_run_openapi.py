import io
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from unittest.mock import patch

from inference import run_openapi


class StreamTest(unittest.TestCase):
    @patch.object(run_openapi, "OpenAI")
    def test_usage_only_chunk(self, client):
        client.return_value.chat.completions.create.return_value = [
            Namespace(choices=[Namespace(delta=Namespace(content="hello"))]),
            Namespace(choices=[Namespace(delta=Namespace(content=None))]),
            Namespace(choices=[], usage={"total_tokens": 3}),
        ]

        with redirect_stdout(io.StringIO()) as output:
            run_openapi.main(Namespace(model_path="test"))

        self.assertEqual(output.getvalue(), "hello")
