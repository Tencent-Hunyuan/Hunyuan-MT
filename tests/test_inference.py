"""Exercise the launchers and clients without a GPU, model weights or network."""

import io
import json
import os
import runpy
import secrets
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


INFERENCE = Path(__file__).resolve().parents[1] / "inference"


class InferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.root = self.work / "approved snapshots"
        self.model = self.root / "Hunyuan-MT-7B"
        self.model.mkdir(parents=True)
        (self.model / "config.json").write_text("{}")
        (self.model / "model.safetensors").touch()
        self.key = secrets.token_urlsafe(32)
        self.env = {
            "PATH": f"{self.work}:{os.defpath}",
            "REAL_PYTHON": sys.executable,
            "MODEL_ROOT": str(self.root),
            "MODEL_PATH": self.model.name,
            "VLLM_API_KEY": self.key,
            "EXPECTED_KEY": self.key,
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
        }
        # Run the real configuration check, but capture the vLLM invocation.
        self.stub("python3", r'''
case "$2" in */secure_config.py) exec "$REAL_PYTHON" "$@" ;; esac
test "$PWD" = "$MODEL_ROOT"
test "$VLLM_API_KEY" = "$EXPECTED_KEY"
test "$VLLM_ALLOW_RUNTIME_LORA_UPDATING" = 0
test "$HF_HUB_OFFLINE" = 1
printf '%s\n' "$@"
exit "${SERVER_STATUS:-0}"
''')
        self.stub("curl", r'''
IFS= read -r header
test "$header" = "Authorization: Bearer $EXPECTED_KEY"
printf '%s\n' "$@"
''')

    def stub(self, name, body):
        path = self.work / name
        path.write_text("#!/bin/sh\nset -eu\n" + body)
        path.chmod(0o700)

    def script(self, filename, *args, **env):
        result = subprocess.run(
            ["bash", INFERENCE / filename, *args], cwd=self.work,
            env={**self.env, **env}, capture_output=True, text=True, timeout=10,
        )
        self.assertNotIn(self.key, result.stdout + result.stderr)
        return result

    def test_server_presets(self):
        for suffix, extra in {
            "": [], "_fp8": ["--kv-cache-dtype", "fp8"],
            "_int4": ["--quantization", "gptq_marlin"],
            "_int8": ["--quantization", "experts_int8"],
        }.items():
            with self.subTest(suffix=suffix):
                result = self.script(f"run_server{suffix}.sh")
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.splitlines()
                self.assertEqual(args[:3], ["-I", "-m", "vllm.entrypoints.openai.api_server"])
                self.assertNotIn("--trust-remote-code", args)
                for option, value in {
                    "--host": "127.0.0.1", "--port": "8021", "--allowed-origins": "[]",
                    "--model": f"./{self.model.name}", "--served-model-name": "hunyuan",
                    "--load-format": "safetensors",
                }.items():
                    self.assertEqual(args.count(option), 1)
                    self.assertEqual(args[args.index(option) + 1], value)
                self.assertEqual(args[args.index("--disable-log-stats") + 1:], extra)

    def test_invalid_config_stops_before_server(self):
        outside = self.work / "other"
        outside.mkdir()
        (self.root / "linked").symlink_to(outside, target_is_directory=True)
        for env in [
            {"VLLM_API_KEY": ""}, {"VLLM_API_KEY": "EMPTY"}, {"VLLM_API_KEY": " " * 32},
            {"MODEL_ROOT": ""}, {"MODEL_ROOT": "/"}, {"MODEL_PATH": ""},
            {"MODEL_PATH": str(outside)}, {"MODEL_PATH": "../other"},
            {"MODEL_PATH": "tencent/Hunyuan-MT-7B"}, {"MODEL_PATH": "linked"},
        ]:
            with self.subTest(env=env):
                self.assertNotEqual(self.script("run_server.sh", **env).returncode, 0)
        (self.model / "tokenizer.json").symlink_to(outside / "tokenizer.json")
        self.assertNotEqual(self.script("run_server.sh").returncode, 0)
        self.assertNotEqual(self.script("run_server.sh", "fp8", "extra").returncode, 0)
        self.assertFalse((self.work / "log_server.txt").exists())

    def test_server_failure_survives_logging(self):
        result = self.script("run_server.sh", MODEL_PATH=str(self.model), SERVER_STATUS="7")
        self.assertEqual(result.returncode, 7)

    def test_curl_client(self):
        self.assertNotEqual(self.script("openapi.sh", VLLM_API_KEY="").returncode, 0)
        result = self.script("openapi.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-H\n@-\n", result.stdout)
        self.assertEqual(json.loads(result.stdout.split("-d\n")[1])["model"], "hunyuan")

    def test_python_client(self):
        sdk = MagicMock()
        client = sdk.OpenAI.return_value.__enter__.return_value
        client.chat.completions.create.return_value = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
            # A final usage report has no choices.
            SimpleNamespace(choices=[], usage={"total_tokens": 3}),
        ]
        with patch.dict(os.environ, self.env), patch.dict(sys.modules, {"openai": sdk, "httpx": MagicMock()}), \
                patch.object(sys, "path", [str(INFERENCE), *sys.path]), patch.object(sys, "argv", ["client"]):
            with redirect_stdout(io.StringIO()) as output:
                runpy.run_path(str(INFERENCE / "run_openapi.py"), run_name="__main__")
        self.assertEqual(output.getvalue(), "hello")
        self.assertEqual(sdk.OpenAI.call_args.kwargs["api_key"], self.key)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["model"], "hunyuan")
