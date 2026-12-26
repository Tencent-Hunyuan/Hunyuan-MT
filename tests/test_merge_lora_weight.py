import sys
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from finetune.merge_lora_weight import main


def test_merge_preserves_saved_dtype(tmp_path):
    base = tmp_path / "base"
    adapter = tmp_path / "adapter"
    output = tmp_path / "merged"
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(config)
    model.save_pretrained(base)
    for name in ("hy.tiktoken", "tokenizer_config.json", "modeling_hunyuan.py",
                 "configuration_hunyuan.py", "tokenization_hy.py"):
        (base / name).touch()

    model = LlamaForCausalLM.from_pretrained(base)
    lora = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM"))
    lora.save_pretrained(adapter)

    with patch.object(sys, "argv", [
        "merge_lora_weight.py", "--base_model_path", str(base),
        "--adapter_model_path", str(adapter), "--output_path", str(output),
        "--save_dtype", "fp16",
    ]):
        main()

    assert AutoConfig.from_pretrained(base).dtype == torch.float32
    assert AutoConfig.from_pretrained(output).dtype == torch.float16
    reloaded = AutoModelForCausalLM.from_pretrained(output, dtype="auto")
    assert reloaded.dtype == torch.float16
    assert (output / "hy.tiktoken").is_file()
