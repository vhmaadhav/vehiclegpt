"""LoRA SFT with TRL on the rows native/data.py writes. Glue only; excluded from basedpyright.

  modal run carbench/native/sft_modal.py::smoke
  modal run --detach carbench/native/sft_modal.py::train --model-id Qwen/Qwen3-1.7B \
      --data /vol/native/full-k8/sft.jsonl --out /vol/native/models/qwen3-1.7b-sft
"""

import json
import sys

import modal

app = modal.App("carbench-native-sft")
vol = modal.Volume.from_name("carbench-native", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.57.1",
        "trl==0.21.0",
        "peft==0.17.1",
        "accelerate==1.10.1",
        "datasets>=3.0.0",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
)


@app.function(image=image, gpu="A10G", volumes={"/vol/native": vol}, timeout=12 * 3600)
def train(model_id: str, data: str, out: str, steps: int = 1500, lr: float = 2e-4) -> str:
    """LoRA r=64 on attention and MLP, effective batch 8, max length 4096, merged weights to out."""
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    with open(data) as f:
        rows = [json.loads(line) for line in f]
    dataset = Dataset.from_list([{"messages": r["messages"], "tools": r["tools"]} for r in rows])
    trainer = SFTTrainer(
        model=model_id,
        args=SFTConfig(
            output_dir=out,
            max_steps=steps,
            learning_rate=lr,
            bf16=True,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            max_length=4096,
            logging_steps=10,
            save_strategy="no",
            report_to=[],
        ),
        train_dataset=dataset,
        peft_config=LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=[f"{m}_proj" for m in ("q", "k", "v", "o", "gate", "up", "down")],
        ),
    )
    trainer.train()
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out)
    trainer.processing_class.save_pretrained(out)
    vol.commit()
    return out


@app.local_entrypoint()
def smoke() -> None:
    """20 steps on the smoke file from data.py build --limit 5 --k 2."""
    out = train.remote(
        "Qwen/Qwen3-0.6B", "/vol/native/smoke-n5-k2/sft.jsonl", "/vol/native/models/smoke", 20
    )
    sys.stdout.write(f"{out}\n")
