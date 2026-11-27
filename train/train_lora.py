#!/usr/bin/env python3
"""QLoRA fine-tune of a small instruct model on sft/train.jsonl.

Loss is on the note (completion) only. Saves the LoRA adapter, tokenizer and a
run.json with the settings and training stats to runs/<name>/.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", default="sft/train.jsonl")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=1024)
    a = ap.parse_args()

    out = Path("runs") / a.name
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map="cuda",
    )
    ds = load_dataset("json", data_files=a.train)["train"].remove_columns(["id"])
    cfg = SFTConfig(
        output_dir=str(out / "ckpt"),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        gradient_checkpointing=a.grad_accum > 1,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # transformers 5: a float < 1 is a ratio
        logging_steps=25,
        save_strategy="no",
        bf16=True,
        report_to=[],
        max_length=a.max_length,
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=LoraConfig(
            r=a.rank,
            lora_alpha=2 * a.rank,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    t = time.time()
    res = trainer.train()
    secs = time.time() - t
    trainer.model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    run = {
        "model": a.model,
        "examples": len(ds),
        "epochs": a.epochs,
        "lr": a.lr,
        "rank": a.rank,
        "batch": a.batch,
        "grad_accum": a.grad_accum,
        "train_loss": res.training_loss,
        "train_seconds": round(secs),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "log": trainer.state.log_history,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(
        f"DONE {a.name}: loss {res.training_loss:.3f}, {secs/60:.1f} min, {run['peak_vram_gb']} GB"
    )


if __name__ == "__main__":
    main()
