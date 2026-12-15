"""Phase 3, Part B: QLoRA with Unsloth (same model, data, rank, lr, batch size, steps).

    python train_unsloth.py                # full run
    python train_unsloth.py --max-steps 3  # smoke test
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from unsloth import FastLanguageModel   # must be imported before transformers / peft

import argparse
import gc
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from transformers import Trainer, TrainingArguments, default_data_collator, set_seed

from src.data_utils import (build_datasets, generate_answers, save_loss_curve,
                            save_versions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test, e.g. 3")
    ap.add_argument("--results", default="results/phase3")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))["phase3"]
    tag = "unsloth"
    smoke = args.max_steps > 0
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    best_dir = Path(cfg["runs"][tag]["output_dir"])

    set_seed(cfg["seed"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model_name"], max_seq_length=cfg["max_length"],
        dtype=torch.float16, load_in_4bit=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds, val_ds = build_datasets(tokenizer, cfg["data"]["sft_pairs"], cfg["max_length"])

    lc = cfg["lora"]
    set_seed(cfg["seed"])
    model = FastLanguageModel.get_peft_model(
        model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
        target_modules=lc["unsloth_target_modules"],
        use_gradient_checkpointing="unsloth",        # Unsloth's own version
        random_state=cfg["seed"])
    model.print_trainable_parameters()               # expect 18,087,936

    t = cfg["training"]
    targs = TrainingArguments(
        output_dir=f"outputs/{tag}_run",
        num_train_epochs=t["epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=t["per_device_batch_size"],
        per_device_eval_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["grad_accum_steps"],
        learning_rate=t["learning_rate"],
        warmup_steps=t["warmup_steps"],
        optim=t["optim"],
        fp16=True, bf16=False,
        eval_strategy="no" if smoke else "steps",
        eval_steps=t["eval_steps"],
        save_strategy="no" if smoke else "steps",
        save_steps=t["save_steps"],
        save_total_limit=2,
        load_best_model_at_end=not smoke,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=1 if smoke else t["logging_steps"],
        report_to="none",
        seed=cfg["seed"], data_seed=cfg["seed"],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=None if smoke else val_ds,
                      data_collator=default_data_collator)

    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    if smoke:
        print(f"Smoke test done. peak GiB: {peak_gib:.2f}")
        return

    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    adapter_bytes = sum(p.stat().st_size for p in best_dir.iterdir()
                        if p.is_file() and p.name.startswith("adapter"))

    metrics = pd.DataFrame([{
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_steps": trainer.state.global_step,
        "training_seconds": round(seconds, 2),
        "peak_gpu0_GiB": round(peak_gib, 2),
        "adapter_folder_MiB": round(adapter_bytes / 1024**2, 2),
        "best_validation_loss": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }])
    metrics.to_csv(results / f"{tag}_metrics.csv", index=False)
    pd.DataFrame(trainer.state.log_history).to_csv(results / f"{tag}_history.csv", index=False)
    (results / f"{tag}_training_args.json").write_text(targs.to_json_string())
    print(metrics.to_string(index=False))

    FastLanguageModel.for_inference(model)
    model.eval()
    test = pd.read_csv(cfg["data"]["test_questions"])
    test["Model_Answer"] = generate_answers(model, tokenizer, test["Question"].tolist(),
                                            cfg["max_new_tokens"])
    test.to_csv(results / f"{tag}_results.csv", index=False)

    save_loss_curve(results / f"{tag}_history.csv", results / f"{tag}_loss_curve.png",
                    "QLoRA with Unsloth")
    save_versions(results / f"{tag}_library_versions.json",
                  ["unsloth", "unsloth_zoo", "torch", "transformers", "peft",
                   "bitsandbytes", "accelerate", "datasets"])
    print(f"Done. Adapter in {best_dir}, results in {results}")


if __name__ == "__main__":
    main()
