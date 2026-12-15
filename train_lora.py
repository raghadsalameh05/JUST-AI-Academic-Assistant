"""Phase 3, Part A: LoRA (16-bit base) and QLoRA (4-bit NF4 base).

    python train_lora.py                  # LoRA
    python train_lora.py --four-bit       # QLoRA (the only difference: 4-bit loading)
    python train_lora.py --max-steps 3    # smoke test (add --four-bit for QLoRA)
"""
import argparse
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import pandas as pd
import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments, default_data_collator, set_seed)

from src.data_utils import (build_datasets, generate_answers, save_loss_curve,
                            save_versions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--four-bit", action="store_true", help="QLoRA instead of LoRA")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test, e.g. 3")
    ap.add_argument("--results", default="results/phase3")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))["phase3"]
    tag = "qlora" if args.four_bit else "lora"
    smoke = args.max_steps > 0
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    best_dir = Path(cfg["runs"][tag]["output_dir"])

    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds, val_ds = build_datasets(tokenizer, cfg["data"]["sft_pairs"], cfg["max_length"])

    if args.four_bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_name"], quantization_config=bnb, dtype=torch.float16, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_name"], dtype=torch.float16, device_map={"": 0})

    lc = cfg["lora"]
    set_seed(cfg["seed"])
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=lc["r"], lora_alpha=lc["alpha"],
        lora_dropout=lc["dropout"], target_modules=lc["target_modules"]))
    model.config.use_cache = False
    model.print_trainable_parameters()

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
        fp16=True, bf16=False,                       # T4 has no bf16
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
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

    # Score the test questions (greedy, same settings for every model)
    model.eval()
    model.config.use_cache = True
    test = pd.read_csv(cfg["data"]["test_questions"])
    test["Model_Answer"] = generate_answers(model, tokenizer, test["Question"].tolist(),
                                            cfg["max_new_tokens"])
    test.to_csv(results / f"{tag}_results.csv", index=False)

    save_loss_curve(results / f"{tag}_history.csv", results / f"{tag}_loss_curve.png",
                    f"{tag.upper()} training")
    save_versions(results / f"{tag}_library_versions.json",
                  ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "datasets"])
    print(f"Done. Adapter in {best_dir}, results in {results}")


if __name__ == "__main__":
    main()
