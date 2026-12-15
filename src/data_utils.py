"""Shared helpers for Phase 3: data preparation, answer generation, plots, versions.

Nothing heavy is imported at module level, so `import unsloth` in train_unsloth.py
can still come first.
"""
import json
from pathlib import Path


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_rows(tokenizer, examples, max_length):
    """Chat template + loss on the assistant answer only (prompt tokens get label -100)."""
    rows = []
    for ex in examples:
        messages = ex["messages"]
        prompt = tokenizer.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        assert full_ids[:len(prompt_ids)] == prompt_ids
        assert len(full_ids) <= max_length, "increase max_length"

        padding = max_length - len(full_ids)
        rows.append({
            "input_ids": full_ids + [tokenizer.pad_token_id] * padding,
            "attention_mask": [1] * len(full_ids) + [0] * padding,
            "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):] + [-100] * padding,
        })
    return rows


def build_datasets(tokenizer, jsonl_path, max_length):
    from datasets import Dataset

    data = load_jsonl(jsonl_path)
    train = [d for d in data if d["split"] == "train"]
    val = [d for d in data if d["split"] == "validation"]
    return (Dataset.from_list(build_rows(tokenizer, train, max_length)),
            Dataset.from_list(build_rows(tokenizer, val, max_length)))


def generate_answers(model, tokenizer, questions, max_new_tokens=100):
    """Greedy decoding, same settings for every model."""
    import torch

    answers = []
    for i, question in enumerate(questions, start=1):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True,
        )
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        answers.append(text.strip())
        print(f"{i}/{len(questions)}", flush=True)
    return answers


def save_loss_curve(history_csv, png_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    history = pd.read_csv(history_csv)
    train_rows = history.dropna(subset=["loss"])
    val_rows = history.dropna(subset=["eval_loss"])
    plt.figure(figsize=(7, 4))
    plt.plot(train_rows["step"], train_rows["loss"], marker="o", label="Training loss")
    plt.plot(val_rows["step"], val_rows["eval_loss"], marker="o", label="Validation loss")
    plt.xlabel("Training step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()


def save_versions(path, names):
    import importlib.metadata as im

    versions = {}
    for n in names:
        try:
            versions[n] = im.version(n)
        except im.PackageNotFoundError:
            versions[n] = "not found"
    Path(path).write_text(json.dumps(versions, indent=2))
    return versions
