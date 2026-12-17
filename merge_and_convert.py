"""Phase 3, Part C: merge a LoRA/QLoRA adapter into the 16-bit base model,
convert it to GGUF (F16) and quantize it to Q4_K_M.

Usage (run on a GPU notebook, e.g. Kaggle T4):
    python merge_and_convert.py --adapter /path/to/qlora_best \
        --base HuggingFaceTB/SmolLM2-1.7B-Instruct --out merged

Requirements: torch, transformers, peft, gguf, sentencepiece, git, cmake.
If peft raises an ImportError about torchao, run:  pip uninstall -y torchao
"""
import argparse
import subprocess
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="folder with adapter_config.json")
    ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--out", default="merged")
    ap.add_argument("--llama_cpp", default="llama.cpp")
    ap.add_argument("--quant", default="Q4_K_M")
    args = ap.parse_args()

    out = Path(args.out)

    # 1) Merge into the 16-bit base model (even for a QLoRA adapter).
    tok = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(out)
    tok.save_pretrained(out)
    print("Merged model saved to", out)

    # 2) Get llama.cpp and build the quantizer (CPU build is enough).
    if not Path(args.llama_cpp).exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/ggml-org/llama.cpp", args.llama_cpp])
    run(["cmake", "-S", args.llama_cpp, "-B", f"{args.llama_cpp}/build",
         "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"])
    run(["cmake", "--build", f"{args.llama_cpp}/build",
         "--target", "llama-quantize", "-j", "4"])

    # 3) Convert to GGUF F16, then quantize.
    f16 = f"model-F16.gguf"
    q = f"model-{args.quant}.gguf"
    run(["python", f"{args.llama_cpp}/convert_hf_to_gguf.py", str(out),
         "--outfile", f16, "--outtype", "f16"])
    run([f"{args.llama_cpp}/build/bin/llama-quantize", f16, q, args.quant])
    print("Done:", q, f"({Path(q).stat().st_size / 1024**2:.0f} MiB)")


if __name__ == "__main__":
    main()
