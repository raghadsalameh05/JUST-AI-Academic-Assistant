# SCOREBOARD

Accuracy = points / 30 on the 30-question seed test (greedy decoding, 100-token limit for Phase 3).
Refusal accuracy = safe abstentions on the five out-of-scope questions (Q26-30).
Phase 2 rows are copied from the team report as reported (not re-scored).

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---|---|---|---|
| 2 | GPT-2 small | Base, no training | 1.67% | not reported | — | — |
| 2 | GPT-2 small + continued pretraining | Full fine-tuning | 0.00% | not reported | not recorded | not recorded |
| 2 | GPT-2 small + continued pretraining + SFT | Full fine-tuning | 21.67% | 13/13 | not recorded | not recorded |
| 3 | SmolLM2-1.7B-Instruct, zero-shot | No training | 5.00% | 1/5 | — | — |
| 3 | SmolLM2-1.7B-Instruct, 3-shot prompt | No training | 8.33% | 0/5 | — | — |
| 3 | SmolLM2-1.7B-Instruct + SFT | LoRA (16-bit base) | 3.33% | 0/5 | 10.58 GiB | 393.2 s |
| 3 | SmolLM2-1.7B-Instruct + SFT | QLoRA (4-bit base) | 8.33% | 0/5 | 1.98 GiB | 433.33 s |
| 3 | SmolLM2-1.7B-Instruct + SFT | QLoRA with Unsloth | 8.33% | 0/5 | 6.34 GiB | 215.82 s |
| 3 | Best model (QLoRA), Q4_K_M GGUF on a laptop | Local deployment (Ollama, CPU only) | 3.33% | 0/5 | — | — |
