Phase 3 - Part C and my part of Part D (Eman Obeidat)

merge_and_convert.py   merge the QLoRA adapter into the 16-bit base model, make the GGUF (Q4_K_M)
Modelfile              Ollama file (ChatML template, stop token, temperature 0)
score_local.py         asks the 30 test questions to the local Ollama model, saves the answers
SCOREBOARD.md          all scoreboard rows (Phase 2 copied from the team report, Phase 3 incl. the GGUF row)
PartD_local_model_part.docx   scoreboard row, error analysis and reflection for the local model

results/phase3/results_partC.csv      answers of the Q4_K_M GGUF model (Ollama, laptop)
results/phase3/results_16bit.csv      answers of the merged 16-bit model
results/phase3/compare_16bit_vs_gguf_with_draft.csv   side by side + draft points and error causes

Notes: .py files and Modelfile are plain text - open them with Notepad.
Do not commit GGUF files, weights or tokens.
GGUF model (private): JUST-AI-Academic-Assistant/gguf-model on Hugging Face.
