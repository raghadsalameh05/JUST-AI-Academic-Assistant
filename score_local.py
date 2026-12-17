"""Phase 3, Part C: ask the 30 test questions to the local Ollama model
(temperature 0, same max answer length as the 16-bit run) and save the answers.

Usage:
    ollama create partc-model -f Modelfile
    python score_local.py          # needs Seed_Test_QA.csv in the same folder
Output: results_partC.csv and the average speed in tokens/s.
"""
import csv, json, urllib.request

MODEL = "partc-model"
rows = [r for r in csv.DictReader(open("Seed_Test_QA.csv", encoding="utf-8-sig"))
        if (r["Question"] or "").strip()]   # skip empty lines
assert len(rows) == 30, f"expected 30 questions, found {len(rows)}"

out, total_tokens, total_ns = [], 0, 0
for i, r in enumerate(rows, 1):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": r["Question"]}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 100, "seed": 0},
    }).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    ans = d["message"]["content"].strip()
    total_tokens += d.get("eval_count", 0)
    total_ns += d.get("eval_duration", 0)
    out.append({"Question": r["Question"], "Expected_Answer": r["Expected_Answer"],
                "Model_Answer": ans})
    print(i, ans[:80])

with open("results_partC.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["Question", "Expected_Answer", "Model_Answer"])
    w.writeheader()
    w.writerows(out)

print("Done. Average speed (tokens/s):", round(total_tokens / (total_ns / 1e9), 2))
