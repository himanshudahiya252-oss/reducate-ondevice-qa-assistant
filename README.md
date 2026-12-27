# On-Device Curriculum QA Assistant — Reducate.ai / Planto.ai Assignment 1
**Sahil Dahiya** · BS Computer Science & Data Analytics, IIT Patna (2025–2027) · AI and Data Science Intern assignment

A question-answering assistant that runs **fully on your own laptop**: no paid API, no cloud model, no data leaving the machine. It answers from one public 94-page curriculum document and shows the page/passage behind every answer. If the answer is not in the document, it says `NOT_IN_DOCUMENT` instead of guessing.

## What is inside
| Piece | Choice | Why |
|---|---|---|
| Small language model | **Qwen2.5-0.5B-Instruct** (0.5B params, Apache-2.0), GGUF Q4_K_M (~0.4 GB) | Well under the 4B limit, runs on a normal laptop CPU, instruction-tuned |
| Local runtime | llama.cpp (`llama-server` on 127.0.0.1) or `llama-cpp-python` | Open source, offline after one download |
| Document | Modern College of Engineering, Pune — *Third Year B.Tech Artificial Intelligence and Data Science curriculum 2026–27*, **94 pages**, public PDF in `data/` | A real university syllabus, as suggested in the brief |
| Retrieval | TF-IDF over overlapping chunks, pure Python (`src/assistant.py`) | No heavy dependencies, every step explainable on a call |
| Citations | Retrieved passages printed with `[p.N]` and scores | Verify any answer in seconds |
| Evaluation | 25 self-written questions (10 easy / 10 hard / 5 not-in-document) in `tests/questions.json`, runner in `src/evaluate.py`, raw output in `results/` | Honest numbers, before/after chunk-size change |

## Run it in under 10 minutes
```bash
git clone <this-repo> && cd <this-repo>
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install pypdf llama-cpp-python
bash download_model.sh        # one-time ~0.4 GB model download; offline after this
python3 -m src.assistant "What is the course code and credits for Machine Learning Algorithms?"
python3 -m src.assistant      # interactive mode, blank line to quit
```
> Note: `llama-cpp-python` compiles llama.cpp on some systems and can take a few minutes. Faster alternative: download the prebuilt `llama-server` binary for your OS from the llama.cpp GitHub releases, run it with the same GGUF file on port 8080, then set `LLAMA_SERVER_URL=http://127.0.0.1:8080` before the commands above. That is how the numbers in `results/` were produced (CPU only).
>
> No model yet? `python3 -m src.assistant --extractive "your question"` shows the cited passages only, so retrieval can be inspected immediately. Evaluation numbers were produced **with** the local model, not extractive mode.

## Reproduce the evaluation
```bash
LLAMA_SERVER_URL=http://127.0.0.1:8080 python3 -m src.evaluate
# writes results/evaluation.json and results/evaluation.csv
# Run 1: chunk size 900. Run 2: chunk size 450. Nothing else changes.
```

## How it works (30 seconds)
PDF → text per page → overlapping chunks (450 chars, 100 overlap) → TF-IDF index → top-3 passages for the question → if best score is below threshold, refuse (`NOT_IN_DOCUMENT`) → otherwise the local Qwen model answers **only** from those passages, copying codes/marks exactly and ending with a page citation. Temperature 0 for repeatability.

## Honest limits
- A 0.5B model sometimes copies the wrong semester/marks from a similar course. The evaluation sheet lists the worst failures; citations exist so a human can catch them.
- TF-IDF retrieval misses paraphrases with no shared words. Next step: local embeddings (e.g. a small sentence-transformer) + reranking.
- Timings in `results/` are from a shared 1.5-CPU VM; a normal laptop will be faster. Memory is reported as measured RSS, not estimated.

## AI tools disclosure
AI tools were used as allowed by the brief: an AI coding assistant (Muse) helped write and debug the Python code, draft the question set structure, scoring sheet layout and pitch/interview scripts, and run the evaluation. The document, model and all reported numbers are real and reproducible from this repo. I can explain every line on a live call.

## Files
- `src/assistant.py` — retrieval + local model + CLI
- `src/evaluate.py` — 25-question evaluation, before/after
- `tests/questions.json` — questions, expected answers, expected pages
- `data/` — the public 94-page curriculum PDF + source note
- `results/` — evaluation JSON/CSV and university scoring CSV
- `download_model.sh` — one-time model download
