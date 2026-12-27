"""Run the 25-question evaluation twice: chunk 900 (before) vs chunk 450 (after).
Only chunk size changes; model, prompt, retrieval and threshold are identical.
Scoring: 1.0 if every required keyword group appears in the answer, 0.5 if at least
half appear, else 0. Hallucination = answering a not-in-document question with
anything other than NOT_IN_DOCUMENT, or a zero-score factual answer (not a refusal).
Memory: peak RSS of this process + llama-server process if found (Linux /proc).
"""
import csv, json, os, resource, statistics, subprocess, sys, time
sys.path.insert(0, ".")
from src.assistant import Assistant

PDF="data/modern-college-ty-btech-aids-curriculum-2026-27.pdf"
MODEL="models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"

def server_rss_mb():
    try:
        out=subprocess.check_output(["bash","-c","ps -o rss= -C llama-server | head -1"],text=True).strip()
        return round(int(out)/1024,1) if out else None
    except Exception:
        return None

def score(answer, groups):
    a=answer.lower()
    hits=sum(1 for g in groups if any(k in a for k in g))
    if hits==len(groups): return 1.0
    if hits>=len(groups)/2 and hits>0: return 0.5
    return 0.0

def run(chunk_size, label):
    assistant=Assistant(PDF, MODEL, chunk_size=chunk_size, overlap=100)
    questions=json.load(open("tests/questions.json"))
    rows=[]
    for q in questions:
        r=assistant.ask(q["question"])
        s=score(r["answer"], q["required_keyword_groups"])
        refused="not_in_document" in r["answer"].lower()
        hallucinated = (q["difficulty"]=="not_in_document" and not refused) or (s==0.0 and not refused)
        rows.append({**q, "run":label, "answer":r["answer"], "cited_pages":r["citations"],
                     "best_score":r["best_score"], "seconds":r["seconds"], "score":s,
                     "hallucinated":hallucinated})
        print(f"[{label}] Q{q['id']} {q['difficulty']} score={s} {r['seconds']}s :: {r['answer'][:110]}", flush=True)
    summary={
        "run":label, "chunk_size":chunk_size, "chunks":len(assistant.chunks),
        "pages":len(assistant.pages),
        "accuracy_mean_score":round(statistics.mean(r["score"] for r in rows),3),
        "fully_correct":sum(1 for r in rows if r["score"]==1.0),
        "partial":sum(1 for r in rows if r["score"]==0.5),
        "wrong":sum(1 for r in rows if r["score"]==0.0),
        "easy_accuracy":round(statistics.mean(r["score"] for r in rows if r["difficulty"]=="easy"),3),
        "hard_accuracy":round(statistics.mean(r["score"] for r in rows if r["difficulty"]=="hard"),3),
        "not_in_doc_accuracy":round(statistics.mean(r["score"] for r in rows if r["difficulty"]=="not_in_document"),3),
        "hallucinations":sum(1 for r in rows if r["hallucinated"]),
        "hallucination_rate":round(statistics.mean(r["hallucinated"] for r in rows),3),
        "avg_seconds":round(statistics.mean(r["seconds"] for r in rows),2),
        "median_seconds":round(statistics.median(r["seconds"] for r in rows),2),
        "max_seconds":max(r["seconds"] for r in rows),
        "eval_process_peak_rss_mb":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
        "llama_server_rss_mb":server_rss_mb(),
    }
    return rows, summary

if __name__=="__main__":
    os.makedirs("results", exist_ok=True)
    all_rows, summaries=[],[]
    for chunk,label in [(900,"before-chunk900"),(450,"after-chunk450")]:
        rows,summary=run(chunk,label)
        all_rows+=rows; summaries.append(summary)
        print(json.dumps(summary,indent=2), flush=True)
    json.dump({"summaries":summaries,"rows":all_rows}, open("results/evaluation.json","w"), indent=2)
    with open("results/evaluation.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["run","id","difficulty","question","expected","expected_page","answer","cited_pages","best_retrieval_score","seconds","score","hallucinated"])
        for r in all_rows:
            w.writerow([r["run"],r["id"],r["difficulty"],r["question"],r["expected"],r["expected_page"],
                        r["answer"],";".join(map(str,r["cited_pages"])),r["best_score"],r["seconds"],r["score"],r["hallucinated"]])
    print("Wrote results/evaluation.json and results/evaluation.csv")
