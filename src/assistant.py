"""On-device QA over a public curriculum PDF.
Retrieval: TF-IDF (pure Python). Generation: Qwen2.5-0.5B-Instruct GGUF via llama.cpp, fully local.
No paid API, no cloud model. If the GGUF file is absent, --extractive returns cited passages only
(clearly labelled) so the retrieval layer can still be inspected; evaluation numbers in this repo
were produced WITH the local model (see results/).
"""
import argparse, json, math, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

STOP=set("the a an and or of to in for on is are be by with as at from this that it its what which who when where how many much does do can will would should into about between".split())
def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t)>1]

def load_pages(pdf_path):
    from pypdf import PdfReader
    reader=PdfReader(str(pdf_path))
    return [(i+1, (p.extract_text() or "")) for i,p in enumerate(reader.pages)]

def chunk_pages(pages, size=450, overlap=100):
    chunks=[]
    for page, text in pages:
        text=re.sub(r"\s+"," ",text).strip()
        if not text: continue
        step=max(1,size-overlap)
        for start in range(0,len(text),step):
            piece=text[start:start+size].strip()
            if len(piece)>80:
                chunks.append({"page":page,"text":piece})
            if start+size>=len(text): break
    return chunks

class TfidfIndex:
    def __init__(self, chunks, title_boost=True):
        self.chunks=chunks; self.title_boost=title_boost
        self.df=Counter(); self.tf=[]
        for c in chunks:
            counts=Counter(tokens(c["text"]))
            self.tf.append(counts)
            for t in counts: self.df[t]+=1
        n=len(chunks)
        self.idf={t:math.log((n+1)/(d+1))+1 for t,d in self.df.items()}
        self.norms=[]
        for counts in self.tf:
            self.norms.append(math.sqrt(sum(( (1+math.log(v))*self.idf[t])**2 for t,v in counts.items())) or 1.0)
    def search(self, query, k=3):
        q=Counter(tokens(query))
        if not q: return []
        qvec={t:(1+math.log(v))*self.idf.get(t, math.log(len(self.chunks)+1)+1) for t,v in q.items()}
        qnorm=math.sqrt(sum(v*v for v in qvec.values())) or 1.0
        scores=[]
        for i,counts in enumerate(self.tf):
            s=sum(qvec[t]*(1+math.log(counts[t]))*self.idf[t] for t in q if t in counts)
            if s<=0: continue
            score=s/(qnorm*self.norms[i])
            # exact multi-word phrase from the question is a strong signal
            ql=query.lower()
            for n in (3,2):
                words=[w for w in re.findall(r"[a-z0-9]+",ql)]
                for j in range(len(words)-n+1):
                    if " ".join(words[j:j+n]) in self.chunks[i]["text"].lower():
                        score*=1.25
            if self.title_boost:
                # course-code / heading terms appearing early in a chunk are strong signals
                head=set(tokens(self.chunks[i]["text"][:160]))
                score*=1+0.08*len([t for t in q if t in head])
            scores.append((score,i))
        scores.sort(reverse=True)
        return [{"score":round(s,4),"page":self.chunks[i]["page"],"text":self.chunks[i]["text"]} for s,i in scores[:k]]

PROMPT_V2="""You answer questions ONLY from the passages below, taken from a college curriculum document.
Rules:
- Use only facts in the passages. Do not add outside knowledge.
- If the passages do not contain the answer, reply exactly: NOT_IN_DOCUMENT
- Answer in 1-3 short sentences. Copy course codes, marks and credits exactly as written.
- End with the citation like [p.9].

Passages:
{context}

Question: {question}
Answer:"""

PROMPT_V1="""Answer the question using the passages below. Cite the page.

Passages:
{context}

Question: {question}
Answer:"""

class LocalModel:
    """Local SLM only. Two local runtimes supported, both offline after download:
    1) llama-server on 127.0.0.1 (set LLAMA_SERVER_URL, e.g. http://127.0.0.1:8080)
    2) llama-cpp-python loading the GGUF file directly."""
    def __init__(self, model_path, n_ctx=2048, n_threads=4):
        self.server=os.environ.get("LLAMA_SERVER_URL","").rstrip("/")
        self.llm=None
        if not self.server:
            from llama_cpp import Llama
            self.llm=Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads, verbose=False)
    def generate(self, prompt, max_tokens=90):
        if self.server:
            import urllib.request
            body=json.dumps({"messages":[{"role":"user","content":prompt}],
                             "max_tokens":max_tokens,"temperature":0.0}).encode()
            req=urllib.request.Request(self.server+"/v1/chat/completions", data=body,
                                         headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                out=json.load(r)
            return out["choices"][0]["message"]["content"].strip()
        out=self.llm.create_chat_completion(
            messages=[{"role":"user","content":prompt}],
            max_tokens=max_tokens, temperature=0.0, top_p=1.0)
        return out["choices"][0]["message"]["content"].strip()

class Assistant:
    def __init__(self, pdf_path, model_path=None, chunk_size=450, overlap=100, top_k=3,
                 threshold=0.08, prompt_version="v2", title_boost=True):
        self.pages=load_pages(pdf_path)
        self.chunks=chunk_pages(self.pages, chunk_size, overlap)
        self.index=TfidfIndex(self.chunks, title_boost=title_boost)
        self.top_k=top_k; self.threshold=threshold; self.prompt_version=prompt_version
        self.model=LocalModel(model_path) if model_path else None
    def ask(self, question):
        t0=time.perf_counter()
        hits=self.index.search(question, k=self.top_k)
        best=hits[0]["score"] if hits else 0.0
        if not hits or best<self.threshold:
            return {"question":question,"answer":"NOT_IN_DOCUMENT","citations":[],
                    "retrieved":hits,"best_score":best,"seconds":round(time.perf_counter()-t0,3),
                    "mode":"refused-below-threshold"}
        context="\n\n".join(f"[p.{h['page']}] {h['text']}" for h in hits)
        if self.model is None:
            ans="EXTRACTIVE (no local model loaded): "+hits[0]["text"][:400]+f" [p.{hits[0]['page']}]"
            mode="extractive"
        else:
            template=PROMPT_V2 if self.prompt_version=="v2" else PROMPT_V1
            ans=self.model.generate(template.format(context=context, question=question))
            mode="local-slm"
        citations=sorted({h["page"] for h in hits})
        return {"question":question,"answer":ans,"citations":citations,"retrieved":hits,
                "best_score":best,"seconds":round(time.perf_counter()-t0,3),"mode":mode}

def main():
    ap=argparse.ArgumentParser(description="On-device curriculum QA (Qwen2.5-0.5B local, TF-IDF retrieval)")
    ap.add_argument("question", nargs="?", help="Question to ask")
    ap.add_argument("--pdf", default="data/modern-college-ty-btech-aids-curriculum-2026-27.pdf")
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
    ap.add_argument("--extractive", action="store_true", help="Skip SLM, show cited passage only")
    args=ap.parse_args()
    model=None if args.extractive else args.model
    if model and not Path(model).exists():
        print(f"Model file not found: {model}\nRun: bash download_model.sh  (one-time, ~0.4 GB, then fully offline)", file=sys.stderr)
        return 2
    assistant=Assistant(args.pdf, model)
    print(f"Loaded {len(assistant.pages)} pages, {len(assistant.chunks)} chunks. "
          f"Model: {'none (extractive)' if args.extractive else 'Qwen2.5-0.5B-Instruct Q4_K_M (local)'}")
    questions=[args.question] if args.question else iter(lambda: input("\nQuestion (blank to quit): ").strip(), "")
    for q in questions:
        r=assistant.ask(q)
        print(f"\nAnswer: {r['answer']}")
        print(f"Cited pages: {r['citations']} | best retrieval score: {r['best_score']} | {r['seconds']}s")
        for h in r["retrieved"][:2]:
            print(f"  [p.{h['page']} score={h['score']}] {h['text'][:220]}...")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
