"""
BIS RAG Engine — FastAPI Backend
Serves the premium UI and the /api/recommend endpoint.
Run: python src/app.py
"""
import os, re, json, time, warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# ── Constants ──────────────────────────────────────────────────────────────────
INDEX_PATH  = "data/faiss_index"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K       = 8
TOP_N       = 5
IS_PATTERN  = re.compile(r'IS\s+\d+(?:\s*\(Part\s*\d+\))?\s*:\s*\d{4}', re.IGNORECASE)

KEYWORD_BOOSTS = [
    (["33 grade", "ordinary portland cement"],  "IS269"),
    (["43 grade"],                              "IS8112"),
    (["53 grade"],                              "IS12269"),
    (["slag cement", "portland slag"],          "IS455"),
    (["fly ash", "pozzolana"],                  "IS1489(PART1)"),
    (["calcined clay"],                         "IS1489(PART2)"),
    (["masonry cement"],                        "IS3466"),
    (["white portland", "white cement"],        "IS8042"),
    (["rapid hardening"],                       "IS8041"),
    (["hydrophobic"],                           "IS8043"),
    (["sulphate resisting"],                    "IS12330"),
    (["high alumina"],                          "IS6452"),
    (["supersulphated", "super sulphated"],     "IS6909"),
    (["lightweight", "light weight"],           "IS2185(PART2)"),
    (["hollow block", "solid block"],           "IS2185(PART1)"),
    (["coarse aggregate", "fine aggregate"],    "IS383"),
    (["precast concrete pipe", "water main"],   "IS458"),
    (["corrugated asbestos", "semi-corrugated"],"IS459"),
]

def normalize(code: str) -> str:
    return re.sub(r'\s+', ' ', code.strip().upper())

# ── Load pipeline at startup ───────────────────────────────────────────────────
print("[init] Loading embeddings…")
embeddings  = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
print("[init] Loading FAISS index…")
vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

print("[init] Loading Groq LLM…")
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0.0)
prompt = PromptTemplate.from_template(
    "You are a BIS (Bureau of Indian Standards) compliance expert.\n"
    "A business owner asks: {query}\n\n"
    "Based on BIS SP 21 excerpts below, list the top 3-5 applicable IS standards.\n"
    "For each, give the exact code and ONE sentence explaining why it applies.\n"
    "Output ONLY valid JSON array:\n"
    '[{{"code":"IS 269: 1989","rationale":"..."}}, ...]\n\n'
    "Excerpts:\n{context}\n\nJSON:"
)
chain = prompt | llm
print("[init] Ready! Serving on http://localhost:8000")

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="BIS Compliance Engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class QueryRequest(BaseModel):
    query: str

def retrieve_standards(query: str) -> list[str]:
    docs = vectorstore.similarity_search(query, k=TOP_K)
    q_low = query.lower()
    boosts: dict[str, float] = {}
    for kws, prefix in KEYWORD_BOOSTS:
        if any(k in q_low for k in kws):
            boosts[prefix] = 50.0

    scores: dict[str, float] = {}
    for rank, doc in enumerate(docs):
        w = 10.0 if rank == 0 else 1.0 / (1 + rank)
        for m in IS_PATTERN.findall(doc.page_content):
            key = normalize(m)
            scores[key] = scores.get(key, 0.0) + w
            pfx = re.sub(r'[^A-Z0-9()]', '', key)
            for bp, bv in boosts.items():
                if pfx.startswith(bp):
                    scores[key] = scores.get(key, 0.0) + bv
    return sorted(scores, key=lambda k: -scores[k])[:TOP_N]

@app.post("/api/recommend")
async def recommend(req: QueryRequest):
    t0 = time.time()
    query = req.query.strip()
    if not query:
        raise HTTPException(400, "Query cannot be empty")

    # Fast retrieval
    top_codes = retrieve_standards(query)

    # Get context from top 5 chunks for LLM rationale
    docs = vectorstore.similarity_search(query, k=5)
    context = "\n---\n".join(d.page_content for d in docs)

    # Generate rationales via Groq
    try:
        resp = chain.invoke({"query": query, "context": context})
        content = resp.content.strip()
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"): content = content[4:]
        recs = json.loads(content.strip())
        if not isinstance(recs, list): raise ValueError
        # Keep only real IS codes; pad with retrieved if fewer than 3
        validated = [r for r in recs if isinstance(r, dict) and "code" in r]
        seen = {r["code"].replace(" ","").upper() for r in validated}
        for code in top_codes:
            if len(validated) >= TOP_N: break
            if code.replace(" ","").upper() not in seen:
                validated.append({"code": code, "rationale": "Retrieved from BIS SP 21 via semantic similarity search."})
        recs = validated[:TOP_N]
    except Exception:
        # Fallback: return retrieved codes without LLM rationale
        recs = [{"code": c, "rationale": "Retrieved from BIS SP 21 via semantic similarity search."} for c in top_codes]

    return {
        "query": query,
        "recommendations": recs,
        "latency_seconds": round(time.time() - t0, 3)
    }

# ── Static UI ─────────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="src/static"), name="static")

@app.get("/")
def root():
    return FileResponse("src/static/index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
