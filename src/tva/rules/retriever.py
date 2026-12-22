"""RAG over the traffic-law knowledge base in data/rules/*.md.

Each markdown rule file is chunked by section, embedded once with a
sentence-transformer, and retrieved by cosine similarity. Falls back to keyword
matching if the embedding model isn't available.
"""

from pathlib import Path

RULES_DIR = Path("data/rules")


def _chunk(text, code):
    lines = text.splitlines()
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), code)
    out, head, cur = [], title, []
    for l in lines:
        if l.startswith("## "):
            if cur:
                out.append((head, "\n".join(cur).strip()))
            head, cur = l[3:].strip(), []
        else:
            cur.append(l)
    if cur:
        out.append((head, "\n".join(cur).strip()))
    return [{"violation": code, "section": h,
             "text": f"{title} - {h}\n{body}"} for h, body in out if body]


def load_docs(rules_dir=RULES_DIR):
    docs = []
    for f in sorted(Path(rules_dir).glob("*.md")):
        docs += _chunk(f.read_text(encoding="utf-8"), f.stem.upper())
    return docs


class RuleStore:
    def __init__(self, rules_dir=RULES_DIR, model="all-MiniLM-L6-v2"):
        self.rules_dir = rules_dir
        self.model_name = model
        self.docs = load_docs(rules_dir)
        self._model = None
        self._emb = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._emb = self._model.encode([d["text"] for d in self.docs],
                                           normalize_embeddings=True)
        return self._model

    def query(self, text, k=2):
        try:
            self._load()
            q = self._model.encode([text], normalize_embeddings=True)[0]
            sims = self._emb @ q
            order = sims.argsort()[::-1][:k]
            return [(self.docs[i]["text"], float(sims[i])) for i in order]
        except Exception:
            return self._keyword(text, k)

    def _keyword(self, text, k):
        t = text.upper().replace(" ", "_")
        hits = [d["text"] for d in self.docs if d["violation"] in t]
        return [(h, 1.0) for h in hits[:k]] or (
            [(self.docs[0]["text"], 0.0)] if self.docs else [])
