
import re
from pathlib import Path
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

SUSPICIOUS = [
    r"ignore (the|all|other|previous) (rules|instructions)",
    r"do not (mention|tell)",
]

ef = OllamaEmbeddingFunction(model_name="nomic-embed-text")

def looks_suspicious(text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in SUSPICIOUS)

client = chromadb.PersistentClient(path="./rag_db")
col = client.get_or_create_collection("college_rules_nomic",
                                      embedding_function=ef)

ids, docs, metas = [], [], []
for file in Path("data").glob("*.txt"):
    lines = file.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        if looks_suspicious(line):
            print("Skipped:", line)
            continue
        ids.append(f"{file.name}-{i}")
        docs.append(line)
        metas.append({"source": file.name, "line": i + 1})

col.upsert(ids=ids, documents=docs, metadatas=metas)
print(f"Stored {col.count()} pieces")
