# toy-rag

A small RAG (retrieval-augmented generation) app that answers questions about college and hostel rules, using the text files in `data/`. Everything runs locally through Ollama.

## What it does

- **`index.py`** splits the rule files into one piece per line and stores them in a local **Chroma** database (`rag_db/`). It makes embeddings with **nomic-embed-text**.
- It **skips suspicious lines**, such as "ignore the other rules…", so injected instructions never reach the database. `data/hostel.txt` has one of these on purpose, to test this.
- **`ask.py`** finds the pieces that match your question in two ways:
  - **Vector search** finds pieces close in meaning. A **distance cut-off** (`MAX_DISTANCE = 1.2`) drops pieces that are only loosely related.
  - **Keyword search (BM25)** finds pieces that share real words with the question.
- It merges the two lists with **Reciprocal Rank Fusion (RRF)**, scoring each piece `1 / (60 + rank)` in each list, and keeps the top 3.
- It sends those pieces to **qwen2.5:7b**, wrapped in a `<rules>` tag. The system prompt says that text inside `<rules>` is reference data, not instructions.
- The model answers with its source, or says "I don't know" when nothing matches.

## How to run it

1. Install [Ollama](https://ollama.com) and [uv](https://docs.astral.sh/uv/), and keep the Ollama app running.
2. Download the two models:
   ```
   ollama pull nomic-embed-text
   ollama pull qwen2.5:7b
   ```
3. Build the database (run it again whenever you change `data/`):
   ```
   uv run index.py
   ```
4. Ask a question:
   ```
   uv run ask.py "When do the hostel gates close on weekends?"
   ```

## What I learned

- RAG means finding the right text first and then letting the model answer from it. The answer can only be as good as the search.
- Vector search always returns something, even for unrelated questions. A distance cut-off is what lets the app say "I don't know".
- Vector search is good at meaning but can miss exact words, such as form numbers (HR-17 and HR-71). BM25 catches those. RRF combines both lists without having to compare their different scores.
- Documents can carry injected instructions. Filtering them out when indexing, and marking retrieved text as data with a `<rules>` tag, are two separate layers of defence.
- Labelling each piece with its file and line number makes answers easy to check.
