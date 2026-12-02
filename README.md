# SMBC Financial & Regulatory Assistant

A RAG (retrieval-augmented generation) assistant that answers plain-English questions over real banking and regulatory documents. It answers **only** from the source documents and says so when the answer isn't there.

**Documents indexed:**
- SMBC Group Integrated Report 2026
- SMBC Nikko Securities material
- SMBC Capital Markets material
- Federal Reserve SR Letter 26-2, *Supervisory Guidance on Model Risk Management* (April 17, 2026)

## How it works

```mermaid
flowchart LR
    A[PDFs] --> B[PyMuPDF loader]
    B --> C[Chunking<br/>850 chars, 215 overlap]
    C --> D[Gemini embeddings]
    D --> E[(Qdrant<br/>local vector DB)]
    Q[User question] --> R[Retriever<br/>top-k similarity]
    E --> R
    R --> P[Grounded prompt]
    P --> L[Gemini Flash]
    L --> O[Streamed answer]
```

- **Ingestion:** PDFs are split into overlapping chunks so context isn't cut mid-sentence, embedded with Gemini, and stored in a persistent local Qdrant collection. Embeddings are batched to stay under API rate limits. Later runs skip ingestion and load the saved collection.
- **Retrieval:** each question pulls the most relevant chunks by vector similarity.
- **Generation:** a strict prompt tells the model to answer only from the retrieved context, keep numbers, dates, and names exact, and refuse when the answer isn't in the documents. Temperature is 0.
- **Reliability:** answers stream as they're generated, retries plus a fallback model handle API overload, and errors don't crash the session.

## Sample output

These are real responses from the assistant.

**Factual lookup from the Fed guidance**

> **You:** According to SR 26-2, what is a model and what are the main risks of using one?
>
> **Analyst:**
> **What is a model:**
> - A "model" refers to a complex quantitative method, system, or approach that applies statistical, economic, or financial theories to process input data into quantitative estimates.
> - Models are simplified representations of real-world relationships among observed characteristics, values, and events, based on assumptions used to estimate values and predict events.
> - *(The term excludes simple arithmetic calculations, such as those in spreadsheets, and deterministic rule-based processes without underlying statistical, economic, or financial theories.)*
>
> **Main risks of using a model:**
> - "Model risk" refers to the potential for adverse financial consequences associated with models, resulting from decisions made based on model output.
> - Key risks include financial loss, errors in financial statements and reporting, flawed financial and risk management decisions, and risks from model limitations, errors, or misuse.

**Cross-document question** *(trimmed)*

> **You:** How does SMBC describe its use of AI and digital technology, and what would SR 26-2 expect from a bank managing those models?
>
> **Analyst:**
> **SMBC's use of AI**
> - Established a ¥50 billion investment framework in October 2024 to accelerate AI business development, approving about 70 projects by FY2025.
> - Internal generative AI tool "SMBC-GAI" is used by about 90% of employees.
> - Developed "CFO Agent," a generative AI tool for financial analysis that ensures governance and reliability via output controls and processing history traceability.
>
> **SR 26-2 expectations**
> - The retrieved context includes the introduction of SR Letter 26-2 but cuts off before the specific supervisory expectations, so I don't have enough information to state them.

Note the last line: when retrieval comes up short, it says so instead of filling the gap.

**Out-of-scope questions (no hallucination)**

> **You:** What was SMBC's stock price at the close of trading yesterday?
>
> **Analyst:** I don't have enough information in the provided documents to answer that.

> **You:** What is considered a dangerous model?
>
> **Analyst:** I don't have enough information in the provided documents to answer that.

## Tech stack

Python, LangChain, Google Gemini (embeddings + Flash), Qdrant, PyMuPDF, uv

## Run it locally

1. Clone the repo and install dependencies:
   ```
   uv sync
   ```
2. Create a `.env` file in `src/rag_projects/` with your Gemini API key:
   ```
   GOOGLE_API_KEY=your_key_here
   ```
3. Download the source PDFs and place them in `src/` as `2608_ird_e26.pdf`, `SR2602.pdf`, `SMBC_capital.pdf`, and `SMBC_nikko.pdf`. (PDFs aren't included in the repo.)
4. Run:
   ```
   uv run python src/rag_projects/__init__.py
   ```
   The first run builds the vector database. Later runs load it instantly.

Optional flags: `--timing` shows response latency, `--takeaways` prints a summary of all documents on startup.

## Next steps

- Page-level source citations under each answer
- Retrieval evaluation (precision on a labeled question set)
- Metadata filtering by document for better cross-document answers
- Web UI
