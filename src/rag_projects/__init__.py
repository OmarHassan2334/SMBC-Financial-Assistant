import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

# Primary model, plus a backup if Google returns 503 "high demand".
# If "gemini-2.5-flash" errors as a model name, swap in any Gemini model you can use.
# thinking_level / thinking_budget turn down "thinking" for faster first tokens.
# If either errors on your langchain-google-genai version, delete that line.
primary_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    max_retries=3,
    max_output_tokens=600,
    thinking_level="low",
)
backup_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_retries=3,
    max_output_tokens=600,
    thinking_budget=0,
)
llm = primary_llm.with_fallbacks([backup_llm])

PERSIST_PATH = "./qdrant_db"
COLLECTION_NAME = "financial-docs"
RUN_TAKEAWAYS = "--takeaways" in sys.argv  # off by default, keeps startup fast
SHOW_TIMING = "--timing" in sys.argv  # run with --timing to see where the wait is


def build_vectorstore():
    client = QdrantClient(path=PERSIST_PATH)

    try:
        client.get_collection(collection_name=COLLECTION_NAME)
        print("Loaded existing Qdrant database.")
        return QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )
    except Exception:
        pass

    financial_pdfs = [
        "src/2608_ird_e26.pdf",
        "src/SR2602.pdf",
        "src/SMBC_capital.pdf",
        "src/SMBC_nikko.pdf",
    ]

    docs = []
    for path in financial_pdfs:
        docs.extend(PyMuPDFLoader(path).load())

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=850,
        chunk_overlap=215,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(docs)

    client.close()
    batch_size = 80
    vectorstore = QdrantVectorStore.from_documents(
        documents=chunks[:batch_size],
        embedding=embeddings,
        path=PERSIST_PATH,
        collection_name=COLLECTION_NAME,
    )
    print(f"Indexed {min(batch_size, len(chunks))}/{len(chunks)} chunks...")

    for i in range(batch_size, len(chunks), batch_size):
        time.sleep(65)  # stay under the embedding rate limit
        vectorstore.add_documents(chunks[i : i + batch_size])
        print(f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

    print(f"Created new Qdrant database with {len(chunks)} chunks.")
    return vectorstore


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def stream_answer(chain, question):
    start = time.time()
    first = True
    print("\nAnalyst: ", end="", flush=True)
    try:
        for chunk in chain.stream(question):
            if first and SHOW_TIMING:
                print(f"[first token {time.time() - start:.1f}s] ", end="")
            first = False
            print(chunk, end="", flush=True)
    except Exception:
        print("The model is busy right now. Try that question again in a moment.", end="")
    print()
    if SHOW_TIMING:
        print(f"[total {time.time() - start:.1f}s]")


def main():
    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    prompt = ChatPromptTemplate.from_template(
        """You are a financial and regulatory document analyst. Answer the question using only the provided context.
If the answer is partly contained, then provide the best possible answer based on context.
If the answer is not in the context, say "I don't have enough information in the provided documents to answer that."
Keep numbers, dates, and entity names exact.
Be concise. Use short bullet points. Max 150 words.

Context:
{context}

Question:
{question}

Answer:"""
    )

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    if RUN_TAKEAWAYS:
        stream_answer(rag_chain, "What are the key takeaways from these documents?")

    print("\n--- Financial & Regulatory Analyst is ready (type 'exit' or 'quit' to stop) ---")
    while True:
        query = input("\nYou: ").strip()
        if not query:
            continue
        if query.lower() in ["exit", "quit"]:
            break
        stream_answer(rag_chain, query)


if __name__ == "__main__":
    main()