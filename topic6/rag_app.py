# rag_app.py - the BrightCart RAG application from Topic 5, packaged as one function.
# Topic 6 labs import it:   from rag_app import ask
#
#   result = ask("Can I get a refund 20 days after delivery?")
#   result["answer"]     the text written by the model
#   result["contexts"]   the text of the retrieved articles (a list of strings)
#   result["sources"]    the article IDs of the retrieved articles
#
# The first run downloads the embedding model (about 90 MB).

import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

# ---- Config: change these values in one place ----
BASE_URL = "http://192.168.51.100:8000/v1"
API_KEY = "not-needed"
MODEL = "openai/gpt-oss-120b"
TEMPERATURE = 0.2
MAX_TOKENS = 3000   # the model thinks before it answers, so do not make this small
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
KB_FILE = "support_kb.txt"
TOP_K = 3           # how many articles the retriever returns


def load_documents(path=KB_FILE):
    with open(path, encoding="utf-8") as file:
        text = file.read()
    articles = [a.strip() for a in re.split(r"\n(?=\[KB-)", text)
                if a.strip().startswith("[KB-")]
    docs = []
    for article in articles:
        id_match = re.search(r"\[(KB-\d+)\]", article)
        cat_match = re.search(r"Category:\s*(\w+)", article)
        docs.append(Document(
            page_content=article,
            metadata={
                "source": path,
                "article_id": id_match.group(1) if id_match else "UNKNOWN",
                "category": cat_match.group(1) if cat_match else "uncategorised",
            },
        ))
    return docs


# ---- Setup: runs once, when the file is imported ----
documents = load_documents()
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
store = Chroma.from_documents(documents, embeddings, collection_name="topic6_kb")

model = ChatOpenAI(
    model=MODEL,
    base_url=BASE_URL,
    api_key=API_KEY,
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS,
)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a BrightCart customer support assistant. "
     "Answer using only the context. Do not invent company policies. "
     "If the context does not contain the answer, say that you do not "
     "have enough information and recommend escalation to a human agent. "
     "Mention the article ID you used."),
    ("human",
     "Context:\n{context}\n\nCustomer question:\n{question}"),
])
answer_chain = prompt | model | StrOutputParser()


def ask(question, k=TOP_K):
    """Retrieve k articles, ask the model, and return everything."""
    found = store.as_retriever(search_kwargs={"k": k}).invoke(question)
    contexts = [doc.page_content for doc in found]
    sources = [doc.metadata["article_id"] for doc in found]
    answer = answer_chain.invoke({"context": "\n\n".join(contexts),
                                  "question": question})
    return {"answer": answer, "contexts": contexts, "sources": sources}
