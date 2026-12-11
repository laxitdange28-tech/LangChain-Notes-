from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings

from langchain_core.documents import Document
# from langchain_core.prompts import ChatPromptTemplate

from langchain.chat_models import init_chat_model
from langchain_classic.retrievers import MultiQueryRetriever

load_dotenv()

# Step 1: Create documents
documents = [
    Document(page_content="Machine Learning is a subset of Artificial Intelligence."),
    Document(page_content="Machine Learning algorithms learn patterns from data."),
    Document(page_content="Machine Learning is used in recommendation systems."),
    Document(page_content="Supervised learning uses labelled training data."),
    Document(page_content="Unsupervised learning discovers hidden patterns.")
]

# Step 2: Initialize embedding model
embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

# Step 3: Create Chroma vector store
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="ml_collection"
)

# Step 4: Create normal retriever
base_retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)

# Step 5: Initialize LLM
llm = init_chat_model(
    "openai/gpt-oss-20b",
    model_provider="groq"
)

# Step 6: Create Multi Query Retriever
retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm
)

# Step 7: User query
query = "What is Machine Learning?"

# Step 8: Retrieve documents
results = retriever.invoke(query)

# Step 9: Print results
for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)