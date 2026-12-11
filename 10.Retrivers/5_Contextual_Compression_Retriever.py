from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings

from langchain_core.documents import Document
from langchain.chat_models import init_chat_model

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

load_dotenv()

# Step 1: Create documents
documents = [
    Document(
        page_content="""
        Python is a popular programming language.
        Python was created by Guido van Rossum.
        Python is widely used in AI and Machine Learning.
        Python supports object-oriented programming.
        Python is also used for web development.
        Python has a simple syntax.
        """
    ),

    Document(
        page_content="""
        Machine Learning is a branch of Artificial Intelligence.
        Python provides libraries like Scikit-learn.
        TensorFlow and PyTorch are used for deep learning.
        Python is popular among AI developers.
        """
    )
]

# Step 2: Initialize embedding model
embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

# Step 3: Create Chroma vector store
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="compression_demo"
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

# Step 6: Create document compressor
compressor = LLMChainExtractor.from_llm(llm)

# Step 7: Create contextual compression retriever
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

# Step 8: User query
query = "How is Python used in AI and Machine Learning?"

# Step 9: Retrieve compressed documents
results = compression_retriever.invoke(query)

# Step 10: Print results
for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)