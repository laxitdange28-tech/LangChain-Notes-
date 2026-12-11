from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma

load_dotenv()

# Step 1: Create documents
documents = [
    Document(page_content="Virat Kohli is a great batsman."),
    Document(page_content="Virat Kohli is known for aggressive batting."),
    Document(page_content="Virat Kohli has excellent batting records."),
    Document(page_content="Rohit Sharma is a successful captain."),
    Document(page_content="MS Dhoni is known for his leadership."),
    Document(page_content="Jasprit Bumrah is an excellent fast bowler.")
]

# Step 2: Initialize embedding model
embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

vector_store = Chroma.from_documents(
    documents= documents,
    embedding= embedding_model,
    collection_name= "ipl_Players"
)

# Step 4 : create mmr Retriver 

retriever = vector_store.as_retriever(
    search_type = "mmr",
    search_kwargs = {
    "k" : 3,
    "fetch_k" : 10,
    "lambda_mult" : 0.5    
    }
)

# Step 5: User query
query = "Tell me about IPL players"

# Step 6: Retrieve documents
results = retriever.invoke(query)

# Step 7: Print results
for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)