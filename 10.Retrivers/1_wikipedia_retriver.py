from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(top_k_results=2,lang="en")

# Define your query
query = "the geopolitical history of india and pakistan from the perspective of a chinese"

# Get relevant Wikipedia documents
docs = retriever.invoke(query)

# print(docs)

for i ,doc in enumerate(docs):
    print(f"\n ---Result {i+1}---")
    print(f"contant:\n{doc.page_content}..")