from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("7. Document loders/dl-curriculum.pdf")

loaded_docs = loader.load()

# Check data types
print(type(loaded_docs))

# Access actual content
print(loaded_docs[0].page_content)

# Access metadata
print(loaded_docs[0].metadata)

# len of loaded_docs
print(len(loaded_docs))