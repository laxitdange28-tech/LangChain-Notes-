from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='Books',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

docs = loader.load()

# Check data types
print(type(docs))

# Access actual content
print(docs[1].page_content)

# Access metadata
print(docs[1].metadata)