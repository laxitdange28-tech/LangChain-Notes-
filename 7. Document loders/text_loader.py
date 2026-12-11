from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from rich import print

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

parser = StrOutputParser()

prompt = PromptTemplate(
    template = "Generate a summary of the following text: {text} ",
    input_variables=["text"]
)

loader = TextLoader("7. Document loders/cricket.txt" , encoding="utf-8")

docs = loader.load()



# Check data types
print(type(docs))
print(type(docs[0]))

# Access actual content
print(docs[0].page_content)

# Access metadata
print(docs[0].metadata)

# Count total documents
print(len(docs))

chain = prompt | model | parser

result = chain.invoke({"text": docs[0].page_content})
print(result)