from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from rich import print

load_dotenv()

model = init_chat_model("mistralai:open-mistral-nemo")

parser = StrOutputParser()

prompt = PromptTemplate(
    template = "Answer a folloeing question \n{question} from the following text - \n{text} ",
    input_variables=["question","text"]
)





url = "https://en.wikipedia.org/wiki/Artificial_intelligence#Goals"
loader = WebBaseLoader(url)

docs = loader.load()

# print(docs[0].page_content)

chain = prompt | model | parser

result = chain.invoke({"question" : "tell me gool 5 goals of ai" , "text" : docs[0].page_content})

print(result)
