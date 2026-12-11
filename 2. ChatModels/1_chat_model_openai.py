from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model="gpt-5.6-terra",
    temperature=0.9
)

response = llm.invoke("What is the capital of India?")

print(response.content)