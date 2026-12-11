from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize Hugging Face Endpoint
llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

# Convert LLM into Chat Model
model = ChatHuggingFace(llm=llm)

# Invoke Model
response = model.invoke("What is the capital of India?")

# Print Response
print(response.content)