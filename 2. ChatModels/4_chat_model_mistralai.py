from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from rich import print

load_dotenv()

model = init_chat_model("mistralai:open-mistral-nemo")

recponse = model.invoke("What is the capital of India?")

print(recponse.content)