from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage , HumanMessage , AIMessage
from dotenv import load_dotenv
from rich import print

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

message = [
    SystemMessage(content='You anr a helpful assistant'),
    HumanMessage(content='What is Langchain')
    
]

result = model.invoke(message)

message.append(AIMessage(result.content))

print(message)