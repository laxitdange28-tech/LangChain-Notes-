from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from rich import print
from langchain_core.messages import SystemMessage ,HumanMessage , AIMessage

load_dotenv()

model = ChatMistralAI(model ="open-mistral-nemo")

chat_history = [
    SystemMessage(content= 'You are a helpful AI assistant')
]

while True:
    user_input = input('You: ')
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'exit':
        break
    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("AI: ",result.content)


print(chat_history)
