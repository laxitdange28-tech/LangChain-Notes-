from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage , HumanMessage
from dotenv import load_dotenv

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

chat_template = ChatPromptTemplate.from_messages([
    ('system' , 'You are a helpful {domain} expert'),
    ('human' , 'Explain in simple term, what is {topic}')

    # SystemMessage(content='You are a helpful {domain} expert'),  
    # HumanMessage(content='Explain in simple term, what is {topic}')
])

prompt = chat_template.invoke({'domain' : 'cricket' , 'topic' : 'pullshot'})
# result = model.invoke(prompt)
print(prompt)
# print(result.content)