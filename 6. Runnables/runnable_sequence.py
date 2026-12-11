from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv
from rich import print

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

prompt1 = PromptTemplate(
    template = 'Generate a joke about {topic}',
    input_variables = ['topic']
)

prompt2 = PromptTemplate(
    template = 'Explain joke in simple language: {joke}',  
    input_variables = ['joke']
)

parser = StrOutputParser()
chain = RunnableSequence(prompt1 , model , parser , prompt2 , model , parser)
result = chain.invoke({'topic': 'programming'})
print(result)

# use parallel runnables to generate joke and explanation in parallel