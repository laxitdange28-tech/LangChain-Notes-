from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from rich import print

load_dotenv()


model = init_chat_model("groq:openai/gpt-oss-20b")      

prompt = PromptTemplate(
    template = 'Generate 5 interasting facts about {topic}',
    input_variables = ['topic']
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic': 'cricket'})
print(result)

chain.get_graph().print_ascii()