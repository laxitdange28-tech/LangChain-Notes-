from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

parser = JsonOutputParser()

# diabvantage  : schema enforce

template  = PromptTemplate(
    template = "Give me 5 facts about {topic}  \n {format_instructions}",
    input_variables = ['topic'],
    partial_variables = {'format_instructions' : parser.get_format_instructions()}
)

# whitout chain
chain = template | model | parser

result = chain.invoke({'topic': 'Black hole'})

print(result)