from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

model  = init_chat_model("groq:openai/gpt-oss-20b")

# 1ST Prompt Template -> Detailed Report
template1 = PromptTemplate(
    template =  'write a detailed report on {topic}',
    input_variables = ['topic']
)

# 2ND Prompt Template -> SUMMARY
template2 = PromptTemplate(
    template = 'write a 5 line summary on the following text . /n {text}',
    input_variables = ['text']
)

parser = StrOutputParser()

chain  = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic': 'Black hole'})

print(result)

