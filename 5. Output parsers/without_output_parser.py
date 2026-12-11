from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate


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

prompt1 = template1.invoke({'topic': 'Black hole'})

result1 = model.invoke(prompt1)


prompt2 = template2.invoke({'text': result1.content})
result2 = model.invoke(prompt2)

print(result2.content)