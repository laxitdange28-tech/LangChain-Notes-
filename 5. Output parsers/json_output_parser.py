from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

parser = JsonOutputParser()

template  = PromptTemplate(
    template = "Give me the name , age and city of a fictional person \n {format_instructions}",
    input_variables = [],
    partial_variables = {'format_instructions' : parser.get_format_instructions()}
)

# whitout chain
# prompt  = template.format()

# # print(prompt)  # Return a JSON object.

# result = model.invoke(prompt)
# parsed_result = parser.parse(result.content)

# whit chain
chain = template | model | parser

result = chain.invoke({})

print(result)