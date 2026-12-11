from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from rich import print
from pydantic import BaseModel, Field


load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")


class Person(BaseModel):
    name: str = Field(description="The person's name")
    age: int = Field(gt=18, description="The person's age")
    city: str = Field(description="The city where the person lives")


parser = PydanticOutputParser(pydantic_object=Person)

template  = PromptTemplate(
    template  = "generate the name , age, and city of a fictional {place} \n {format_instructions}",
    input_variables = ['place'],
    partial_variables = {'format_instructions' : parser.get_format_instructions()}
)

# prompt  = template.invoke({'place' :'indian'})

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)
# print(final_result)

chain = template | model | parser

result = chain.invoke({'place': 'indian'})  

print(result)