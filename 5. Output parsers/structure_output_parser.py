from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

schema = [
    ResponseSchema(name = "fact_1" , description = "first fact about the topic"),
    ResponseSchema(name = "fact_2" , description = "second fact about the topic"),
    ResponseSchema(name = "fact_3" , description = "third fact about the topic"),    
]

parser = StructuredOutputParser.from_response_schemas(schema)

template  = PromptTemplate(
    template = "Give me 3 facts about {topic}  \n {format_instructions}",
    input_variables = ['topic'],
    partial_variables = {'format_instructions' : parser.get_format_instructions()}
    )

chain = template | model | parser

result = chain.invoke({'topic': 'Black hole'})

print(result)