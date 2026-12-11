from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from rich import print
from langchain_core.runnables import RunnableParallel , RunnableBranch , RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")  

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description="The feedback provided by the user, either 'positive' or 'negative'")


parser2 = PydanticOutputParser(pydantic_object=Feedback)


prompt1 = PromptTemplate(
    template="You are a helpful assistant. Please provide feedback about the following text into positive or negative: {text} \n {format_instructions}",
    input_variables=["text"],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)   

classification_chain = prompt1 | model | parser2

prompt2 = PromptTemplate(
    template = 'write a appropriate response to this positive feedback \n : {feedback}',
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template = 'write a appropriate response to this negative feedback \n : {feedback}',    
    input_variables=["feedback"]
)


branch_chain = RunnableBranch(  
    (lambda x: x.sentiment == "positive", prompt2 | model | parser),
    (lambda x: x.sentiment == "negative", prompt3 | model | parser),
    RunnableLambda(lambda x: "Invalid sentiment value")
)

final_chain = classification_chain | branch_chain

result = final_chain.invoke({"text": "I really enjoyed using your product. It has made my life so much easier!"})
print(result)