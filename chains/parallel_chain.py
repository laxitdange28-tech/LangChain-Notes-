from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from rich import print
from langchain_core.runnables import RunnableParallel 

load_dotenv()

model1 = init_chat_model("groq:openai/gpt-oss-20b")  
model2 = init_chat_model("mistralai:open-mistral-nemo")  

prompt1 = PromptTemplate(
    template  = 'Generate a short and simple notes from the following text: \n {text}',
    input_variables = ['text']
)

prompt2 = PromptTemplate(
    template = 'Generate a 5 short questions and answers from the following text: \n {text}',
    input_variables = ['text']
)

prompt3 = PromptTemplate(
    template  = 'Merge the previous notes and questions into a single text: \n Notes: {notes} \n Questions: {questions}',
    input_variables = ['notes', 'questions']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({

    'notes' : prompt1 | model1 | parser,
    'questions' : prompt2 | model2 | parser

})


merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain 

# add 10 line in text variable and then run the chain

text = 'The capital of India is New Delhi. It is a bustling city with a rich history and culture. The city is known for its beautiful architecture, including the India Gate and the Red Fort. New Delhi is also home to many government buildings and embassies. The city has a diverse population and offers a variety of cuisines, shopping, and entertainment options. The city has a well-developed transportation system, including buses, metro trains, and taxis. New Delhi is also home to many educational institutions, including universities and research centers. The city hosts several cultural festivals and events throughout the year, attracting tourists from around the world. New Delhi has a vibrant nightlife scene, with numerous bars, clubs, and restaurants. The city is also known for its green spaces, including parks and gardens.'

result = chain.invoke({'text' : text})
print(result)