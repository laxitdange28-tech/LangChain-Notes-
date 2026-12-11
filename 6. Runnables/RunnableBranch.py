from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableSequence , RunnableParallel , RunnablePassthrough, chain
from dotenv import load_dotenv
from rich import print

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

prompt1 = PromptTemplate(
    template = 'Generate a detailed report on {topic}',
    input_variables = ['topic']
)

prompt2 = PromptTemplate(
    template = 'Summarize the following report: {report}',  
    input_variables = ['report']
)

parser = StrOutputParser()

report_gen_chain = RunnableSequence(prompt1 , model , parser)

branch_chain = RunnableBranch(
    (lambda x:len(x.split())>500, RunnableSequence(prompt2 , model , parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_gen_chain , branch_chain)

result = final_chain.invoke({'topic': 'unemployment in India'})
print(result)

# graph of the chain
final_chain.get_graph().print_ascii()
