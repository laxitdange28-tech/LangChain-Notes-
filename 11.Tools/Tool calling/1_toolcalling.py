from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage 
import requests
from dotenv import load_dotenv
from rich  import print
load_dotenv()

@tool
def multiply(a:int , b:int)-> int:
    "Given 2 number a nd b this tool returns their product"
    return a*b

# print(multiply.invoke({'a' :8000 , 'b':9000 }))

# tool binding
llm = init_chat_model("groq:openai/gpt-oss-20b")

# print(llm.invoke('hi'))

llm_with_tools = llm.bind_tools([multiply])

# print(llm_with_tools.invoke("hi how are you"))

qurey = HumanMessage('can you multiply 3 whit 1000')
message = [qurey]

result = llm_with_tools.invoke(message)
# print(result.tool_calls)
message.append(result)

# print(message)

tool_result = multiply.invoke(result.tool_calls[0])
# print(tool_result)
message.append(tool_result)

print(llm_with_tools.invoke(message).content)

