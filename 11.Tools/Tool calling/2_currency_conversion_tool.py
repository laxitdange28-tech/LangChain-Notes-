from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_core.tools import tool , InjectedToolArg
from langchain_core.messages import HumanMessage
import requests
from typing import Annotated 
from rich import print

load_dotenv()

@tool
def get_conversion_facto(base_currency  : str , target_curancy):
    """
    This function fetches the currency conversion factor between a given base currency and a target currency
    """

    url = URL = f"https://v6.exchangerate-api.com/v6/696ee0d77ff4fab6b4dee618/pair/{base_currency}/{target_curancy}"
    responce = requests.get(url)
    return responce.json()

@tool
def convert(base_currency_value :int , conversion_rate: Annotated[float, InjectedToolArg]) ->float:
    """
    given a currency conversion rate this function calculates the target currency value from a given base currency value
    """

    return base_currency_value * conversion_rate


# print(convert.args)

# print(get_conversion_facto.invoke({'base_currency':'USD','target_curancy':'INR'}))

# print(convert.invoke({'base_currency_value':10, 'conversion_rate':92.83}))


llm = init_chat_model("groq:openai/gpt-oss-20b")

llm_with_tools = llm.bind_tools([get_conversion_facto,convert])

message = [HumanMessage("convert 10 USD into INR")]

# print(message)

ai_message = llm_with_tools.invoke(message)
message.append(ai_message)

# print(ai_message)

import json

for tool_call in ai_message.tool_calls:
  # execute the 1st tool and get the value of conversion rate
  if tool_call['name'] == 'get_conversion_facto':
    tool_message1 = get_conversion_facto.invoke(tool_call)
    # fetch this conversion rate
    conversion_rate = json.loads(tool_message1.content)['conversion_rate']
    # append this tool message to messages list
    message.append(tool_message1)
  # execute the 2nd tool using the conversion rate from tool 1
  if tool_call['name'] == 'convert':
    # fetch the current arg
    tool_call['args']['conversion_rate'] = conversion_rate
    tool_message2 = convert.invoke(tool_call)
    message.append(tool_message2)

print(llm_with_tools.invoke(message).content)    