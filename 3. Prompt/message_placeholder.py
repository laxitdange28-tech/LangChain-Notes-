from langchain_core.prompts import ChatPromptTemplate ,MessagesPlaceholder


chat_template = ChatPromptTemplate([
    ('system' , 'You are  a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_hestory'),
    ('human' , '{query}')
]
)

chat_hestory = []

with open("3. Prompt/chat_hestory.txt") as f:
    chat_hestory.extend(f.readlines())

print(chat_hestory)    

chat_hestory = []
promt = chat_template.invoke({'chat_hestory' : chat_hestory , 'query' : 'where is my refund'})
print(promt)


