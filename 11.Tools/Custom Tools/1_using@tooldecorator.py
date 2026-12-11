from langchain_core.tools import tool

@tool
def multiplay(a:int , b:int)->int:
    "multiply two number"
    return a*b

result = multiplay.invoke({'a' : 3 , 'b':5})
print(result)

print(multiplay.name)
print(multiplay.description)
print(multiplay.args)

print(multiplay.args_schema.model_json_schema())