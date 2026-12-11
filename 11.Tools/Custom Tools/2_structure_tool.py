from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


# Step 1: Define input schema
class MultiplyInput(BaseModel):
    a: int = Field(..., description="The first number to multiply")
    b: int = Field(..., description="The second number to multiply")


# Step 2: Create Python function
def multiply_func(a: int, b: int) -> int:
    return a * b


# Step 3: Convert function into LangChain tool
multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiply two numbers",
    args_schema=MultiplyInput
)


# Step 4: Execute tool
result = multiply_tool.invoke({"a": 3, "b": 3})


# Step 5: Print tool information
print("Result:", result)
print("Name:", multiply_tool.name)
print("Description:", multiply_tool.description)
print("Arguments:", multiply_tool.args)