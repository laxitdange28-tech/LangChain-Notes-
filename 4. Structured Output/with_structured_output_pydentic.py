from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from typing import Annotated , Optional , Literal
from pydantic import BaseModel , Field 


load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b")

# Schema 

class Review(BaseModel):
    key_them : list[str] = Field(description= 'Write down of all the key themes in the review in a list')
    Summary : list[str] = Field(description='A brif summery of review')
    sentiment : Literal["Pos"  , "nes"] =  Field(description='Return sentiment of review positive , negative , neutral')
    pros  : Optional[list[str]] = Field(description="Write down all pros in the list")
    cons : Optional[list[str]]  = Field(description= "Write down all cons in the list")

structured_model = model.with_structured_output(Review) 

result = structured_model.invoke("""I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful

Cons:
Bulky and heavy—not great for one-handed use
Bloatware still exists in One UI
Expensive compared to competitors
Think""")

print(result)

# print(result['Summary'])
# print(result['sentiment'])


