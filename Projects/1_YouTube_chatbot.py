from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from rich import print
from dotenv import load_dotenv

load_dotenv()


# video_id = "Gfr50f6ZBvo" # only the ID, not full URL
video_id = "X0btK9X0Xnk"
ytt_api = YouTubeTranscriptApi()

try:
    # If you don’t care which language, this returns the “best” one
    transcript_list = ytt_api.fetch(video_id, languages=["hi"])

    # Flatten it to plain text
    transcript = " ".join(chunk.text for chunk in transcript_list)
    # print(transcript)

except TranscriptsDisabled:
    print("No captions available for this video.")



splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200)
chunks = splitter.create_documents([transcript])

# print(len(chunks))

embedding = MistralAIEmbeddings(model="mistral-embed")
vector_store = FAISS.from_documents(chunks,embedding)

# print(vector_store.index_to_docstore_id)

retriver = vector_store.as_retriever(search_type = "similarity" , search_kwargs={'k':4})
# print(retriver)

# print(retriver.invoke('What is deepmind'))

llm = init_chat_model("groq:openai/gpt-oss-20b")

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)





from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


parallel_chain = RunnableParallel({
    'context'  : retriver | RunnableLambda(format_docs),
    'question' : RunnablePassthrough()
})

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser


print(main_chain.invoke('Can you summarize the video'))

