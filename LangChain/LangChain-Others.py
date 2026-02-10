from dotenv import load_dotenv
from langchain_openai import OpenAI, ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.memory import ConversationBufferMemory
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.schema import Document
from langchain_core.agents import Tool, initialize_agent
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnableBranch, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field
from typing import Literal, Optional

load_dotenv()

# memory example
model_chat = ChatOpenAI()
memory = ConversationBufferMemory(memory_key="chat_history")
prompt_mem = PromptTemplate(template="You are a helpful assistant. {input}", input_variables=["input"])

user_input = "Explain polymorphism in simple terms"
response = model_chat.invoke(prompt_mem.invoke({"input": user_input}))
memory.save_context({"input": user_input}, {"output": response.content})

print("Memory contents:")
print(memory.load_memory_variables({})["chat_history"])

# tools and agents example
def calculator_tool(query: str):
    try:
        return str(eval(query))
    except Exception:
        return "Error"

tools = [Tool(name="Calculator", func=calculator_tool, description="Performs math calculations")]

agent = initialize_agent(tools, model_chat, agent_type="zero-shot-react-description", verbose=True)
print(agent.run("What is 12 * 8 + 10?"))

# prompt templates and output parsers
template = PromptTemplate(template="Summarize this text in one sentence: {text}", input_variables=["text"])
parser = StrOutputParser()
text_input = "LangChain is a framework for building applications with LLMs using composable components."
summary = parser.parse(template.invoke({"text": text_input}))
print("Summary:", summary)

# structured output example
class Review(BaseModel):
    key_themes: list[str] = Field(description="Key themes in the review")
    summary: str = Field(description="Brief summary")
    sentiment: Literal["pos", "neg"] = Field(description="Sentiment of the review")
    pros: Optional[list[str]] = Field(default=None, description="Pros list")
    cons: Optional[list[str]] = Field(default=None, description="Cons list")
    name: Optional[str] = Field(default=None, description="Reviewer name")

structured_model = model_chat.with_structured_output(Review)
review_text = """
I loved the Samsung Galaxy S24 Ultra. The battery lasts all day, the camera is amazing and the display is vibrant.
However, it is heavy and expensive. Pros: Great battery, stunning camera. Cons: Heavy, costly. Review by Nitish.
"""
result = structured_model.invoke(review_text)
print(result)

# document loaders, splitters, retrievers
textloader = Document(page_content=open("chat_history.txt").read())
csvloader = Document(page_content=open("students_dataset.csv").read())
alldocs = [textloader, csvloader]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
splitdocs = splitter.split_documents(alldocs)

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = FAISS.from_documents(splitdocs, embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

query = "What is the capital of India?"
results = retriever.get_relevant_documents(query)
for i, doc in enumerate(results):
    print(f"Document {i+1}")
    print(doc.page_content)

# runnable example
prompt1 = PromptTemplate(template="Write a joke about {topic}", input_variables=["topic"])
prompt2 = PromptTemplate(template="Explain the following joke - {text}", input_variables=["text"])
joke_chain = RunnableSequence(prompt1, model_chat, parser)
parallel_chain = RunnableParallel({"joke": RunnablePassthrough(), "explanation": RunnableSequence(prompt2, model_chat, parser)})
final_chain = RunnableSequence(joke_chain, parallel_chain)
print(final_chain.invoke({"topic": "AI"}))

