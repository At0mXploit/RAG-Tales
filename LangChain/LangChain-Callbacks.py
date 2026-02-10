from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.callbacks import get_openai_callback, StdOutCallbackHandler

load_dotenv()

# Callbacks for tracking tokens and cost
model = ChatOpenAI(model="gpt-3.5-turbo-instruct")

with get_openai_callback() as cb:
    response = model.invoke("Write a short poem about AI")
    print("Response:", response.content)
    print("Tokens used:", cb.total_tokens)
    print("Estimated cost:", cb.total_cost)

# Retrieval QA with documents
text_doc = Document(page_content=open("chat_history.txt").read())
csv_doc = Document(page_content=open("students_dataset.csv").read())
all_docs = [text_doc, csv_doc]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
split_docs = splitter.split_documents(all_docs)

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = FAISS.from_documents(split_docs, embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

qa_chain = RetrievalQA.from_chain_type(llm=model, retriever=retriever)

query = "What is the capital of India?"
results = qa_chain.invoke(query)
print("QA Result:", results)

# Streaming responses
stream_model = ChatOpenAI(streaming=True, callbacks=[StdOutCallbackHandler()])
stream_response = stream_model.invoke("Write a haiku about LangChain")
print("\nFinal Streaming Response Completed")

