from dotenv import load_dotenv
from langchain.document_loaders import TextLoader, CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document

load_dotenv()

# load documents
textloader = TextLoader("chat_history.txt")
textdocs = textloader.load()

csvloader = CSVLoader(file_path="students_dataset.csv", csv_args={"delimiter": ","})
csvdocs = csvloader.load()

alldocs = textdocs + csvdocs

# split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

splitdocs = splitter.split_documents(alldocs)

# create embeddings and retriever
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = FAISS.from_documents(splitdocs, embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# query retriever
query = "What is the capital of India?"
results = retriever.get_relevant_documents(query)

for i, doc in enumerate(results):
    print(f"Document {i+1}")
    print(doc.page_content)

