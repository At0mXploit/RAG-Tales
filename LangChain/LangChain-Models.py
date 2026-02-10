from dotenv import load_dotenv
import os
from sklearn.metrics.pairwise import cosine_similarity

from langchain_openai import OpenAI, ChatOpenAI, OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEndpoint,
    HuggingFacePipeline,
    HuggingFaceEmbeddings,
)

load_dotenv()


def basic_llm():
    llm = OpenAI(model="gpt-3.5-turbo-instruct")
    print(llm.invoke("What is the capital of India"))


def chat_openai():
    model = ChatOpenAI(model="gpt-4", temperature=1.5, max_completion_tokens=10)
    print(model.invoke("Write a 5 line poem on cricket").content)


def chat_anthropic():
    model = ChatAnthropic(model="claude-3-5-sonnet-20241022")
    print(model.invoke("What is the capital of India").content)


def chat_google():
    model = ChatGoogleGenerativeAI(model="gemini-1.5-pro")
    print(model.invoke("What is the capital of India").content)


def chat_hf_api():
    llm = HuggingFaceEndpoint(
        repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
    )
    model = ChatHuggingFace(llm=llm)
    print(model.invoke("What is the capital of India").content)


def chat_hf_local():
    os.environ["HF_HOME"] = "D:/huggingface_cache"

    llm = HuggingFacePipeline.from_model_id(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
        pipeline_kwargs={"temperature": 0.5, "max_new_tokens": 100},
    )

    model = ChatHuggingFace(llm=llm)
    print(model.invoke("What is the capital of India").content)


def embedding_query():
    emb = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=32)
    print(emb.embed_query("Delhi is the capital of India"))


def embedding_docs():
    emb = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=32)

    docs = [
        "Delhi is the capital of India",
        "Kolkata is the capital of West Bengal",
        "Paris is the capital of France",
    ]

    print(emb.embed_documents(docs))


def embedding_hf_local():
    emb = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    docs = [
        "Delhi is the capital of India",
        "Kolkata is the capital of West Bengal",
        "Paris is the capital of France",
    ]

    print(emb.embed_documents(docs))


def doc_similarity():
    emb = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=300)

    docs = [
        "Virat Kohli is an Indian cricketer known for aggressive batting.",
        "MS Dhoni is famous for calm captaincy and finishing.",
        "Sachin Tendulkar holds many batting records.",
        "Rohit Sharma is known for double centuries.",
        "Jasprit Bumrah is known for yorkers and bowling action.",
    ]

    query = "tell me about bumrah"

    d_emb = emb.embed_documents(docs)
    q_emb = emb.embed_query(query)

    scores = cosine_similarity([q_emb], d_emb)[0]
    idx, score = sorted(enumerate(scores), key=lambda x: x[1])[-1]

    print(query)
    print(docs[idx])
    print(score)


def main():
    pass
    # basic_llm()
    # chat_openai()
    # chat_anthropic()
    # chat_google()
    # chat_hf_api()
    # chat_hf_local()
    # embedding_query()
    # embedding_docs()
    # embedding_hf_local()
    # doc_similarity()


if __name__ == "__main__":
    main()

