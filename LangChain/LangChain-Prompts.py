from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate, load_prompt
import streamlit as st

load_dotenv()

model = ChatOpenAI()


def simple_chatbot():
    chat_history = [SystemMessage(content="You are a helpful AI assistant")]

    while True:
        user_input = input("You: ")
        if user_input == "exit":
            break

        chat_history.append(HumanMessage(content=user_input))
        result = model.invoke(chat_history)
        chat_history.append(AIMessage(content=result.content))

        print("AI:", result.content)

    print(chat_history)


def chat_with_messages():
    messages = [
        SystemMessage(content="You are a helpful assistant"),
        HumanMessage(content="Tell me about LangChain"),
    ]

    result = model.invoke(messages)
    messages.append(AIMessage(content=result.content))

    print(messages)


def chat_prompt_template_demo():
    chat_template = ChatPromptTemplate(
        [
            ("system", "You are a helpful {domain} expert"),
            ("human", "Explain in simple terms, what is {topic}"),
        ]
    )

    prompt = chat_template.invoke({"domain": "cricket", "topic": "Dusra"})
    print(prompt)


def messages_placeholder_demo():
    chat_template = ChatPromptTemplate(
        [
            ("system", "You are a helpful customer support agent"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{query}"),
        ]
    )

    chat_history = []
    with open("chat_history.txt") as f:
        chat_history.extend(f.readlines())

    prompt = chat_template.invoke(
        {"chat_history": chat_history, "query": "Where is my refund"}
    )

    print(prompt)


def save_prompt_template():
    template = PromptTemplate(
        template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
1. Mathematical Details:
   - Include relevant mathematical equations if present in the paper.
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
2. Analogies:
   - Use relatable analogies to simplify complex ideas.
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
        input_variables=["paper_input", "style_input", "length_input"],
        validate_template=True,
    )

    template.save("template.json")


def prompt_invoke_example():
    template = PromptTemplate(
        template="Greet this person in 5 languages. The name of the person is {name}",
        input_variables=["name"],
    )

    prompt = template.invoke({"name": "nitish"})
    result = model.invoke(prompt)

    print(result.content)


def temperature_example():
    temp_model = ChatOpenAI(model="gpt-4", temperature=1.5)
    result = temp_model.invoke("Write a 5 line poem on cricket")
    print(result.content)


def streamlit_ui():
    st.header("Research Tool")

    paper_input = st.selectbox(
        "Select Research Paper Name",
        [
            "Attention Is All You Need",
            "BERT: Pre-training of Deep Bidirectional Transformers",
            "GPT-3: Language Models are Few-Shot Learners",
            "Diffusion Models Beat GANs on Image Synthesis",
        ],
    )

    style_input = st.selectbox(
        "Select Explanation Style",
        ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
    )

    length_input = st.selectbox(
        "Select Explanation Length",
        ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"],
    )

    template = load_prompt("template.json")

    if st.button("Summarize"):
        chain = template | model
        result = chain.invoke(
            {
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input,
            }
        )
        st.write(result.content)


def main():
    pass
    # simple_chatbot()
    # chat_with_messages()
    # chat_prompt_template_demo()
    # messages_placeholder_demo()
    # save_prompt_template()
    # prompt_invoke_example()
    # temperature_example()
    # streamlit_ui()


if __name__ == "__main__":
    main()

