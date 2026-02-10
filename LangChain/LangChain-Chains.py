from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()


def sentiment_branch_chain():
    model = ChatOpenAI()
    parser = StrOutputParser()

    class Feedback(BaseModel):
        sentiment: Literal["positive", "negative"] = Field(description="Give the sentiment of the feedback")

    parser2 = PydanticOutputParser(pydantic_object=Feedback)

    prompt1 = PromptTemplate(
        template="Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}",
        input_variables=["feedback"],
        partial_variables={"format_instruction": parser2.get_format_instructions()},
    )

    classifier_chain = prompt1 | model | parser2

    prompt2 = PromptTemplate(template="Write an appropriate response to this positive feedback \n {feedback}", input_variables=["feedback"])
    prompt3 = PromptTemplate(template="Write an appropriate response to this negative feedback \n {feedback}", input_variables=["feedback"])

    branch_chain = RunnableBranch(
        (lambda x: x.sentiment == "positive", prompt2 | model | parser),
        (lambda x: x.sentiment == "negative", prompt3 | model | parser),
        RunnableLambda(lambda x: "could not find sentiment"),
    )

    chain = classifier_chain | branch_chain
    print(chain.invoke({"feedback": "This is a beautiful phone"}))
    chain.get_graph().print_ascii()


def parallel_merge_chain():
    model1 = ChatOpenAI()
    model2 = ChatAnthropic(model_name="claude-3-7-sonnet-20250219")
    parser = StrOutputParser()

    prompt1 = PromptTemplate(template="Generate short and simple notes from the following text \n {text}", input_variables=["text"])
    prompt2 = PromptTemplate(template="Generate 5 short question answers from the following text \n {text}", input_variables=["text"])
    prompt3 = PromptTemplate(template="Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz -> {quiz}", input_variables=["notes", "quiz"])

    parallel_chain = RunnableParallel({
        "notes": prompt1 | model1 | parser,
        "quiz": prompt2 | model2 | parser
    })

    merge_chain = prompt3 | model1 | parser
    chain = parallel_chain | merge_chain

    text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.
The advantages of support vector machines are:
Effective in high dimensional spaces.
Uses a subset of training points in the decision function (called support vectors), so it is memory efficient.
"""
    result = chain.invoke({"text": text})
    print(result)
    chain.get_graph().print_ascii()


def report_summary_chain():
    model = ChatOpenAI()
    parser = StrOutputParser()

    prompt1 = PromptTemplate(template="Generate a detailed report on {topic}", input_variables=["topic"])
    prompt2 = PromptTemplate(template="Generate a 5 pointer summary from the following text \n {text}", input_variables=["text"])

    chain = prompt1 | model | parser | prompt2 | model | parser
    result = chain.invoke({"topic": "Unemployment in India"})
    print(result)
    chain.get_graph().print_ascii()


def simple_fact_chain():
    model = ChatOpenAI()
    parser = StrOutputParser()
    prompt = PromptTemplate(template="Generate 5 interesting facts about {topic}", input_variables=["topic"])
    chain = prompt | model | parser
    result = chain.invoke({"topic": "cricket"})
    print(result)
    chain.get_graph().print_ascii()


def main():
    pass
    # sentiment_branch_chain()
    # parallel_merge_chain()
    # report_summary_chain()
    # simple_fact_chain()


if __name__ == "__main__":
    main()

