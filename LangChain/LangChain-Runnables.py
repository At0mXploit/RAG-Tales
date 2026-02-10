from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain.schema.runnable import (
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch,
    RunnableLambda
)
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

# Runnables are composable chains that can run sequentially, in parallel, branch based on conditions, or pass data through

def branch_example():
    model = ChatOpenAI()
    parser = StrOutputParser()

    class Feedback(BaseModel):
        sentiment: Literal["positive", "negative"] = Field(description="Sentiment of feedback")

    parser2 = PydanticOutputParser(pydantic_object=Feedback)

    prompt_classify = PromptTemplate(
        template="Classify sentiment of feedback \n {feedback} \n {format_instruction}",
        input_variables=["feedback"],
        partial_variables={"format_instruction": parser2.get_format_instructions()}
    )

    classifier = prompt_classify | model | parser2

    prompt_pos = PromptTemplate(template="Respond to positive feedback \n {feedback}", input_variables=["feedback"])
    prompt_neg = PromptTemplate(template="Respond to negative feedback \n {feedback}", input_variables=["feedback"])

    branch_chain = RunnableBranch(
        (lambda x: x.sentiment == "positive", prompt_pos | model | parser),
        (lambda x: x.sentiment == "negative", prompt_neg | model | parser),
        RunnableLambda(lambda x: "Could not detect sentiment")
    )

    chain = classifier | branch_chain
    print(chain.invoke({"feedback": "This is a beautiful phone"}))
    chain.get_graph().print_ascii()


def parallel_merge_example():
    model1 = ChatOpenAI()
    model2 = ChatAnthropic(model_name="claude-3-7-sonnet-20250219")
    parser = StrOutputParser()

    prompt_notes = PromptTemplate(template="Generate notes from: {text}", input_variables=["text"])
    prompt_quiz = PromptTemplate(template="Generate Q&A from: {text}", input_variables=["text"])
    prompt_merge = PromptTemplate(template="Merge notes -> {notes} and quiz -> {quiz}", input_variables=["notes", "quiz"])

    parallel_chain = RunnableParallel({
        "notes": prompt_notes | model1 | parser,
        "quiz": prompt_quiz | model2 | parser
    })

    merge_chain = prompt_merge | model1 | parser
    chain = parallel_chain | merge_chain

    text = """
Support vector machines (SVMs) are supervised learning methods for classification and regression.
Advantages include effectiveness in high-dimensional spaces and memory efficiency via support vectors.
"""
    result = chain.invoke({"text": text})
    print(result)
    chain.get_graph().print_ascii()


def sequence_branch_passthrough_example():
    model = ChatOpenAI()
    parser = StrOutputParser()

    prompt1 = PromptTemplate(template="Write a detailed report on {topic}", input_variables=["topic"])
    prompt2 = PromptTemplate(template="Summarize text if >300 words \n {text}", input_variables=["text"])

    report_chain = prompt1 | model | parser

    branch_chain = RunnableBranch(
        (lambda x: len(x.split()) > 300, prompt2 | model | parser),
        RunnablePassthrough()
    )

    final_chain = RunnableSequence(report_chain, branch_chain)
    print(final_chain.invoke({"topic": "Russia vs Ukraine"}))


def sequence_parallel_lambda_example():
    model = ChatOpenAI()
    parser = StrOutputParser()

    def word_count(text):
        return len(text.split())

    prompt_joke = PromptTemplate(template="Write a joke about {topic}", input_variables=["topic"])
    joke_chain = RunnableSequence(prompt_joke, model, parser)

    parallel_chain = RunnableParallel({
        "joke": RunnablePassthrough(),
        "word_count": RunnableLambda(word_count)
    })

    final_chain = RunnableSequence(joke_chain, parallel_chain)
    result = final_chain.invoke({"topic": "AI"})
    print(f"{result['joke']} \nword count - {result['word_count']}")


def sequence_parallel_posts_example():
    model = ChatOpenAI()
    parser = StrOutputParser()

    prompt_tweet = PromptTemplate(template="Generate a tweet about {topic}", input_variables=["topic"])
    prompt_linkedin = PromptTemplate(template="Generate a Linkedin post about {topic}", input_variables=["topic"])

    parallel_chain = RunnableParallel({
        "tweet": RunnableSequence(prompt_tweet, model, parser),
        "linkedin": RunnableSequence(prompt_linkedin, model, parser)
    })

    result = parallel_chain.invoke({"topic": "AI"})
    print(result["tweet"])
    print(result["linkedin"])


def sequence_joke_explanation_example():
    model = ChatOpenAI()
    parser = StrOutputParser()

    prompt_joke = PromptTemplate(template="Write a joke about {topic}", input_variables=["topic"])
    prompt_explain = PromptTemplate(template="Explain the following joke - {text}", input_variables=["text"])

    joke_chain = RunnableSequence(prompt_joke, model, parser)
    parallel_chain = RunnableParallel({
        "joke": RunnablePassthrough(),
        "explanation": RunnableSequence(prompt_explain, model, parser)
    })

    final_chain = RunnableSequence(joke_chain, parallel_chain)
    print(final_chain.invoke({"topic": "cricket"}))


def sequence_simple_example():
    model = ChatOpenAI()
    parser = StrOutputParser()

    prompt_joke = PromptTemplate(template="Write a joke about {topic}", input_variables=["topic"])
    prompt_explain = PromptTemplate(template="Explain the following joke - {text}", input_variables=["text"])

    chain = RunnableSequence(prompt_joke, model, parser, prompt_explain, model, parser)
    print(chain.invoke({"topic": "AI"}))


def main():
    branch_example()
    parallel_merge_example()
    sequence_branch_passthrough_example()
    sequence_parallel_lambda_example()
    sequence_parallel_posts_example()
    sequence_joke_explanation_example()
    sequence_simple_example()


if __name__ == "__main__":
    main()

