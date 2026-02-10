from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser, StrOutputParser
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from pydantic import BaseModel, Field

load_dotenv()


def json_output_parser_demo():
    llm = HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it", task="text-generation")
    model = ChatHuggingFace(llm=llm)

    parser = JsonOutputParser()

    template = PromptTemplate(
        template="Give me 5 facts about {topic} \n {format_instruction}",
        input_variables=["topic"],
        partial_variables={"format_instruction": parser.get_format_instructions()},
    )

    chain = template | model | parser
    result = chain.invoke({"topic": "black hole"})
    print(result)


def pydantic_output_parser_demo():
    llm = HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it", task="text-generation")
    model = ChatHuggingFace(llm=llm)

    class Person(BaseModel):
        name: str = Field(description="Name of the person")
        age: int = Field(gt=18, description="Age of the person")
        city: str = Field(description="Name of the city the person belongs to")

    parser = PydanticOutputParser(pydantic_object=Person)

    template = PromptTemplate(
        template="Generate the name, age and city of a fictional {place} person \n {format_instruction}",
        input_variables=["place"],
        partial_variables={"format_instruction": parser.get_format_instructions()},
    )

    chain = template | model | parser
    result = chain.invoke({"place": "sri lankan"})
    print(result)


def str_output_parser_demo_openai():
    model = ChatOpenAI()

    template1 = PromptTemplate(template="Write a detailed report on {topic}", input_variables=["topic"])
    template2 = PromptTemplate(template="Write a 5 line summary on the following text. /n {text}", input_variables=["text"])

    parser = StrOutputParser()

    chain = template1 | model | parser | template2 | model | parser
    result = chain.invoke({"topic": "black hole"})
    print(result)


def str_output_parser_demo_hf():
    llm = HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it", task="text-generation")
    model = ChatHuggingFace(llm=llm)

    template1 = PromptTemplate(template="Write a detailed report on {topic}", input_variables=["topic"])
    template2 = PromptTemplate(template="Write a 5 line summary on the following text. /n {text}", input_variables=["text"])

    prompt1 = template1.invoke({"topic": "black hole"})
    result1 = model.invoke(prompt1)
    prompt2 = template2.invoke({"text": result1.content})
    result2 = model.invoke(prompt2)

    print(result2.content)


def structured_output_parser_demo():
    llm = HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it", task="text-generation")
    model = ChatHuggingFace(llm=llm)

    schema = [
        ResponseSchema(name="fact_1", description="Fact 1 about the topic"),
        ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
        ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
    ]

    parser = StructuredOutputParser.from_response_schemas(schema)

    template = PromptTemplate(
        template="Give 3 fact about {topic} \n {format_instruction}",
        input_variables=["topic"],
        partial_variables={"format_instruction": parser.get_format_instructions()},
    )

    chain = template | model | parser
    result = chain.invoke({"topic": "black hole"})
    print(result)


def main():
    pass
    # json_output_parser_demo()
    # pydantic_output_parser_demo()
    # str_output_parser_demo_openai()
    # str_output_parser_demo_hf()
    # structured_output_parser_demo()


if __name__ == "__main__":
    main()

