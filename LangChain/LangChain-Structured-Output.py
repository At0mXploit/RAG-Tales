from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from pydantic import BaseModel, EmailStr, Field
from typing import Optional, Literal, TypedDict, Annotated

load_dotenv()


def pydantic_demo():
    class Student(BaseModel):
        name: str = "nitish"
        age: Optional[int] = None
        email: EmailStr
        cgpa: float = Field(gt=0, lt=10, default=5)

    new_student = {"age": "32", "email": "abc@gmail.com"}
    student = Student(**new_student)

    student_dict = dict(student)
    print(student_dict["age"])

    print(student.model_dump_json())


def typeddict_demo():
    class Person(TypedDict):
        name: str
        age: int

    new_person: Person = {"name": "nitish", "age": "35"}  # type: ignore
    print(new_person)


def structured_output_json():
    model = ChatOpenAI()

    json_schema = {
        "title": "Review",
        "type": "object",
        "properties": {
            "key_themes": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"},
            "sentiment": {"type": "string", "enum": ["pos", "neg"]},
            "pros": {"type": ["array", "null"], "items": {"type": "string"}},
            "cons": {"type": ["array", "null"], "items": {"type": "string"}},
            "name": {"type": ["string", "null"]},
        },
        "required": ["key_themes", "summary", "sentiment"],
    }

    structured_model = model.with_structured_output(json_schema)

    result = structured_model.invoke(REVIEW_TEXT)
    print(result)


def structured_output_pydantic_openai():
    model = ChatOpenAI()

    class Review(BaseModel):
        key_themes: list[str]
        summary: str
        sentiment: Literal["pos", "neg"]
        pros: Optional[list[str]] = None
        cons: Optional[list[str]] = None
        name: Optional[str] = None

    structured_model = model.with_structured_output(Review)
    result = structured_model.invoke(REVIEW_TEXT)

    print(result)


def structured_output_pydantic_llama():
    llm = HuggingFaceEndpoint(
        repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        task="text-generation",
    )

    model = ChatHuggingFace(llm=llm)

    class Review(BaseModel):
        key_themes: list[str]
        summary: str
        sentiment: Literal["pos", "neg"]
        pros: Optional[list[str]] = None
        cons: Optional[list[str]] = None
        name: Optional[str] = None

    structured_model = model.with_structured_output(Review)
    result = structured_model.invoke(REVIEW_TEXT)

    print(result)


def structured_output_typeddict():
    model = ChatOpenAI()

    class Review(TypedDict):
        key_themes: Annotated[list[str], "..."]
        summary: Annotated[str, "..."]
        sentiment: Annotated[Literal["pos", "neg"], "..."]
        pros: Annotated[Optional[list[str]], "..."]
        cons: Annotated[Optional[list[str]], "..."]
        name: Annotated[Optional[str], "..."]

    structured_model = model.with_structured_output(Review)
    result = structured_model.invoke(REVIEW_TEXT)

    print(result["name"])


REVIEW_TEXT = """
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse.
The Snapdragon 8 Gen 3 processor makes everything lightning fast. The 5000mAh battery lasts a full day.

The 200MP camera is stunning, especially in night mode. Zoom up to 100x works but loses quality after 30x.

However, the phone is heavy and expensive. One UI still has bloatware.

Pros:
Powerful processor
Great camera
Long battery
S-Pen support

Review by Nitish Singh
"""


def main():
    pass
    # pydantic_demo()
    # typeddict_demo()
    # structured_output_json()
    # structured_output_pydantic_openai()
    # structured_output_pydantic_llama()
    # structured_output_typeddict()


if __name__ == "__main__":
    main()

