"""Lesson 07 (advanced): structured output via Pydantic (with_structured_output shape).

Run: PYTHONPATH=. python -m lessons.07_structured_output
"""
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int
    occupation: str


def extract_schema() -> dict:
    return Person.model_json_schema()


def build_extractor(llm):
    """Works with real chat models (.with_structured_output) and fakes (parser fallback demo in 03)."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract structured data from the text."),
        ("human", "{text}"),
    ])
    if hasattr(llm, "with_structured_output"):
        try:
            return prompt | llm.with_structured_output(Person)
        except Exception:  # noqa: BLE001,S110 - fallback parser path is the lesson
            pass  # fall through to PydanticOutputParser below
    from langchain_core.output_parsers import PydanticOutputParser

    parser = PydanticOutputParser(pydantic_object=Person)
    return prompt | llm | parser


def main():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    llm = FakeListChatModel(responses=['{"name": "Ada", "age": 36, "occupation": "programmer"}'])
    print(build_extractor(llm).invoke({"text": "Ada, 36, a programmer"}))
    print("schema keys:", list(extract_schema()["properties"]))


if __name__ == "__main__":
    main()
