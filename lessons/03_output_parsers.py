"""Lesson 03 (basic→intermediate): output parsers — Str, JSON, Pydantic structured.

Run: PYTHONPATH=. python -m lessons.03_output_parsers
"""
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


class Sentiment(BaseModel):
    label: str = Field(description="positive, negative, or neutral")
    confidence: float = Field(description="0..1 confidence")


def build_sentiment_chain(llm):
    parser = PydanticOutputParser(pydantic_object=Sentiment)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify sentiment.\n{format_instructions}"),
        ("human", "{text}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | parser


def build_json_chain(llm):
    from langchain_core.output_parsers import JsonOutputParser

    parser = JsonOutputParser()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer with JSON matching: {schema}"),
        ("human", "{q}"),
    ])
    return (prompt.partial(schema='{"answer": str}') | llm | parser)


def main():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    llm = FakeListChatModel(responses=['{"label": "positive", "confidence": 0.9}'])
    print(build_sentiment_chain(llm).invoke({"text": "I love this!"}))
    print(StrOutputParser().invoke("raw text"))


if __name__ == "__main__":
    main()
