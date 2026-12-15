"""Basic project: command-line QA chain (LCEL). Offline by default (fake LLM);
pass --llm openrouter with OPENROUTER_API_KEY for a free live model.

Run: PYTHONPATH=. python -m projects.basic_qa.app "What is photosynthesis?"
"""
import argparse
import os


def build_qa_chain(llm=None):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    if llm is None:
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        llm = FakeListChatModel(responses=["(demo fake answer) Photosynthesis is how plants convert sunlight into food."])
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question concisely and accurately."),
        ("human", "{question}"),
    ])
    return prompt | llm | StrOutputParser()


def get_llm(kind: str):
    if kind == "openrouter":
        from langchain_openai import ChatOpenAI

        key = os.getenv("OPENROUTER_API_KEY", "")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY not set (free key: https://openrouter.ai/keys)")
        return ChatOpenAI(model=os.getenv("AI_MODEL", "openrouter/free"), api_key=key,
                          base_url="https://openrouter.ai/api/v1", temperature=0.2)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question", nargs="?", default="What is photosynthesis?")
    ap.add_argument("--llm", choices=["fake", "openrouter"], default="fake")
    args = ap.parse_args(argv)
    chain = build_qa_chain(get_llm(args.llm))
    print(chain.invoke({"question": args.question}))


if __name__ == "__main__":
    main()
