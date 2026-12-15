"""Sample corpus (bundled text — no downloads) used by the production RAG demo + eval."""
from langchain_core.documents import Document

CORPUS = [
    Document(page_content="Photosynthesis is the process by which green plants convert sunlight, carbon dioxide and water into glucose and oxygen. It sustains nearly all life on Earth.", metadata={"source": "biology.txt"}),
    Document(page_content="The mitochondria is a double-membrane organelle that produces adenosine triphosphate (ATP) through oxidative phosphorylation, earning it the nickname powerhouse of the cell.", metadata={"source": "biology.txt"}),
    Document(page_content="Newton's law of universal gravitation states that every mass attracts every other mass with a force proportional to the product of their masses and inversely proportional to the square of the distance.", metadata={"source": "physics.txt"}),
    Document(page_content="The French Revolution was a period of radical political and societal change in France beginning in 1789 that overthrew the monarchy and reshaped French society.", metadata={"source": "history.txt"}),
    Document(page_content="Python decorators allow functions to wrap other functions, modifying their behaviour without changing their source code, commonly used for logging, caching and access control.", metadata={"source": "cs.txt"}),
    Document(page_content="TCP guarantees ordered, reliable delivery of a byte stream between endpoints using acknowledgements, retransmission and flow control, unlike UDP which is connectionless and faster.", metadata={"source": "networks.txt"}),
]

GOLDEN_QA = [
    {"question": "How do plants convert sunlight into food?", "must_contain_any": ["photosynthesis"]},
    {"question": "What produces ATP in the cell?", "must_contain_any": ["mitochondria"]},
    {"question": "Who described gravity between masses?", "must_contain_any": ["newton"]},
    {"question": "When did the French Revolution begin?", "must_contain_any": ["1789"]},
    {"question": "What wraps functions to modify behaviour in Python?", "must_contain_any": ["decorator"]},
    {"question": "Which protocol guarantees ordered reliable delivery?", "must_contain_any": ["tcp"]},
]
