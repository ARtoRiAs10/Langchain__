# Contributing

```bash
pip install -e . -r requirements-dev.txt
ruff check . && PYTHONPATH=. python -m pytest -q
PYTHONPATH=. python -m projects.production_rag.eval     # gate must exit 0
for f in lessons/0*.py lessons/10*.py; do PYTHONPATH=. python "$f" >/dev/null; done
```

Rules: lessons must run offline with fake models (live-LLM variants behind env flags); new concepts get a lesson + a test; production changes must keep the eval gate green. GPL-3.0-or-later.
