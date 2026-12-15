FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY lessons ./lessons
COPY projects ./projects
RUN pip install --no-cache-dir langchain-core fastapi "uvicorn[standard]" scikit-learn pydantic
RUN useradd -m app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "projects.production_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
