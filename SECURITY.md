# Security & OWASP checklist

Report via GitHub Security Advisories. Lessons run offline with fake models by default; no keys needed.

| OWASP 2021 | Control |
|---|---|
| A03 Prompt injection | RAG prompts delimit retrieved context as data ("Answer using only this context"); tool dispatch executes only registered @tool functions with validated args — model output never runs code/shell here. |
| A02 Secrets | OpenRouter key only via env (`OPENROUTER_API_KEY`), lazy in the basic project; never committed (`.env` gitignored, examples use placeholders). |
| A04 Insecure design | Production RAG answers extractively with citations when no LLM is configured, and says "No relevant context found" instead of inventing an answer (tested path). Eval gate (hit@3=100%) blocks silent retrieval regressions in CI. |
| A05 Misconfiguration | API input bounded (question ≤1000 chars, 422 tested); FastAPI docs in the demo service are default — disable in real deployments. |
| A06 Components | langchain-core ranged + Dependabot pip weekly. |
