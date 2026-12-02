# GitHub profile README — dwvu0812/dwvu0812 (draft, ready to paste)

> This file is the content for the `dwvu0812/dwvu0812` profile repo.
> Paste it into that repo's `README.md`. Short, and every number in it
> is a measured number from the repo it describes — nothing claimed
> that isn't built and tested.

---

# Hi, I'm Khanh Du Vu 👋

**Full-Stack AI Engineer** — 5 years as a Software Engineer (frontend-strong,
now building AI systems in production). I build AI that works in production,
not just demos: RAG with real citations, agents with tool use, and the evals
and observability that prove it.

Currently a Software Engineer at One Mount (Hanoi), building an AI
meeting-notes product (web/app/desktop + FastAPI backend). On the side I
ship public AI projects on real data, with measured evals.

## What I've built

| Project | What it is | Measured |
|---|---|---|
| [vietnamese-rag-chatbot](https://github.com/dwvu0812/vietnamese-rag-chatbot) | Production-grade RAG chatbot (Vietnamese) — Chroma + Gemini, grounded answers with citations | 9 tests green in CI |
| [shopify-support-agent](https://github.com/dwvu0812/shopify-support-agent) | AI support agent for a real Shopify store (Cotopaxi) — hybrid vector + BM25 retrieval, deterministic order lookup, relevance-threshold refusal | 47 tests passing; eval 34 cases: 34/34 offline, 32/34 live |
| [langgraph-support-agent](https://github.com/dwvu0812/langgraph-support-agent) | LangGraph agent (7 nodes, tool use, state, retry) + MCP server exposing the same tools | 60 tests passing; eval 28 tickets: 27/28 live over HTTP |
| [agent-observability](https://github.com/dwvu0812/agent-observability) | Production observability for an AI support agent — per-request tracing, token/cost/latency accounting, eval-as-dataset with LLM-as-judge, drift detection, versioned prompts, Langfuse-compatible export | 53 tests passing; eval 34 cases: 34/34 live (v1) — and a measured drift demo: removing one grounding paragraph drops it to 33/34 |

All four run on **real data** (real Cotopaxi store catalog + policies —
seed data isn't credible), and every README reports the measured eval
score, including the misses and why they happened.

## Stack I actually use

Python, FastAPI, TypeScript, React, Next.js · RAG (Chroma, hybrid
BM25 + vector, RRF) · LangGraph, MCP · Gemini / OpenAI APIs ·
Langfuse-style tracing, evals + LLM-as-judge · Docker, GitHub Actions,
pytest.

## Currently

- Building portfolio proof from what real AI Engineer postings ask for —
  observability + evals is the latest gap I closed (see
  `agent-observability`).
- Open to Full-Stack AI Engineer / AI Engineer roles.

📫 khanhdu1211@gmail.com · [LinkedIn](https://www.linkedin.com/in/khandu97/)
