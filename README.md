# Fact-Verifier: Multi-Agent Claim Verification System

A multi-agent AI system that evaluates the truthfulness of natural-language claims using real-time evidence from multiple authoritative external APIs.

## Features

- 🔍 **Multi-Agent Pipeline**: Decomposes claims, retrieves evidence, analyzes, compares, and scores
- 🌐 **Multiple API Sources**: Wikipedia, WolframAlpha, NewsAPI, Google Knowledge Graph, Fact Check API
- 📊 **Truth Score**: 0-100 confidence score with verdict classification
- 📝 **Transparent Reports**: Full citations, reasoning steps, and evidence breakdown
- 🖥️ **Modern Web UI**: Dark-themed, responsive interface
- ⚡ **CPU-Friendly**: No GPU required, works with optional lightweight LLM

## Quick Start

### 1. Install Dependencies

```bash
cd /home/kevin/fact_verifier
pip install -r requirements.txt
```

### 2. Configure API Keys (Optional but Recommended)

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run the Server

```bash
uvicorn app.main:app --reload --port 8000
```

### 4. Open the Web UI

Navigate to [http://localhost:8000](http://localhost:8000)

## API Usage

### Verify a Claim

```bash
curl -X POST http://localhost:8000/api/verify \
  -H "Content-Type: application/json" \
  -d '{"claim": "The Eiffel Tower is located in Paris"}'
```

### Response

```json
{
  "claim": "The Eiffel Tower is located in Paris",
  "verdict": "TRUE",
  "truth_score": 95,
  "confidence": 0.92,
  "evidence": [...],
  "reasoning_steps": [...],
  "sources_cited": [...]
}
```

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `WOLFRAM_ALPHA_APP_ID` | WolframAlpha API key | Optional |
| `NEWS_API_KEY` | NewsAPI key | Optional |
| `GOOGLE_KG_API_KEY` | Google Knowledge Graph key | Optional |
| `OLLAMA_HOST` | Ollama server URL | Optional |

## Architecture

```
User Claim → Decomposer → Retriever → Analyzer → Extractor → Comparator → Consensus → Report
```

## License

MIT License
