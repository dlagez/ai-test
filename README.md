# AI Test Sandbox

Lightweight Python scaffold for trying different AI project ideas.

## 1. Quick Start

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m src.main
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m src.main
```

## 2. Project Layout

```text
.
|- src/                 # main code
|- tests/               # tests
|- scripts/             # helper scripts
|- prompts/             # prompt templates
|- configs/             # config files
|- notebooks/           # notebook experiments
`- data/
   |- raw/              # raw data
   `- processed/        # processed data
```

## 3. Environment Variables

Copy `.env.example` to `.env`, then set API keys as needed:

```powershell
Copy-Item .env.example .env
```

For Alibaba DashScope OpenAI-compatible API:

- `OPENAI_API_KEY=sk-...`
- `OPENAI_BASE_URL` by region:
  - Beijing: `https://dashscope.aliyuncs.com/compatible-mode/v1`
  - Singapore: `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`
  - Virginia: `https://dashscope-us.aliyuncs.com/compatible-mode/v1`
- Suggested models:
  - `LLM_MODEL=qwen-plus`
  - `EMBED_MODEL=text-embedding-v3`

## 4. Common Commands

```powershell
pytest
ruff check .
```
