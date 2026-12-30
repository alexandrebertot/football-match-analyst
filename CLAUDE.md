# Football LLM agent

An LLM agent answers questions about the top 5 European leagues and the Champions League
by calling tools (football-data.org API, a LightGBM match predictor). A small open model is
later fine-tuned with QLoRA (distillation from a larger teacher model) to call tools reliably.

## Stack

- Python 3.13, `uv` for dependencies, `ruff` for lint and format, `pytest` for tests
- LLM: Qwen via Ollama locally, called through the OpenAI-compatible API (`openai` client, custom `base_url`)
- FastAPI, LightGBM, MLflow, Docker, GitHub Actions
- Fine-tuning: `transformers`, `peft`, `trl` on a local RTX 4060 Laptop GPU (8 GB VRAM)

## Layout

```
src/football_agent/
  data_api.py      # football-data.org client + SQLite cache
  tools.py         # tool functions + their JSON schemas
  agent.py         # tool-calling loop
  llm.py           # LLM client config
  app.py           # FastAPI app: chat page at /, agent at POST /ask, health probe at /health
  static/          # chat page (HTML, CSS, JavaScript in one file)
  predictor/       # data download, features, training, registry, inference
    team_names.yaml  # football-data.org team ids -> CSV team names, updated each season
  agent_eval/      # agent evaluation: data snapshots replayed to the tools, questions generated
                   # from them with their expected facts, answer scoring
  distill/         # distillation data: past-season snapshots (training never uses the evaluation season)
configs/
  datasets/        # dataset configs: seasons, split, form window
  training/        # training configs: features, LightGBM hyperparameters, early stopping
ollama/Modelfile.4b  # football-qwen-4b: the API model and distillation teacher
ollama/Modelfile.2b  # football-qwen-2b: the distillation student
ollama/Modelfile   # football-qwen: the 9B, kept for comparisons
Dockerfile, compose.yaml  # API image, run with docker compose
tests/             # mirrors src/ (tests/predictor/ for the predictor)
notebooks/         # exploration only, never imported by src/
```

## Commands

- Install: `uv sync && uv run pre-commit install`
  (LLM fine-tuning libraries, several GB: `uv sync --group finetune`; a plain `uv sync` removes them)
- LLM (once, and after editing a Modelfile): `ollama create football-qwen-4b -f ollama/Modelfile.4b`
  (the other models: `ollama create football-qwen-2b -f ollama/Modelfile.2b`,
  `ollama create football-qwen -f ollama/Modelfile` for the 9B)
- Lint and format: `uv run ruff check --fix . && uv run ruff format .`
- Tests: `uv run pytest`
- API (needs Ollama running and a `production` model in `mlflow.db`; refreshes the current season
  at start-up): `uv run --env-file .env uvicorn football_agent.app:app --reload`
- Predictor data: `uv run python -m football_agent.predictor.data` (downloads each finished season
  once and the season under way every time)
- Predictor dataset: `uv run python -m football_agent.predictor.prepare --config configs/datasets/<name>.yaml`
  (rerun it after any change to the feature code: training reads the saved Parquet files)
- Predictor training: `uv run python -m football_agent.predictor.train --config configs/training/<name>.yaml`
  (scores each validation season of the dataset with a model trained on the seasons before it,
  early stopping on the season just before; then trains the model to keep the same way, as if it
  were to score the first test season. Configs are compared on `cv_log_loss`)
- Predictor comparison: `uv run python -m football_agent.predictor.compare --baseline <run name> --candidate <run name>`
  (compares the two latest runs with these names match by match; the candidate is kept only if
  the whole 95% confidence interval of the log-loss difference is below zero; the comparison and
  the decision are recorded in the candidate run)
- Predictor champion: `uv run python -m football_agent.predictor.registry --run <run name>`
  (registers the latest run with that name as a new version of `match-outcome` and moves the
  `champion` alias to it: the model chosen on the cross-validation and scored on the test seasons)
- Predictor final score: `uv run python -m football_agent.predictor.final_score` (scores the champion
  once on its held-out test seasons and records it in its MLflow run; later calls return that score)
- Predictor production model: `uv run python -m football_agent.predictor.retrain` (after each new
  champion: trains its recipe on every season of its dataset, test ones included, and moves the
  `production` alias to the result; the agent always loads `models:/match-outcome@production`.
  Never score this model on the test seasons: it has seen them)
- Evaluation snapshot: `uv run --env-file .env python -m football_agent.agent_eval.snapshot`
  (records the standings, teams and season matches of every competition into
  `data/snapshots/<date>.json`, about 2 minutes because of the API rate limit)
- Agent evaluation (needs Ollama running; with 3 passes, about 1 hour for the 4B and 2B models and
  1 hour 30 for the 9B):
  `uv run python -m football_agent.agent_eval.run --snapshot data/snapshots/<date>.json --passes 3`
  (add `--model <Ollama model>` to evaluate another model than football-qwen-4b,
  `--note "<why this run>"` to give the run a description in MLflow, and `--no-thinking` to let
  the model answer without writing its reasoning first)
  (asks every generated question once per pass, scores each answer from its trace, and records
  the run with its traces and the success rate with its 95% confidence interval)
- Past season for distillation: `uv run --env-file .env python -m football_agent.distill.past_season --season 2025`
  (downloads every match and team of the season into `data/seasons/<season>.json`, about 2 minutes)
- MLflow UI: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` (experiment `match-outcome`:
  training runs; experiment `agent-traces`: one trace per question asked to the API; experiment
  `agent-evaluation`: one run per evaluation, each answer with its trace and scores)

## Code rules

- Simple and readable first. No abstraction, class, config option or parameter that the current task does not need.
- No dead code, no commented-out code, no placeholder functions, no `print` debugging left behind.
- Comments only to explain *why* something non-obvious is done. Never paraphrase the code. No banner or section comments. Short docstrings only on public functions whose behavior isn't obvious from the name and types.
- Type hints on all function signatures. Descriptive names in English.
- Small functions that do one thing. Pure functions where possible (easy to test).
- Handle errors where they can actually be handled; never swallow exceptions with a bare `except`.
- No new dependency without asking me first.
- Secrets only in `.env` (never committed). Never print or log API keys.
- Data leakage matters: predictor features must only use information available before kick-off.

## Tests

- Every new function in `src/` gets a pytest test in the same change, unless it's pure I/O glue.
- Mock external calls (football-data.org, LLM) in tests; tests must run offline.
- Run `ruff` and `pytest` before saying a task is done, and show me the result.

## Git

- Never commit on `main`. One branch per task, prefixed with its Conventional Commits type: `feat/…`, `fix/…`, `refactor/…`, `test/…`, `docs/…`, `ci/…`, `build/…`, `chore/…`.
- A branch only contains changes for its task. If you notice something unrelated, tell me instead of fixing it.
- Small commits with Conventional Commits messages: `feat: add standings tool`, `fix: …`, `test: …`.
- Never push, force-push, merge or rewrite history without my explicit request.
- pre-commit runs ruff (check + format) on commit and pytest on push. Never bypass it with `--no-verify`.
