# football-match-analyst

[![CI](https://github.com/alexandrebertot/football-match-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/alexandrebertot/football-match-analyst/actions/workflows/ci.yml)

An LLM agent that answers questions about the top 5 European leagues and the Champions League by
calling tools: live data from the [football-data.org](https://www.football-data.org) API and a
LightGBM match outcome predictor. The LLM runs locally: Qwen 3.5 4B served by Ollama on a laptop
GPU (RTX 4060, 8 GB).

![Chat page: the Premier League top 3, then Arsenal's next match with the model's prediction](docs/chat-page.png)

## How it works

```mermaid
flowchart LR
    user([Chat page]) -->|POST /ask| api[FastAPI]
    api --> agent[Agent loop]
    agent <-->|messages and tool calls| llm["Qwen 3.5 4B<br/>Ollama, local GPU"]
    agent --> tools{Tools}
    tools -->|standings, matches, form| fdo[("football-data.org API<br/>+ SQLite cache")]
    tools -->|predict_match| predictor[LightGBM predictor]
    predictor --> registry[("MLflow registry<br/>match-outcome@production")]
    predictor --> history[("football-data.co.uk<br/>match history")]
```

The agent sends the question and the tools' JSON schemas to the LLM, runs the tool calls it asks
for and sends the results back as short text tables, until the LLM answers in text. Tool errors,
such as an unknown team name, go back to the LLM as messages so that it can fix its arguments. The loop is written by hand,
without a framework, so that the exact conversation format is known: it is what the fine-tuning
step will reproduce. Every question is traced in MLflow: each LLM call with its prompt and tokens,
and each tool call with its arguments and result.

| Tool | Returns |
| --- | --- |
| `get_standings` | League table of a competition and season |
| `get_matches` | Matches over a period, a matchday or a team's whole season (40 at most): scores of finished ones, status of upcoming ones |
| `get_team_form` | A team's last results: record, points and a form string such as `WWDLW` |
| `predict_match` | Home win, draw and away win probabilities, with the Elo ratings and the recent form the model used (league matches only) |

## Match predictor

**Data.** Results, shot statistics and closing odds of the top 5 leagues since 2007-08, from
[football-data.co.uk](https://www.football-data.co.uk). The model trains from 2016-17 on: the older
seasons did not help it as training data (see below), but they warm up the Elo ratings. There is no
such history for the Champions League, hence no predictions for it.

**Features.** Each team's average over its previous 5 matches (points, shots on target, shots on
target conceded) and its Elo rating. After every match since 2007-08, each team gains or loses 15
times the gap between its result (1, 0.5 or 0) and the result its rating predicted, the home team
getting a 60-point advantage; both values minimise the rating's own error on 2010-11 to 2018-19,
seasons that no fold scores. A promoted team starts at the mean rating of the teams relegated, which
keeps each league's mean at 1500. Each match only sees the matches played before it, and predictions
go through the same feature code as training.

**Split.** By whole seasons, in time order. Configs are compared by cross-validation: each season
from 2021-22 to 2023-24 is predicted by a model trained on the seasons before it, the season just
before serving only for early stopping, so that the scored season never picks the number of trees.
The model kept is trained the same way, on 2016-17 to 2022-23, and tested once on 2024-25 and
2025-26. A new config is kept only if, match by match, its log-loss is lower with the whole 95%
confidence interval of the difference below zero.

**Results** (log-loss, lower is better):

| Model | Cross-validation, 2021-22 to 2023-24 | **Test, 2024-25 and 2025-26** |
| --- | --- | --- |
| Naive: outcome frequencies of the earlier seasons | 1.0725 | 1.0749 |
| Previous champion: 5-match averages, 6 features | 1.0255 | 1.0285 |
| **LightGBM champion: the same + Elo ratings, 8 features** | 0.9921 | **0.9996** |
| Bookmakers' closing odds | 0.9684 | 0.9691 |

The champion closes 77% of the gap between the naive baseline and the closing odds in
cross-validation, and 71% on the test seasons, against 45% and 44% for the previous one. It was
chosen on the cross-validation alone, then scored once on the test seasons, after that choice.
Beating the odds is not expected: they include team news, injuries and line-ups that match
statistics do not.

**The Elo ratings** lower the log-loss by 0.0334 ± 0.0075 per match in cross-validation, by about as
much on each of the three seasons: the 5-match averages miss the long-term strength of a team and of
its opponents. The ratings bring two thirds of the trees' gain.

**What did not help.** Training from 2007-08 instead of 2016-17 lowers the log-loss by 0.0024 ±
0.0034 per match, almost all of it on 2023-24. Weighing each season half as much as the one five
seasons after it lowers it by 0.0023 ± 0.0028, this time on all three seasons. Both are rejected:
with about 5,400 matches scored, a gain below about 0.003 per match cannot be told apart from noise.
With the Elo ratings, halving the weight of the matches played without fans raises the log-loss by
0.0008 ± 0.0018, a little on each season: what they tell about the teams' strength outweighs their
smaller home advantage.

**Why it stops there.** The ideas left on the same data (recency-weighted form, corners,
hyperparameter tuning) were expected to gain less than the 0.003 that the validation can detect. No
free source found for new data had a long history, the current season and clear terms of use at once:
the open Transfermarkt dataset (market values) stopped in June 2026, FBref lost its expected goals in
January 2026, football-data.co.uk only has them since 2026-27, and line-ups come out about an hour
before kick-off, too late for most questions.

**In production.** The champion never learned from the seasons after 2022-23, which kept its test
score honest. The API runs the same recipe retrained on 2016-17 to 2024-25, with 2025-26 for early
stopping. This model has seen the test seasons, so it gets no test score of its own: the scores above
are the champion's. On the first 500 matches of 2026-27, which neither model had seen, the two cannot
be told apart (+0.0017 ± 0.0092). This was only a check that retraining broke nothing: the retrained
model was to be dropped only if it was clearly worse.

**Tracking.** Datasets and training runs are described by YAML configs in [`configs/`](configs).
Each run is tracked in MLflow. In its registry, the `match-outcome` model has two aliases: `champion`,
the version chosen and tested, and `production`, the retrained one, which the API loads at start-up.

## Agent evaluation

**Method.** The data of every competition was recorded once, on 2026-10-09, and the tools replay
this snapshot. 127 questions are generated from it, simple ones and harder ones (in French, without
the competition, about two teams or a whole matchday), each with a reference tool call whose result
gives the facts a correct answer must state. An answer succeeds with a right tool, every fact and
the language of the question; each question is asked 3 times, with `mlflow.genai.evaluate`.

**Results** (Qwen 3.5, 4-bit; medians per answer on an RTX 4060):

| Model | Thinking | Success | Generated tokens | Time |
| --- | --- | --- | --- | --- |
| Qwen 3.5 9B | on | 95.3% ± 2.2 | 411 | 11.9 s |
| Qwen 3.5 4B | on | **94.8% ± 2.4** | 454 | 8.0 s |
| Qwen 3.5 4B | off | 87.7% ± 3.8 | 102 | 3.2 s |
| Qwen 3.5 2B | on | 81.6% ± 4.2 | 675 | 6.3 s |
| Qwen 3.5 2B | off | 65.9% ± 5.9 | 140 | 1.7 s |

Question by question, the 9B and the 4B cannot be told apart (+0.5 ± 3.0 points), so the API
runs the 4B, which is faster and needs half the GPU memory. It is also the teacher for the
fine-tuning. Without thinking, it loses 7 points, mostly by picking the wrong match from a list.
The 2B without thinking, about 4 times faster than with it, is the student: it trails the 4B by
29 points, on French questions above all.

**What it changed.** Each run was read answer by answer, and each fix measured:

- Tools returned months of matches and overflowed the context: they now return 40 matches at most
  and filter by team (the 2B went from 72% to 84%).
- The 9B answered some English questions in Italian, Chinese or Russian: the language of each
  answer is now checked.
- The 2B kept retrying when `get_matches` refused a team without dates: it now returns the team's
  whole season ("next match" questions went from 33% to 67%).
- `predict_match` now refuses the competitions its model was not trained on.
- Tool results went to the LLM as JSON, which repeats every field name on every row (the results
  table above was measured that way). They are now text tables, the most asked figures first:
  about half the tokens per result and 16% fewer input tokens per answer. The 4B scores 95.3% ±
  2.4 (+0.5 ± 3.0 points question by question), the 2B without thinking 63.3% ± 6.1 (-2.6 ± 6.0).

**Limits.** The scoring is strict on purpose and only checks the facts asked for. As these choices
were made on it, it serves as a validation set: final scores will come from a later snapshot, used
once.

## Roadmap

- [x] **Agent**: tool calling with football-data.org, FastAPI endpoint
- [x] **Predictor and MLOps**: LightGBM model, MLflow tracking and registry, Docker, CI
- [x] **Chat page**: a local web page to talk with the agent
- [x] **Tracing**: every question recorded in MLflow, with its LLM calls, tool calls and tokens
- [ ] **Follow-up questions**: keep the conversation history, so that "and their next match?" works
- [x] **Evaluation**: 127 questions in English and French generated from a frozen snapshot of the
  data, scored on the right tool, the exact figures and the language of the answer, with results
  tracked in MLflow
- [ ] **Fine-tuning**: distill the 4B into the 2B without thinking with QLoRA, on the conversations
  of the 4B that the evaluation scoring accepts, over snapshots of the previous season so that
  nothing leaks into the evaluation
- [ ] **Better agent**: system prompt and tool outputs, each change measured by the evaluation
- [ ] **Online demo**: the chat page hosted publicly with the fine-tuned model
- [x] **Better predictor**, each step judged by the cross-validation: history back to 2007-08,
  recent seasons weighted more and less weight on the matches played without fans (all rejected),
  an Elo rating (kept), then a final score on the held-out test seasons
- [ ] **Team names**: map the teams of the two data sources automatically, from the matches they
  share, instead of by hand each season

## Run it

Prerequisites: Python 3.13 with [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com),
an NVIDIA GPU with 8 GB of memory, and a free
[football-data.org](https://www.football-data.org) API key.

```bash
uv sync
echo "FOOTBALL_DATA_API_KEY=<your key>" > .env

# The LLM: Qwen 3.5 4B with an 8,192-token context
ollama create football-qwen-4b -f ollama/Modelfile.4b

# The predictor: download the history, build the dataset, train, promote to champion, test, then
# retrain on recent seasons for the API
uv run python -m football_agent.predictor.data
uv run python -m football_agent.predictor.prepare --config configs/datasets/last5_elo.yaml
uv run python -m football_agent.predictor.train --config configs/training/plus_elo.yaml
uv run python -m football_agent.predictor.registry --run plus-elo
uv run python -m football_agent.predictor.final_score   # test score, computed once per champion
uv run python -m football_agent.predictor.retrain

# The API
uv run --env-file .env uvicorn football_agent.app:app
```

Then open http://localhost:8000 and ask a question. The API can also be called directly:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Who is top of the Premier League?"}'
```

To evaluate the agent, record a snapshot of the data, then ask it every generated question (about
1 hour with the 4B or 2B model, 1 hour 30 with the 9B):

```bash
uv run --env-file .env python -m football_agent.agent_eval.snapshot   # data/snapshots/<date>.json
uv run python -m football_agent.agent_eval.run --snapshot data/snapshots/<date>.json --passes 3
```

`--model` evaluates another Ollama model, such as the candidates of [`ollama/`](ollama), and
`--no-thinking` lets it answer without reasoning first.

The MLflow UI shows the training runs (experiment `match-outcome`), the trace of every question
asked to the API (experiment `agent-traces`) and the evaluation runs with each answer and its
scores (experiment `agent-evaluation`): `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

**With Docker**, after the predictor steps above:

```bash
mkdir -p .cache   # so that Docker does not create it as root
docker compose up --build
```

The container uses the host network to reach Ollama, which listens on the host's
`localhost:11434` (tested on Linux).

## Project layout

```
src/football_agent/
  agent.py        # tool-calling loop
  tools.py        # tool functions and their JSON schemas
  data_api.py     # football-data.org client with a SQLite cache
  llm.py          # LLM client (Ollama through the OpenAI-compatible API)
  app.py          # FastAPI app: the chat page, the /ask endpoint and a /health probe
  static/         # the chat page
  predictor/      # data download, features, training, registry, inference
  agent_eval/     # evaluation: data snapshots, generated questions, scoring, runs
  distill/        # distillation data: snapshots of a past season
configs/          # dataset and training configs
ollama/           # LLM settings: the 4B used by the API, the 2B student and the 9B
tests/
notebooks/        # data exploration
```

## License

Apache 2.0, see [LICENSE](LICENSE).
