# NV_AI-Eval-Framework

## Evaluating an application under test

The framework keeps application code outside the evaluation project. A configurable HTTP
adapter sends each test input to the application under test (AUT), then combines the live
answer and retrieved context with the static reference data for metric evaluation.

Each metric-specific JSON file under `datasets/rag/` contains test IDs, inputs, expected
outputs where needed, and metric names. Do not store actual answers or retrieved context in
these files; the adapter fetches them during the test run. The original JSON files are not
modified. Runtime values are held in memory and included in Allure evidence.

The default AUT is `http://127.0.0.1:8000/api/v1/chat`. Override the URL, path, timeout, or
optional Bearer token in `.env`:

```dotenv
AUT_BASE_URL=http://127.0.0.1:8000
AUT_CHAT_PATH=/api/v1/chat
AUT_TIMEOUT_SECONDS=180
# AUT_API_KEY=
```

The request and response field paths are configured under `adapter.aut_api` in
`config/default.yaml`; machine-specific overrides belong in the ignored `config/local.yaml`.
The response mapping includes the answer, session ID, retrieved context, tool calls, and
tool results. Keep credentials in `.env`, never in YAML or test data.

## Agentic evaluations

Agentic datasets live under `datasets/agentic/`, with one pytest file per metric under
`tests/agentic/`. Actual tool calls, arguments, results, and answers come from the AUT at runtime.

- Argument Correctness uses DeepEval to assess whether observed arguments fit the user input.
- Task Completion compares the live answer with `expected_output`.
- Plan Adherence compares observed calls/results with `reference_steps`.

Run the agentic evaluations when the AUT and judge are available:

```powershell
python -m pytest -q tests/agentic/
```

Run the RAG evaluations when both the AUT and configured judge model are available:

```powershell
python -m pytest -q tests/rag/
```

Allure results are written to `allure-results`; view them with:

```powershell
allure serve allure-results
```
