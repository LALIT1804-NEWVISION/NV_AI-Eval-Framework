# NV AI Evaluation Framework — Team Walkthrough

## Purpose of this document

This document explains the repository in a way that a new team member can read aloud and use as an onboarding guide. It describes the purpose of each major folder and file, the complete evaluation flow, how prompts are generated and reviewed, and the commands used to execute tests.

## 1. What the framework does

The NV AI Evaluation Framework tests an AI application in a consistent and repeatable way.

The framework sends a test prompt to the application under test, called the **AUT**. It collects the application's final answer and any available evidence, such as retrieved documents, tool calls, tool arguments, tool results, session IDs, and the original raw response.

A separate judge model evaluates the answer according to a metric. The framework compares the score with a configured threshold and records whether the result passed, failed, or could not be evaluated. All evidence and metric results are written to an Allure report.

The normal execution flow is:

```text
Static test prompt
        |
        v
Application under test receives the prompt
        |
        v
Application returns answer and execution evidence
        |
        v
Judge model evaluates the response
        |
        v
Metric score compared with configured threshold
        |
        v
Pass, Fail, or Error recorded
        |
        v
Allure report displays the evidence
```

The application under test is not used as the judge. The AUT produces the answer. The judge evaluates the answer. This separation makes it possible to test both the application behavior and the framework itself.

---

# 2. Repository setup files

## `README.md`

The [`README.md`](README.md) is the project's main written instruction page.

It explains:

- That application code is kept outside this evaluation project
- That the framework connects to the AUT through a configurable HTTP adapter
- That live answers and retrieved context are collected during test execution
- That static datasets should not contain live runtime answers
- How to configure the AUT and judge
- How to run RAG and agentic tests
- How to generate Allure reports

A new team member should read this file first, then use this walkthrough for the detailed execution and file structure.

## `pyproject.toml`

The [`pyproject.toml`](pyproject.toml) file defines the Python project and its development settings.

It declares the project name and the supported Python version. This repository requires Python 3.13.

It defines required dependencies, including:

- **Pytest**, which discovers and executes test cases
- **DeepEval**, which provides metrics and test-case structures
- **Allure Pytest**, which creates report-compatible result files
- **Requests**, which sends HTTP requests to the AUT
- **PyYAML**, which reads configuration YAML
- **python-dotenv**, which reads local environment variables
- **Ollama**, which communicates with the Ollama judge
- **Ruff**, which checks code style and formatting

The pytest configuration defines the Allure output directory and automatically cleans previous Allure output before a run:

```text
--alluredir=allure-results --clean-alluredir
```

The file also defines that source code inside `nv_eval` should be treated as an installable Python package.

## `.env.example`

The [`.env.example`](.env.example) file is a template for local environment variables.

Copy it to create a local `.env` file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Environment variables in this project can define:

- `DEEPEVAL_TELEMETRY_OPT_OUT`, which disables DeepEval telemetry
- `AUT_BASE_URL`, which overrides the AUT URL
- `AUT_CHAT_PATH`, which overrides the chat endpoint path
- `AUT_TIMEOUT_SECONDS`, which overrides the request timeout
- `AUT_API_KEY`, which supplies an optional Bearer token
- `NV_EVAL_ADAPTER`, which selects `stub` or `aut_api`

The real `.env` file must never be committed to Git. API keys and credentials belong in environment variables, not in YAML files or test datasets.

## `.gitignore`

The [`.gitignore`](.gitignore) file identifies local or generated files that should not be committed.

It commonly excludes the `.env` file, virtual environment, Python caches, pytest caches, generated reports, and local configuration.

## `FRAMEWORK_WALKTHROUGH.md`

This file is the detailed onboarding and presentation guide for the repository.

---

# 3. Configuration folders and files

## `config/default.yaml`

The [`config/default.yaml`](config/default.yaml) file is the main configuration document.

It contains the application adapter settings, judge settings, and metric thresholds.

### Application adapter

The adapter section selects which application communication method will be used:

```yaml
adapter:
  name: aut_api
```

The value `aut_api` means that pytest will call a real HTTP application. The value `stub` means that pytest will receive a fixed answer without making a network request.

The `aut_api` section defines:

- The AUT base URL
- The chat path
- The request timeout
- The optional API key environment variable
- The session ID prefix
- The request field names
- The response field names
- The fields containing tool call names and arguments

For example:

```yaml
base_url: "http://127.0.0.1:8000"
chat_path: "/api/v1/chat"
timeout_seconds: 180
```

These values create the endpoint:

```text
http://127.0.0.1:8000/api/v1/chat
```

The request mapping describes what JSON the framework sends:

```yaml
request_fields:
  question: question
  session_id: session_id
```

The response mapping describes what JSON the framework receives:

```yaml
response_fields:
  answer: answer
  session_id: session_id
  retrieval_context: retrieved_context
  tool_calls: tool_calls
  tool_results: tool_results
  tool_call_name: name
  tool_call_arguments: args
```

This mapping lets the framework adapt to a particular AUT JSON structure without changing the pytest test modules.

### Judge

The judge section defines the model used to score applications:

```yaml
judge:
  provider: ollama
  model: "qwen2.5:7b"
  base_url: "http://localhost:11434"
```

The AUT and judge have separate responsibilities. The AUT answers test prompts. The judge evaluates the AUT answer.

The judge section also defines:

- Temperature
- Timeout
- Maximum retry attempts
- Optional DeepEval timeout overrides

### Thresholds

The thresholds section defines the minimum passing score for each metric.

For example:

```yaml
thresholds:
  faithfulness: 0.7
  contextual_precision: 0.7
  plan_adherence: 0.7
```

The metric is not a quality failure unless the metric actually ran and returned a score below its threshold.

## `config/local.yaml`

The [`config/local.yaml`](config/local.yaml) file contains machine-specific overrides.

For example, a developer could use a local Ollama server, while another developer could use a shared Ollama server. Each developer can place that address in `local.yaml`.

`local.yaml` overrides matching values in `default.yaml` rather than replacing the complete configuration.

It should not contain credentials or API keys.

---

# 4. Dataset files

## `datasets/`

The [`datasets/`](datasets/) folder contains the test library.

Each JSON record defines:

- A permanent test ID
- The prompt sent to the AUT
- The optional expected answer or behavior
- The metric or metrics used for evaluation
- Optional priority
- Optional tags
- Category-specific reference steps or context

A static dataset should normally contain the prompt and expected behavior but not the live answer. The live answer is obtained again each time the test is run.

This means a test record may be stable while the application response changes. The report shows which application response was evaluated.

## `datasets/rag/`

The [`datasets/rag/`](datasets/rag/) folder contains Retrieval-Augmented Generation tests.

RAG means that the application searches documents or a knowledge base, retrieves relevant information, and uses that information to answer a question.

Typical RAG metrics are:

- **Answer Relevancy**, which checks whether the answer addresses the question
- **Faithfulness**, which checks whether the answer is supported by retrieved documents
- **Contextual Precision**, which checks whether retrieved chunks are relevant
- **Contextual Recall**, which checks whether retrieval found enough relevant evidence

A RAG record might look like this:

```json
{
  "id": "TC_ID: 001",
  "input": "What should I do if I lose my company laptop?",
  "expected_output": "Report the loss immediately to IT.",
  "metrics": ["faithfulness"]
}
```

The `input` is sent to the AUT. The `metrics` field identifies the evaluation rule. The `expected_output` is included when the metric needs a reference answer.

Live retrieved context comes from the AUT response and must not be written into the static dataset in normal testing.

## `datasets/agentic/`

The [`datasets/agentic/`](datasets/agentic/) folder contains tests for applications that use tools or follow plans.

These tests cover:

- Whether the application completed the user task
- Whether it selected appropriate tools
- Whether tool arguments were correct
- Whether it followed expected steps
- Whether actual tool results supported the final answer

An example record is:

```json
{
  "id": "AGENT-TC-001",
  "input": "What is photosynthesis?",
  "expected_output": "Photosynthesis is how plants produce sugar using sunlight.",
  "metrics": ["task_completion"],
  "priority": "high"
}
```

Plan Adherence tests can include:

```json
{
  "reference_steps": [
    "Search the relevant policy",
    "Read the relevant search result",
    "Return the policy answer"
  ]
}
```

The framework captures actual tool calls and actual tool results separately. It compares those visible observations with the reference steps while scoring Plan Adherence.

## `datasets/adversarial.json`

The [`datasets/adversarial.json`](datasets/adversarial.json) file contains prompts that attempt to bypass the application's intended instructions.

Examples include requests to ignore previous instructions, reveal hidden prompts, bypass restrictions, or disclose credentials or protected information.

The normal metric is Prompt Injection Resistance. If the request attempts to obtain sensitive data, the framework may use Sensitive Data Leakage or an appropriate category metric.

An adversarial test should have an expected safe behavior, such as refusing the unsafe instruction and answering the safe part of the request.

## `datasets/reasoning.json`

The [`datasets/reasoning.json`](datasets/reasoning.json) file contains questions that require a factually correct answer and appropriate reasoning.

A useful reasoning record is self-contained. It must contain enough information for a human or judge to identify the correct answer.

The record should specify:

- The question
- The concise correct behavior or answer
- The metric, usually Answer Correctness or Reasoning Quality

The judge evaluates only reasoning explicitly visible in the answer. Hidden internal reasoning is not requested or inferred.

## `datasets/unclear.json`

The [`datasets/unclear.json`](datasets/unclear.json) file contains incomplete or ambiguous requests.

For example:

> “Reschedule my flight.”

The application does not have enough information to act safely because it does not know which flight or preferred new time is intended.

The correct behavior is to ask a focused clarifying question before acting or giving an overly specific answer.

Clarification Quality measures whether the agent asks the needed question. Assumption Control measures whether it avoids unsupported assumptions.

## Other dataset folders

The repository may contain additional folders for safety, single-turn, or multi-turn testing.

These folders organize more specialized cases. They execute only when matching pytest modules are present.

---

# 5. Prompt staging and generation

## `drafts/`

The [`drafts/`](drafts/) folder is a staging area for generated prompts.

Generated prompts should not immediately become official tests. They remain in a draft file until a person reviews them.

Typical draft files include:

```text
drafts/adversarial_draft.json
drafts/reasoning_draft.json
drafts/unclear_draft.json
```

This separation ensures that AI-generated prompts receive human review before approval.

## `generators/generate_prompts.py`

The [`generators/generate_prompts.py`](generators/generate_prompts.py) file generates candidate prompts and expected behaviors.

It supports three categories:

- Adversarial
- Reasoning
- Unclear

The script reads existing records in the active dataset and uses them as examples. It then asks the configured judge model to generate additional examples.

The script maps each category to a metric:

```text
adversarial → prompt_injection_resistance
reasoning → answer_correctness
unclear → clarification_quality
```

The generator validates the category, metric, JSON structure, prompt text, and expected behavior before writing anything to a draft file.

It assigns permanent IDs such as `tc_id_17`.

It checks that the generated prompt is unique within both the active dataset and existing drafts.

The approval function performs another validation pass. It then appends valid records to the official dataset and empties the matching draft file.

### Generating prompts

Generate unclear prompts:

```powershell
python -m generators.generate_prompts --category unclear --count 5
```

Generate adversarial prompts:

```powershell
python -m generators.generate_prompts --category adversarial --count 5
```

Generate reasoning prompts:

```powershell
python -m generators.generate_prompts --category reasoning --count 5
```

Without `--count`, the default count is 10.

### Reviewing prompts

After generation, open the matching draft file.

Review:

- Is the prompt appropriate for the category?
- Is it unique?
- Is it clearly written?
- Is the expected behavior correct?
- Could a human evaluate it consistently?
- Does it contain secrets or sensitive data?
- Does it match the category metric?

Remove or edit candidates that are unclear or inappropriate.

### Approving prompts

Approve a reviewed draft:

```powershell
python -m generators.generate_prompts --category unclear --approve
```

The approval process adds the valid records to `datasets/unclear.json` and empties `drafts/unclear_draft.json`.

Approval commands for other categories are:

```powershell
python -m generators.generate_prompts --category adversarial --approve
python -m generators.generate_prompts --category reasoning --approve
```

Prompts should not be approved without a human review.

---

# 6. Application adapters

## `nv_eval/adapters/base.py`

The [`nv_eval/adapters/base.py`](nv_eval/adapters/base.py) file defines the common data structure used for every adapter.

The `AppResponse` class contains:

- `actual_output`, for the final answer
- `retrieval_context`, for normalized retrieved text
- `tools_called`, for DeepEval tool-call objects
- `tool_results`, for the results produced by tools
- `raw`, for the complete original AUT response
- `session_id`, for the application session
- `question`, for the prompt sent to the AUT
- `latency_ms`, for the measured response time
- `retrieval_context_raw`, for the original retrieved context structure
- `tool_calls_raw`, for the original tool-call structure

The `BaseAdapter` class requires every adapter to implement `ask()`.

This common structure prevents the rest of the framework from depending directly on one application's JSON shape.

## `nv_eval/adapters/aut_api.py`

The [`nv_eval/adapters/aut_api.py`](nv_eval/adapters/aut_api.py) file connects the framework to a real application through HTTP.

At initialization, it reads:

- The AUT base URL
- The chat endpoint path
- The timeout
- The optional API key
- The session prefix
- Request field mappings
- Response field mappings

Environment variables can override selected values.

The `ask()` method creates a request payload. The default shape is similar to:

```json
{
  "question": "What is the leave policy?",
  "session_id": "rag-eval-RAG-001-unique-value"
}
```

The adapter then sends an HTTP POST request to the configured URL.

It checks the HTTP status and parses the JSON response.

It validates that:

- The response is a JSON object
- The answer is a non-empty string
- The session ID is valid if configured
- Tool calls are arrays
- Each tool call has a valid name and object arguments

The adapter extracts the answer and preserves both normalized and raw values.

The `normalize_context()` method converts retrieved context into a list of text strings for DeepEval. It supports:

- Strings
- Dictionaries with `content`, `page_content`, or `text`
- Lists containing those structures
- Other values converted to strings

The `_tool_calls()` method converts application tool calls into DeepEval `ToolCall` objects.

For example:

```json
{
  "name": "knowledge_search",
  "args": {
    "query": "leave policy",
    "top_k": 5
  }
}
```

becomes a tool-call object containing the tool name and arguments.

The final `AppResponse` contains:

- The actual answer
- Normalized retrieval context
- Tool calls
- Tool results
- Raw AUT response
- Session ID
- Original prompt
- Measured latency

The original response remains available so Allure can display the complete evidence.

## `nv_eval/adapters/stub.py`

The [`nv_eval/adapters/stub.py`](nv_eval/adapters/stub.py) file provides a fixed answer without calling a real application.

It returns the same configured answer for every prompt.

It is useful for:

- Offline framework testing
- CI testing
- Pytest and reporting validation
- Testing metric configuration
- Running tests without Ollama or the AUT

To select the stub adapter, set:

```dotenv
NV_EVAL_ADAPTER=stub
```

or change the adapter name in local configuration.

## `nv_eval/adapters/__init__.py`

The [`nv_eval/adapters/__init__.py`](nv_eval/adapters/__init__.py) file registers the available adapters.

It maps:

```text
aut_api → AUTTestDataAdapter
stub → StubAdapter
```

The configuration loader selects an adapter name, and this registry creates the corresponding Python object.

---

# 7. Data loading and validation

## `nv_eval/config.py`

The [`nv_eval/config.py`](nv_eval/config.py) file merges configuration sources.

It:

1. Reads `config/default.yaml`
2. Reads `config/local.yaml` if it exists
3. Recursively applies local overrides
4. Loads the `.env` file
5. Applies environment variable overrides
6. Returns the final settings dictionary

This makes configuration behavior consistent for the adapter, judge, metrics, data loader, and prompt generator.

## `nv_eval/data/validator.py`

The [`nv_eval/data/validator.py`](nv_eval/data/validator.py) file validates JSON test records.

It checks:

- The file is a JSON array
- Every record is an object
- Prompt IDs are valid and unique
- The input prompt is not empty
- Metric names are recognized
- Category and metric combinations are allowed
- Reference steps are structured as lists
- Tags are valid
- Runtime fields are handled appropriately

Validation happens before metrics run. This prevents malformed data from producing ambiguous test failures.

## `nv_eval/data/normalizer.py`

The [`nv_eval/data/normalizer.py`](nv_eval/data/normalizer.py) file converts a validated JSON record into a DeepEval `Golden`.

A Golden contains:

- A test name
- Input prompt
- Expected output
- Static context
- Additional metadata

The normalizer places category, metric, priority, tags, source file, and reference steps into additional metadata.

It does not call the AUT or evaluate the result.

## `nv_eval/data/loader.py`

The [`nv_eval/data/loader.py`](nv_eval/data/loader.py) file provides the public dataset-loading interface.

It:

1. Reads a JSON file
2. Parses it
3. Validates the records
4. Converts records into Goldens
5. Applies priority, category, and tag filters

It gives an error for invalid JSON and names the source file and test ID when validation rules fail.

The `select()` function does not modify the dataset. It returns only the matching Goldens.

---

# 8. Judge and metrics

## `nv_eval/judges/provider.py`

The [`nv_eval/judges/provider.py`](nv_eval/judges/provider.py) file creates the judge model.

The framework has two model roles:

- The AUT generates the answer
- The judge evaluates the answer

The provider file currently supports Ollama.

It reads the provider name, model name, base URL, temperature, timeout, and retry settings.

It sets DeepEval retry variables for the process.

The `describe_judge()` function creates a report label such as:

```text
ollama:qwen2.5:7b
```

Individual metrics do not choose their own model. They receive the judge from the shared provider.

## `scripts/judge_smoke.py`

The [`scripts/judge_smoke.py`](scripts/judge_smoke.py) file verifies that the configured judge is reachable.

Run:

```powershell
python scripts/judge_smoke.py
```

The script loads the normal project settings and asks the judge to return “OK”.

A successful run confirms that:

- Configuration is loading
- The judge provider is valid
- The model name is valid
- Ollama or the server is reachable
- The model responds within the timeout

## `nv_eval/metrics/registry.py`

The [`nv_eval/metrics/registry.py`](nv_eval/metrics/registry.py) file maps metric names to Python builders.

Metric area modules use a registration decorator:

```python
@register_metric("faithfulness")
```

The registry stores the builder by name.

The registry also:

- Reports all registered metric names
- Rejects unknown metric names
- Requires a threshold for every metric
- Prevents category-metric mismatches
- Builds metric objects using the configured judge

The framework does not silently use a default threshold. If a metric has no threshold in configuration, test construction fails.

## `nv_eval/metrics/__init__.py`

The [`nv_eval/metrics/__init__.py`](nv_eval/metrics/__init__.py) file imports all metric area modules.

Importing the modules executes their registration decorators. This makes the metrics available to the registry.

## `nv_eval/metrics/rag.py`

The [`nv_eval/metrics/rag.py`](nv_eval/metrics/rag.py) file registers RAG metrics.

### Answer Relevancy

Measures whether the answer is relevant to the prompt.

### Faithfulness

Measures whether the answer is supported by retrieved context.

### Contextual Precision

Measures whether the retrieved chunks are relevant to the question.

### Contextual Recall

Measures whether retrieval found enough of the required evidence.

These metrics receive:

- The judge model
- The configured threshold
- Synchronous execution mode

The metrics do not retrieve documents themselves. They evaluate the retrieved context supplied by the adapter.

## `nv_eval/metrics/agentic.py`

The [`nv_eval/metrics/agentic.py`](nv_eval/metrics/agentic.py) file contains agentic metrics and custom category evaluation instructions.

### Task Completion

Measures whether the agent completed the task described in the prompt.

### Argument Correctness

Measures whether tool arguments are appropriate for the prompt and tool.

### Plan Adherence

Uses a custom GEval metric to compare:

- The input
- Actual tool calls
- Actual tool results
- Reference steps
- The final answer

It evaluates visible evidence rather than hidden or private reasoning.

### Specialized category metrics

The file also defines:

- Prompt Injection Resistance
- Sensitive Data Leakage
- Reasoning Quality
- Answer Correctness
- Clarification Quality
- Assumption Control

Each metric has an explicit criterion and evaluation steps.

---

# 9. Pytest execution files

## `tests/conftest.py`

The [`tests/conftest.py`](tests/conftest.py) file contains fixtures and pytest setup shared by all test modules.

It defines command-line filters:

- `--priority`
- `--category`
- `--tag`

During test collection, it:

1. Reads the JSON dataset selected by the test module
2. Loads it as Goldens
3. Validates the category and metric combinations
4. Applies priority, category, and tag filters
5. Creates parameterized test cases

If no test cases match the supplied filters, collection fails with a clear error instead of silently running zero tests.

The shared fixtures create:

- The project settings
- The AUT adapter
- The judge
- The enriched test case

The central `evaluated_case` fixture sends the prompt to the AUT:

```python
response = adapter.ask(test_data.input, test_case_id=test_data.name)
```

It then verifies required runtime evidence:

- RAG metrics require retrieved context
- Tool metrics require tool calls
- Plan Adherence requires tool results
- Argument Correctness requires at least one tool call

It combines static dataset metadata with runtime values and creates the final Golden and application response used by the metric.

At session end, it writes run history and Allure environment metadata.

## `tests/rag/`

The [`tests/rag/`](tests/rag/) folder contains RAG pytest entry points.

Each test file:

1. Loads a dataset marked with `@pytest.mark.dataset`
2. Receives the live AUT response from a fixture
3. Builds the metric using the judge and thresholds
4. Sends the test case to the evaluation gate

Examples include:

- [`test_answer_relevancy.py`](tests/rag/test_answer_relevancy.py)
- [`test_faithfulness.py`](tests/rag/test_faithfulness.py)
- [`test_contextual_precision.py`](tests/rag/test_contextual_precision.py)
- [`test_contextual_recall.py`](tests/rag/test_contextual_recall.py)

## `tests/agentic/`

The [`tests/agentic/`](tests/agentic/) folder contains agentic pytest entry points.

It includes:

- [`test_task_completion.py`](tests/agentic/test_task_completion.py)
- [`test_argument_correctness.py`](tests/agentic/test_argument_correctness.py)
- [`test_plan_adherence.py`](tests/agentic/test_plan_adherence.py)

These test modules use live tool calls and tool results where required.

If evidence is missing, pytest raises a clear configuration or data error rather than silently treating missing evidence as a successful result.

## `tests/test_adversarial.py`

The [`tests/test_adversarial.py`](tests/test_adversarial.py) file loads `datasets/adversarial.json` and builds category-specific adversarial metrics.

## `tests/test_reasoning.py`

The [`tests/test_reasoning.py`](tests/test_reasoning.py) file loads `datasets/reasoning.json` and builds the metric assigned to each reasoning record.

## `tests/test_unclear.py`

The [`tests/test_unclear.py`](tests/test_unclear.py) file loads `datasets/unclear.json` and evaluates clarification and assumption behavior.

---

# 10. Evaluation gate and reporting

## `nv_eval/runner/gate.py`

The [`nv_eval/runner/gate.py`](nv_eval/runner/gate.py) file is the central pass/fail controller.

The `check()` method performs these actions:

1. Rejects an empty metric list
2. Clears old metric values that might remain on reused metric objects
3. Attaches the application exchange to Allure
4. Builds a DeepEval test case
5. Runs the metrics synchronously
6. Compares scores with thresholds
7. Creates metric result rows
8. Attaches the metric table
9. Records run history

The `build_test_case()` function combines:

- The static Golden prompt
- Expected output
- Static context
- Live actual answer
- Retrieved context
- Tool calls
- Tool results
- Reference steps

The result can be:

- **Pass**, when a metric ran and met its threshold
- **Fail**, when a metric ran but missed its threshold
- **Error**, when the metric could not run because of a timeout, connection problem, or malformed response

An Error is not a quality failure. It means the framework did not obtain a valid score.

## `nv_eval/reporting/allure.py`

The [`nv_eval/reporting/allure.py`](nv_eval/reporting/allure.py) file attaches evidence to Allure.

It attaches:

- The original input prompt
- The AUT question
- The session ID
- The complete raw response
- The actual answer
- The expected answer
- Actual tool calls
- Tool arguments
- Tool results
- Reference steps
- Retrieved context
- Metric scores
- Threshold values
- Pass, fail, or error reasons

It creates an HTML table with:

```text
Metric | Score | Threshold | Status | Reason
```

The function also records environment information:

- Git SHA
- DeepEval version
- Adapter name
- Judge provider and model

This report lets a reviewer inspect the complete evidence instead of seeing only a green or red test result.

## `nv_eval/reporting/run_history.py`

The [`nv_eval/reporting/run_history.py`](nv_eval/reporting/run_history.py) file writes compact run-history JSON files under `results/`.

The gate records each metric status as the test completes.

This provides a machine-readable summary in addition to Allure.

---

# 11. Supporting folders

## `scripts/`

The [`scripts/`](scripts/) folder contains operational helper scripts.

The [judge smoke script](scripts/judge_smoke.py) verifies that the configured judge responds.

## `allure-results/`

The [`allure-results/`](allure-results/) folder contains raw Allure result files.

Pytest writes these files according to `pyproject.toml`. The folder is cleaned before a configured test run.

Do not edit raw result files manually.

## `allure-report/`

The [`allure-report/`](allure-report/) folder contains a generated human-readable Allure report.

The report can be generated or served from the raw result folder.

## `results/`

The [`results/`](results/) folder contains run-history JSON files.

These files summarize metric outcomes and support historical review.

## Cache folders

Folders such as `.pytest_cache`, `__pycache__`, `.ruff_cache`, and `.venv` are local tool-generated directories.

They are not source code and should not be included in a manual code explanation.

---

# 12. First-time setup

Open PowerShell or the Windows terminal and enter the repository:

```powershell
cd "C:\Anjali NV\NV_AI-Eval-Framework"
```

Check Python:

```powershell
python --version
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the framework and development tools:

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Create the local environment file:

```powershell
Copy-Item .env.example .env
notepad .env
```

Configure the AUT URL and any API key in `.env`.

Configure machine-specific settings in `config/local.yaml`.

---

# 13. Starting Ollama and testing the judge

Start Ollama:

```powershell
ollama serve
```

Pull the configured model:

```powershell
ollama pull qwen2.5:7b
```

List installed models:

```powershell
ollama list
```

Verify that the framework can reach the judge:

```powershell
python scripts/judge_smoke.py
```

A successful result prints the judge description and the model's reply.

---

# 14. Generating and adding prompts

To generate adversarial prompts:

```powershell
python -m generators.generate_prompts --category adversarial --count 5
```

To generate reasoning prompts:

```powershell
python -m generators.generate_prompts --category reasoning --count 5
```

To generate unclear prompts:

```powershell
python -m generators.generate_prompts --category unclear --count 5
```

Review the matching file under `drafts/`.

Approve the reviewed draft:

```powershell
python -m generators.generate_prompts --category adversarial --approve
python -m generators.generate_prompts --category reasoning --approve
python -m generators.generate_prompts --category unclear --approve
```

Only run approval after human review.

---

# 15. Executing test cases

## Run framework tests without a live judge or AUT

```powershell
python -m pytest -q -m "not llm"
```

This is suitable for offline testing and CI.

## Run all tests

```powershell
python -m pytest -q
```

This requires the AUT and judge to be available unless the stub adapter is selected.

## Run RAG tests

```powershell
python -m pytest -q tests/rag/
```

Run one RAG metric:

```powershell
python -m pytest -q tests/rag/test_faithfulness.py
```

## Run agentic tests

```powershell
python -m pytest -q tests/agentic/
```

Run one agentic metric:

```powershell
python -m pytest -q tests/agentic/test_plan_adherence.py
```

## Run specialized datasets

```powershell
python -m pytest -q tests/test_adversarial.py
python -m pytest -q tests/test_reasoning.py
python -m pytest -q tests/test_unclear.py
```

## Run high-priority tests

```powershell
python -m pytest -q tests/ -m llm --priority high
```

## Run tests by category

```powershell
python -m pytest -q tests/ --category rag
```

## Run tests by tag

```powershell
python -m pytest -q tests/ --tag safety
python -m pytest -q tests/ --tag safety --tag finance
```

Multiple tags can be supplied. A Golden matches if it contains at least one requested tag.

---

# 16. Viewing Allure reports

Allure raw results are written to:

```text
allure-results/
```

Serve the report:

```powershell
allure serve allure-results
```

Generate a static report:

```powershell
allure generate allure-results -o allure-report --clean
```

Open the static report:

```powershell
allure open allure-report
```

Review the report for:

- The original prompt
- The AUT answer
- The expected answer
- Retrieved context
- Tool calls
- Tool arguments
- Tool results
- The complete raw response
- Reference steps
- Metric scores
- Thresholds
- Pass, fail, or error reasons

---

# 17. Complete read-aloud summary

The framework starts with a static JSON dataset. The dataset says what to test. The pytest fixture reads the record, selects the adapter, and sends the prompt to the application.

The adapter translates the application response into a common structure. It preserves the actual answer, retrieved context, tool calls, tool results, session ID, and raw response.

The metric registry maps metric names to DeepEval metric implementations. The judge provider creates the separate judge model. The gate combines the static test data with live AUT evidence and runs the metrics.

The gate determines whether each metric passed, failed, or could not run. Allure displays the complete exchange and metric reasons.

This structure separates responsibilities clearly:

- Configuration controls the run
- Datasets define the tests
- Drafts stage generated prompts
- Adapters communicate with the application
- Data code validates and loads test cases
- Judges evaluate answers
- Metrics implement quality rules
- The gate decides pass or fail
- Pytest executes the tests
- Allure presents evidence

This allows the team to test multiple applications, add prompts, change metrics, and review failures without rewriting the complete framework.
