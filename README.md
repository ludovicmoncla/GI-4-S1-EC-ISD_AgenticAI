# GI-4-S1-EC-ISD — Agentic AI for Machine Learning

This repository contains the project files for the Data Science course of 4GI
at INSA Lyon.

In this project, you will build an **LLM-based agent that helps configure and
compare machine-learning models**. The agent will not train models itself. It
will interact with a controlled experiment environment, observe the results of
previous experiments, and decide which model configuration to test next.

The application domain is predictive maintenance: given measurements from an
industrial machine, the objective is to predict whether a failure is likely to
occur.

## Academic Integrity and Use of Generative AI

The use of a Large Language Model is an integral part of this project. You may
use a local model through LM Studio or Ollama, or a model exposed through an
authorized API.

You remain responsible for every element submitted. In particular, you must:

- understand and be able to explain your code and experimental choices;
- keep a complete trace of the actions proposed by the agent;
- identify the model, provider, prompts, and generation parameters used;
- never commit API keys, credentials, or other secrets;
- clearly disclose any additional use of generative AI in your report.

Code or analyses copied from another group are not permitted.

## 1. Objective

The project investigates the following question:

> Can an LLM-based agent find useful hyperparameters for a machine-learning
> model under a limited experiment budget, and how does it compare with a
> conventional search strategy?

You will implement an agent that selects configurations for two classifiers
already introduced in class:

- logistic regression;
- K-nearest neighbors (KNN).

The agent must use the results of previous experiments to choose its next
action. Generating a list of configurations once and then running them all is
therefore **not** considered an agentic pipeline.

At the end of the project, your system must recommend one configuration and
explain its decision using experimental evidence.

## 2. Expected Agentic Pipeline

Your implementation must separate the LLM from the machine-learning execution
environment.

```mermaid
flowchart LR
    A[Dataset profile and objective] --> B[LLM agent]
    H[Experiment history] --> B
    B -->|structured action| V[Validator]
    V -->|valid configuration| T[Experiment tool]
    V -->|validation error| B
    T -->|cross-validation results| H
    B -->|stop and recommend| R[Final configuration]
    R --> E[Finalist evaluated once on test set]
```

The LLM may only request calls to tools that you implement. It must not execute
arbitrary Python code, shell commands, `eval`, or `exec`.

At minimum, the environment must provide the following capabilities:

1. `describe_dataset()` returns useful metadata, feature information, and class
   distribution without exposing the test set.
2. `run_experiment(configuration)` validates a configuration, builds the
   preprocessing and model pipeline, performs cross-validation on the training
   set, and returns metrics and execution time.
3. `get_experiment_history()` returns all configurations already evaluated and
   their results.
4. `finish(recommendation)` ends the search and records the agent's selected
   configuration and justification.

Each action must use a documented structured format, such as JSON or native
function/tool calling. Invalid parameters must be rejected by a deterministic
validator and returned to the agent as an observation.

An example action could look like this:

```json
{
  "action": "run_experiment",
  "model": "knn",
  "parameters": {
    "n_neighbors": 15,
    "weights": "distance",
    "p": 2
  },
  "hypothesis": "A larger neighborhood may reduce the variance observed in the previous run."
}
```

You may implement the loop directly in Python. The use of an agent framework is
optional and must not hide the experiment logic or the execution trace.

## 3. Dataset

You will use the
[AI4I 2020 Predictive Maintenance dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
from the UCI Machine Learning Repository.

The dataset contains 10,000 observations designed to reflect industrial
predictive-maintenance data. For each observation, it provides a product type,
air and process temperatures, rotational speed, torque, tool wear, and a binary
machine-failure target.

Your prediction target is `Machine failure`. The permitted predictors are:

- `Type`;
- `Air temperature [K]`;
- `Process temperature [K]`;
- `Rotational speed [rpm]`;
- `Torque [Nm]`;
- `Tool wear [min]`.

Do not use `UDI`, `Product ID`, or the failure-mode indicators `TWF`, `HDF`,
`PWF`, `OSF`, and `RNF` as predictors. The identifiers do not describe the
machine state, and the failure-mode indicators directly define the target and
would introduce target leakage.

The dataset is available under the Creative Commons Attribution 4.0 license.
You may download it directly or use the `ucimlrepo` Python package with dataset
identifier `601`.

### 3.1. Fixed data protocol

To make results comparable and to protect the final evaluation:

1. create one stratified 80/20 train-test split with `random_state=42`;
2. keep the test set inaccessible to the agent and to the experiment tool;
3. use a shuffled, stratified 5-fold cross-validation on the training set with
   `random_state=42`;
4. fit all preprocessing operations inside a scikit-learn `Pipeline` or
   `ColumnTransformer`;
5. evaluate each search strategy's single preselected finalist exactly once on
   the test set, after all model selection is complete.

Numerical features must be scaled. The categorical `Type` feature must be
encoded without using information from validation or test folds.

## 4. Search Space and Objective

The positive failure class is uncommon. Consequently, accuracy alone is not an
appropriate optimization objective: a model can obtain high accuracy while
missing most failures.

Your primary selection metric is the **F2 score** of the failure class, which
places more importance on recall than on precision. For every experiment, also
record:

- precision and recall for the failure class;
- balanced accuracy;
- training score and validation score;
- mean and standard deviation across folds;
- fit and evaluation time.

You must support at least the following search space:

| Model | Hyperparameter | Allowed values |
| --- | --- | --- |
| Logistic regression | `C` | real value in `[10^-3, 10^3]`, preferably sampled on a logarithmic scale |
| Logistic regression | `penalty` | `l1` or `l2` |
| Logistic regression | `class_weight` | `null` or `balanced` |
| KNN | `n_neighbors` | integer in `[1, 99]` |
| KNN | `weights` | `uniform` or `distance` |
| KNN | `p` | `1` or `2` |

Use a solver compatible with both logistic-regression penalties and set a
sufficiently large fixed `max_iter`. Fixed implementation parameters do not
count as hyperparameters selected by the agent.

The agent has a maximum budget of **12 valid experiments**. Its first two
experiments must establish one default baseline for each model. It must explore
both model families before making a recommendation. Failed or invalid actions
do not consume the experiment budget, but their number must be reported and the
agent must stop after three consecutive invalid actions.

## 5. LLM Access

Your system must support at least one of the options below. Work through the
[learning notebooks](notebooks/) in numerical order before implementing the
full project. For notebook 01, choose the version for your provider.

Your provider-specific code must be isolated behind a small common interface so
that changing provider does not change the agent loop or experiment code. A
model without reliable native tool calling may instead return JSON that is
validated by your program.

For reproducibility, record the provider, exact model identifier, temperature,
prompt, and any relevant generation parameters. Do not assume that two runs of
an LLM are identical, even when the temperature is zero.

### 5.1. Run a model locally

#### LM Studio

[LM Studio](https://lmstudio.ai/docs/developer/core/server) can serve a local
model through an OpenAI-compatible HTTP API. Its default local base URL is
`http://localhost:1234/v1`. Try the [LM Studio notebook](notebooks/01_first_llm_call_lmstudio.ipynb).

#### Ollama

[Ollama](https://docs.ollama.com/api/openai-compatibility) can also serve local
models through an OpenAI-compatible endpoint. Its default local base URL is
`http://localhost:11434/v1`.

### 5.2. Use a hosted API

If you don't already have a `.env` file at the repository root, copy
[`.env.example`](.env.example) to `.env`. Set the key for your chosen provider
and keep `.env` out of version control.

#### Albert API (DINUM)

Your teacher will give you an Albert API key. Set `ALBERT_API_KEY` in `.env`
and follow the [Albert notebook](notebooks/01_first_llm_call_albertAPI.ipynb)
to send your first request with the OpenAI Python client. The base URL is
`https://albert.api.etalab.gouv.fr/v1`. See the
[available models and usage limits](https://ia.numerique.gouv.fr/outils-ia/albert-api/tarifs-et-limites/).

#### Google Gemini API

Set `GEMINI_API_KEY` in `.env`. The
[Gemini notebook](notebooks/01_first_llm_call_googleAPI.ipynb) uses the OpenAI
Python client. You can also use the official `google-genai` package with the
[Google Gemini API](https://aistudio.google.com/docs/get-started).

## 6. Guided Roadmap

This section explains **how** to progress through the project. The schedule in
[Section 7](#7-suggested-four-session-schedule) suggests **when** to do each
part. Do not start with the complete agent: first make each deterministic ML
component work independently, then connect it to the LLM.

For a first introduction, execute the four
[learning notebooks](notebooks/README.md) in numerical order. The expected
progression is:

`data -> ML pipeline -> experiment tool -> LLM call -> tool call -> agent loop`

### Step 1 — Set up the environment and run the first notebook

**Goal:** obtain a working Python environment before modifying any code.

1. Clone or download the repository and open a terminal at its root.
2. Create and activate a virtual environment.
3. Install the dependencies required by the learning notebooks.
4. Start Jupyter and execute
   [`01_data_and_ml_baselines.ipynb`](notebooks/01_data_and_ml_baselines.ipynb)
   from top to bottom.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

**Checkpoint:** the notebook kernel uses `.venv`, all imports succeed, and the
first dataset rows are displayed.

**Help:** [notebook instructions](notebooks/README.md),
[Python virtual environments](https://docs.python.org/3/library/venv.html), and
[installing a requirements file with pip](https://pip.pypa.io/en/stable/user_guide/#requirements-files).

### Step 2 — Understand the data and protect the test set

**Goal:** understand the industrial prediction problem and establish a
reproducible experimental protocol.

1. Load the AI4I dataset and display its shape, column types, missing values,
   descriptive statistics, and target distribution.
2. Identify the identifier columns and variables that reveal the target. Remove
   them from the explanatory variables and justify every exclusion.
3. Create the fixed stratified train-test split required in
   [the fixed data protocol](#31-fixed-data-protocol).
4. Keep the test set untouched until Step 10. Exploration, preprocessing
   choices, cross-validation, and hyperparameter selection use the training set
   only.

**Checkpoint:** your report contains a small data dictionary, the failure rate,
the excluded columns with their justification, and the split seed or saved
indices.

**Common pitfall:** using a failure-mode column to predict `Machine failure`
would produce an excellent but meaningless score because the answer is already
encoded in the inputs.

**Help:** [AI4I dataset description](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset),
[`01_data_and_ml_baselines.ipynb`](notebooks/01_data_and_ml_baselines.ipynb),
[pandas getting started](https://pandas.pydata.org/docs/getting_started/index.html),
[`train_test_split`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html),
and [scikit-learn's data-leakage guide](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

### Step 3 — Build trustworthy ML baselines

**Goal:** evaluate default logistic-regression and KNN models before asking an
LLM to select hyperparameters.

1. Put every learned transformation inside a scikit-learn `Pipeline`. In
   particular, fit scaling and categorical encoding on training folds only.
2. Define one default logistic-regression configuration and one default KNN
   configuration.
3. Evaluate both configurations with the required five-fold stratified
   cross-validation.
4. Report accuracy, balanced accuracy, precision, recall, and F2. Explain why
   F2 gives more importance to recall in this predictive-maintenance problem.

**Checkpoint:** running the same code twice with the same seeds produces the
same baseline table, and no test-set value has been used.

**Help:** [`01_data_and_ml_baselines.ipynb`](notebooks/01_data_and_ml_baselines.ipynb),
[`Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html),
[`ColumnTransformer`](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html),
[`LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
[`KNeighborsClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html),
and [`fbeta_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html).

### Step 4 — Implement and test the experiment tool

**Goal:** provide one reliable function that the future agent can use to
evaluate a proposed configuration.

The function should accept a structured configuration, for example:

```python
{
    "model": "knn",
    "hyperparameters": {"n_neighbors": 7, "weights": "distance", "p": 2}
}
```

It should then:

1. validate the model name, parameter names, types, and allowed ranges;
2. reject duplicate configurations;
3. build the complete preprocessing and model pipeline;
4. run the fixed five-fold `StratifiedKFold` evaluation;
5. return a JSON-serializable observation containing the configuration,
   validation metrics, dispersion, duration, and any warning or error.

Write direct Python tests for valid, invalid, and duplicate configurations.
This tool must work **without LM Studio and without an LLM** before continuing.

**Checkpoint:** a manual call returns a result dictionary, invalid input causes
a controlled error, and rerunning a configuration does not silently consume a
new experiment.

**Help:**
[`cross_validate`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html),
[`StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html),
[`make_scorer`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.make_scorer.html),
and [Python unit testing](https://docs.python.org/3/library/unittest.html).

### Step 5 — Make one simple LLM request

**Goal:** verify the connection to the selected provider separately from the
agent and ML code.

For LM Studio, load a model, start the local server, and run
[`02_first_lmstudio_call.ipynb`](notebooks/02_first_lmstudio_call.ipynb). First
ask for a short text response. Record the exact model identifier returned by
the server rather than assuming its name.

**Checkpoint:** the notebook receives and displays a response, and connection
errors are reported with an actionable message rather than a long unexplained
traceback.

**Help:** [first-call notebook](notebooks/02_first_lmstudio_call.ipynb),
[LM Studio local server](https://lmstudio.ai/docs/developer/core/server),
[OpenAI-compatible endpoints](https://lmstudio.ai/docs/developer/openai-compat),
and [Gemma 4 E4B model page](https://lmstudio.ai/models/google/gemma-4-e4b).

### Step 6 — Give structured tools to the LLM

**Goal:** let the model select an allowed action while keeping all execution
under the control of Python.

1. Define a JSON schema for each action: inspect the dataset, read experiment
   history, run an experiment, and finish with a recommendation.
2. Send the schemas with the conversation to the LLM.
3. Validate the returned tool name and arguments against an allow-list and the
   schema. Never execute arbitrary code returned by the model and never use
   `eval`.
4. Execute the corresponding local Python function.
5. append its result to the conversation as a `tool` observation.

Start with the harmless demonstration in
[`03_lmstudio_tool_calling.ipynb`](notebooks/03_lmstudio_tool_calling.ipynb),
then replace its example tool with your own experiment tools.

**Checkpoint:** the model requests a tool, Python validates and executes it,
and the model receives the result before producing its next decision.

**Help:** [tool-calling notebook](notebooks/03_lmstudio_tool_calling.ipynb),
[LM Studio tool use](https://lmstudio.ai/docs/developer/openai-compat/tools),
[Python `json` module](https://docs.python.org/3/library/json.html), and
[JSON Schema introduction](https://json-schema.org/learn/getting-started-step-by-step).

### Step 7 — Assemble the agentic loop

**Goal:** create a genuine perceive-decide-act-observe loop rather than asking
the LLM for a static list of configurations.

At each iteration, the program should:

1. **perceive:** give the LLM the objective, search space, remaining budget,
   experiment history, and last observation;
2. **decide:** receive exactly one structured tool call;
3. **act:** validate it and run the selected local tool;
4. **observe:** store the result and return it to the LLM so that its next
   choice can depend on measured evidence.

Before free exploration, execute the two mandatory default baselines. Then
enforce the total budget of 12 valid experiments, exploration of both model
families, duplicate detection, and the stop after three consecutive invalid
actions. The `finish` action must contain the selected configuration and a
justification based on the observed history.

**Checkpoint:** changing an experiment result changes the information available
for the next decision; the LLM is therefore controlling the search
interactively, not generating the entire plan in advance.

**Help:**
[`04_minimal_agentic_search.ipynb`](notebooks/04_minimal_agentic_search.ipynb),
[the required agentic pipeline and available tools](#2-expected-agentic-pipeline).

### Step 8 — Run the 12-experiment campaign and save a complete trace

**Goal:** make the run reproducible, inspectable, and debuggable.

Save at least the provider, exact model, temperature, system prompt, timestamps,
raw tool calls, validated arguments, observations, errors, experiment counter,
remaining budget, and final recommendation. JSON Lines is a convenient format:
one event dictionary per line. Do not send the protected test-set results to
the agent.

**Checkpoint:** another group member can inspect the trace, reconstruct the
sequence of decisions, and identify why the selected configuration was chosen.

**Help:** [Python logging cookbook](https://docs.python.org/3/howto/logging-cookbook.html),
[`json`](https://docs.python.org/3/library/json.html), and
[`pathlib`](https://docs.python.org/3/library/pathlib.html).

### Step 9 — Build the non-agentic comparison

**Goal:** determine whether the agent's adaptive choices are competitive with
a conventional search under a fair budget.

Implement a randomized search of exactly 12 valid configurations. It must use
the same search space, training data, folds, preprocessing, seeds, and primary
F2 metric as the agent. Run it independently: it must not reuse knowledge from
the agent's trace.

**Checkpoint:** the agentic and randomized searches differ only in the strategy
used to choose the next configuration.

**Help:**
[`RandomizedSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
and [scikit-learn model-selection guidance](https://scikit-learn.org/stable/modules/grid_search.html#randomized-parameter-search).

### Step 10 — Perform the final evaluation and critical analysis

**Goal:** compare the methods once, fairly, on data that played no role in
model selection.

1. Freeze the agent-selected, randomized-search, and default configurations.
2. Refit each selected pipeline on the complete training set.
3. Evaluate each one once on the untouched test set.
4. Report the required metrics and confusion matrices.
5. Plot best validation F2 versus experiment number for both search strategies.
6. Discuss not only the winning score, but also variance, runtime, invalid or
   repeated actions, model-family exploration, and examples of good and poor
   agent decisions.

**Checkpoint:** the report distinguishes cross-validation results used for
selection from final test results used only for comparison, and makes no claim
that is unsupported by the saved trace or result tables.

**Help:**
[`confusion_matrix`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html),
[`classification_report`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html),
[Matplotlib quick start](https://matplotlib.org/stable/users/explain/quick_start.html),
and [the required analyses](#8-required-experiments).

## 7. Suggested Four-Session Schedule

The project is organized into four supervised sessions of four hours. The
following schedule is indicative: groups may adapt it to their organization,
provided that they respect the experimental protocol and final requirements.
Personal work between sessions is expected, in particular to consolidate code,
run longer experiments, and prepare the report.

### Session 1 — Understand the problem and establish ML baselines

**Objectives:** understand the industrial problem, make the data protocol
reproducible, and obtain trustworthy non-agentic reference results.

Suggested tasks:

1. Set up the repository, Python environment, dependencies, and group workflow.
2. Load the dataset and examine its variables, distributions, units, and class
   imbalance.
3. Identify identifiers and target-leakage variables that must be excluded.
4. Create the fixed stratified train-test split. Store only the indices or the
   random seed, not a modified copy of the dataset.
5. Build a leakage-safe preprocessing pipeline for numerical and categorical
   variables.
6. Train the default logistic-regression and KNN baselines using only the
   training set and cross-validation.
7. Compare accuracy, balanced accuracy, precision, recall, and F2 score.

**Suggested end-of-session checkpoint:** a reproducible data-loading and
preprocessing pipeline, a protected test set, a baseline-results table, and a
short written explanation of the selected metric and excluded variables.

**Possible personal work before Session 2:** clean the exploratory analysis,
factorize common evaluation code, add basic tests, and document how to reproduce
the baseline results.

### Session 2 — Build the experiment environment and one agent step

**Objectives:** create reliable tools around the ML pipeline and establish a
structured interaction with an LLM.

Suggested tasks:

1. Specify the allowed agent actions and their JSON schemas or tool definitions.
2. Implement `describe_dataset()`, `run_experiment()`,
   `get_experiment_history()`, and `finish()` independently of the LLM.
3. Add deterministic validation of model names, types, ranges, and compatible
   hyperparameters.
4. Ensure that one experiment returns all required cross-validation metrics,
   variability estimates, and timing information without accessing the test
   set.
5. Test valid, invalid, boundary, and duplicate configurations.
6. Connect one LLM provider and obtain a valid structured action.
7. Execute one complete cycle: prompt, action validation, experiment, result
   observation, and trace persistence.

**Suggested end-of-session checkpoint:** the experiment environment works
without an LLM, one LLM-driven action can be executed safely, and every input,
output, error, and result is recorded in a machine-readable trace.

**Possible personal work before Session 3:** finalize the provider abstraction,
improve error handling and prompts, and assemble the full loop without running
the final experiment campaign.

### Session 3 — Run and compare the search strategies

**Objectives:** complete the agentic loop, collect experimental evidence, and
compare the agent with a conventional method under the same budget.

Suggested tasks:

1. Implement memory, best-result tracking, the 12-experiment budget, duplicate
   detection, and all stopping conditions.
2. Verify that each new proposal receives the relevant experiment history and
   can react to previous observations.
3. Run the complete agentic search and preserve its raw trace.
4. Implement and run the randomized-search baseline with the same search space,
   folds, metric, and budget.
5. Check that neither strategy has accessed the test set.
6. Produce preliminary comparison tables and a best-score-versus-budget plot.
7. Inspect several decisions and identify useful, ineffective, malformed, or
   repeated actions.

**Suggested end-of-session checkpoint:** one complete agent trace, one fair
randomized-search run, selected finalist configurations frozen for both
strategies, and preliminary figures based only on training and
cross-validation results.

**Possible personal work before Session 4:** run the chosen additional
investigation, repeat any stochastic experiment required for the analysis, and
draft the method and implementation sections of the report. The test set must
remain untouched.

### Session 4 — Final evaluation, analysis, and reproducibility

**Objectives:** evaluate the frozen choices, interpret the results critically,
and produce a reproducible final submission.

Suggested tasks:

1. Confirm that prompts, traces, configurations, figures, and random seeds have
   been saved before opening the test set.
2. Fit each strategy's preselected finalist on the complete training set and
   evaluate it once on the test set.
3. Compare default, cross-validation, and final test results without using the
   test result to select a new configuration.
4. Complete the analysis of search dynamics, generalization, invalid actions,
   runtime, LLM usage, and the additional investigation.
5. Discuss whether the evidence supports the agent's recommendation and where
   randomized search performs better or worse.
6. Test the installation and execution instructions from a clean environment or
   through a review by another group member.
7. Finalize the report, figures, repository documentation, contribution
   statement, and secret/large-file checks.

**Suggested end-of-session checkpoint:** a complete repository and report from
which another student can reproduce the main results, including the exact
traces supporting the conclusions.

## 8. Required Experiments

### 8.1. Default models

Evaluate the default logistic-regression and KNN configurations. Discuss the
difference between accuracy, recall, and F2 score in the presence of class
imbalance.

### 8.2. Agent versus randomized search

Compare the agentic search with a randomized search under the same experiment
budget. Report the best cross-validation score, final test score, runtime, and
number of evaluated configurations.

The comparison must use exactly the same data split and cross-validation folds.
Do not claim that the agent is superior unless the reported evidence supports
that conclusion.

### 8.3. Search dynamics

Plot the best cross-validation F2 score found as a function of the number of
experiments. Use the trace to explain at least three decisions made by the
agent: what it observed, what it changed, and whether the change helped.

### 8.4. Generalization and overfitting

Compare training, cross-validation, and final test results. Discuss whether the
agent may itself overfit the validation procedure after repeatedly observing
cross-validation scores.

### 8.5. Agent reliability

Report malformed outputs, invalid configurations, repeated experiments, and
premature stopping. Explain how your validator and stopping conditions keep the
pipeline safe and finite.

### 8.6. Additional investigation

Complete at least one of the following:

- repeat the agentic search three times and study its stability;
- compare two LLMs or two LLM providers;
- perform an ablation without experiment history and measure its effect;
- compare two prompts while keeping the model and experiment budget fixed;
- add decision-threshold tuning without using the test set;
- use K-means to model normal operating regimes and evaluate a distance-to-
  centroid feature, taking care to fit K-means inside each training fold.

## 9. Expected Results and Discussion

Your analysis must go beyond reporting the highest score. It should address:

- why the selected metric reflects the predictive-maintenance objective;
- the influence of scaling, class imbalance, and each important
  hyperparameter;
- evidence of underfitting or overfitting;
- whether the LLM actually reacted to observations or merely explored at
  random;
- the fairness and limitations of the comparison with randomized search;
- the computational and API cost of the agentic approach;
- failure cases, reproducibility limits, and possible improvements.

A negative result is acceptable: a carefully evaluated agent that does not
outperform randomized search is more informative than an unsupported claim of
success.

## 10. Deliverables

Submit a Git repository containing:

- commented source code and/or notebooks;
- a `README.md` with installation and execution instructions;
- a dependency file (`requirements.txt` or `pyproject.toml`);
- an example environment file without secrets;
- the exact system prompt and tool/action schemas;
- machine-readable traces for the reported agent runs;
- tables and figures comparing all required experiments;
- a short technical report of 4–6 pages.

The report must be understandable without running the code. It must state the
contribution of each group member and provide the dataset citation.

Do not commit API keys, model files, virtual environments, generated caches, or
large duplicated datasets.

## 11. Assessment Guidelines

| Criterion | Weight |
| --- | ---: |
| Data analysis, leakage prevention, and ML baselines | 20% |
| Agent architecture, tools, validation, memory, and traceability | 30% |
| Experimental protocol and fair baseline comparison | 20% |
| Results, visualizations, and critical discussion | 20% |
| Reproducibility, code quality, and documentation | 10% |

## References

- S. Matzka, “Explainable Artificial Intelligence for Predictive Maintenance
  Applications,” *Third International Conference on Artificial Intelligence for
  Industries*, 2020.
- AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository,
  DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C).
- [scikit-learn documentation: tuning hyperparameters](https://scikit-learn.org/stable/modules/grid_search.html).
