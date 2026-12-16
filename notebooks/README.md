# Learning notebooks

Choose one of the three versions of notebook 01 to send a question to a language model and inspect its reply. To compare local and hosted models, run the same question in more than one version.

Notebook 02 uses [Albert](#albert-api-dinum) by default. To use [LM Studio](#run-a-model-locally-with-lm-studio) instead, set `USE_ALBERT = False` in step 2 and choose a local model that supports tool calling.

| Notebook | What you will do |
| --- | --- |
| [01 — First call with LM Studio](01_first_llm_call_lmstudio.ipynb) | Connect to a local model, send a chat request, and inspect the answer, finish reason, and token usage. |
| [01 — First call with the Albert API (DINUM)](01_first_llm_call_albertAPI.ipynb) | List available models and send a chat request using the API key provided by your teacher. |
| [01 — First call with the Google Gemini API](01_first_llm_call_googleAPI.ipynb) | Run the same exercise through Google's API using an API key loaded from `.env`. |
| [02 — Tool calling](02_tool_calling.ipynb) | Build a course-search assistant with native tool calling. First search by title, then let the model broaden the search by changing a tool parameter after an empty result. |

## Python setup

From the repository root, create a virtual environment and start JupyterLab. These commands use the macOS and Linux activation path.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name agentic-ml --display-name "Python (Agentic ML)"
jupyter lab
```

Open the notebook and select the kernel from this environment in JupyterLab or VS Code.

## Run a model locally with LM Studio

Use this setup for the LM Studio version of notebook 01 and for running notebook 02 locally.

1. Load a chat model in LM Studio (e.g. `gemma-4-e4b`). For notebook 02, choose a model that supports tool calling.
2. Start the server on port 1234 from the **Model Server** tab.
3. Check the model ID you selected and copy it into the notebook's `MODEL` variable.

## Use a hosted API

If you don't already have a `.env` file at the repository root, copy [`.env.example`](../.env.example) to `.env`. Replace only the placeholder for your chosen provider. Keep your keys out of notebooks and version control.

### Albert API (DINUM)

Your teacher will give you an API key. Set `ALBERT_API_KEY` in `.env`, then open the [Albert notebook](01_first_llm_call_albertAPI.ipynb).

Leave `MODEL = None` to select the first available text generation model automatically. To try another model, replace `None` with its exact ID in quotes and rerun the setup cell. Check the [available models and usage limits](https://ia.numerique.gouv.fr/outils-ia/albert-api/tarifs-et-limites/).

### Google Gemini API

Create or copy an API key in [Google AI Studio](https://aistudio.google.com/apikey). Set `GEMINI_API_KEY` in `.env`, then open the [Gemini notebook](01_first_llm_call_googleAPI.ipynb).

If the default model is unavailable, set `MODEL` to a chat model ID printed by the setup cell and rerun it.
