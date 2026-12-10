# Learning notebooks

Start with either version of notebook 01 to send a question to a language model and inspect its reply. Run both versions if you want to compare a local model with a hosted API. Then use notebook 02 to see how a model can request a Python tool and adapt its next call to the result.

| Notebook | What you will do |
| --- | --- |
| [01 — First call with LM Studio](01_first_llm_call_lmstudio.ipynb) | Connect to a local model, send a chat request, and inspect the answer, finish reason, and token usage. |
| [01 — First call with the Google Gemini API](01_first_llm_call_googleAPI.ipynb) | Run the same exercise through Google's API using an API key loaded from `.env`. |
| [02 — Tool calling with LM Studio](02_tool_calling.ipynb) | Build a course-search assistant with native tool calling. First search by title, then let the model broaden the search by changing a tool parameter after an empty result. |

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

## LM Studio setup

Use this setup for the LM Studio version of notebook 01 and for notebook 02.

1. Load a chat model in LM Studio (e.g. `gemma-4-e4b`). For notebook 02, choose a model that supports tool calling.
2. Start the server on port 1234 from the **Model Server** tab.
3. Check the model ID you selected and copy it into the notebook's `MODEL` variable.


## Google Gemini API setup

1. Create or copy an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy the repository's [`.env.example`](../.env.example) to `.env` at the repository root and replace the placeholder with your key.

   ```dotenv
   GEMINI_API_KEY=your_api_key_here
   ```

3. Run the Google version of notebook 01. If needed, set `MODEL` to an available chat model ID printed by the setup cell.

