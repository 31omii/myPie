# myPie

myPie is a Python coding assistant that runs in your terminal. Ask a question about the project in your current directory and myPie can search the code, read files, and stream an answer. When a task needs a shell command, myPie shows the command and asks for approval before running it.

```console
$ mypie -p "Read pyproject.toml. What function does the mypie command start? Reply with just its name."
```

## Getting started

Use Python 3.10 or newer. On Windows, install Git for Windows to use the Bash tool. From the myPie checkout, run the following in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Create a local `.env` file beside `pyproject.toml` and add your OpenRouter key. You can also set the environment variable directly. Git ignores the local `.env` file.

```dotenv
OPENROUTER_API_KEY=your-key-here
```

The default is NVIDIA Nemotron 3 Ultra on OpenRouter's free endpoint, `nvidia/nemotron-3-ultra-550b-a55b:free`. myPie also accepts `--model nvidia/nemotron-3-ultra:free` as shorthand. The Anthropic, Anthropic-compatible, and Groq routes are available via `--provider` with their respective API keys.

## Using myPie

Run the command from the project you want to explore. Each invocation starts a new conversation.

```powershell
mypie -p "Show me the top-level folders and explain what each contains."
mypie -p "Find where the CLI handles --max-turns and explain what happens at the limit."
mypie -p "Run the test suite and summarize any failures."
```

myPie streams the model's text directly. Each model turn ends with one summary line.

```text
  provider ... model ... input tokens ... output tokens ... stop reason
```

A `toolUse` turn prints the tool name, then its result line count or error message. The next turn can use that result. A completed answer ends with `stop`. If the output budget is exhausted, the summary shows `length`. Run `mypie -p "Say hello"` for a single-turn example. The same transcript goes to stdout when you redirect the command to a file.

## How it works

The CLI sends the prompt and available tool definitions to the selected model. When the model requests a tool, myPie executes it locally, attaches its result to the conversation, and asks the model to continue. This lets one answer depend on several steps, such as finding a function, reading its implementation, and checking a related test. A run allows up to 20 model turns by default. Each model turn requests up to 10,000 output tokens. Edit `DEFAULT_MAX_TOKENS` in `src/main.py` to change the project default, or pass `--max-tokens` for one run.

| Tool | What it does |
| --- | --- |
| `ls` | Lists files and directories in the project. |
| `find` | Locates paths by name, glob, or regular expression. |
| `grep` | Searches text and returns matching paths and line numbers. |
| `stat` | Reports a path's type and metadata. |
| `read` | Reads a UTF-8 text file. |
| `bash` | Runs an approved command and returns its output and exit status. |

File navigation excludes private environment files. Bash commands run with your account's permissions. The approval prompt shows the working directory, timeout, and command so you can review what output will be sent to the model.

## Project layout

```text
src/
  main.py       CLI arguments, configuration, and terminal output
  types.py      Shared message, tool, and provider types
  agent/        Model and tool execution loop
  providers/    OpenRouter, Anthropic, and Groq adapters and routing
  tools/        File navigation, text search, and Bash execution
bin/mypie.py    Launcher for running from the checkout
tests/          CLI output and token-usage regression tests
pyproject.toml  Package configuration and mypie command entry point
```
