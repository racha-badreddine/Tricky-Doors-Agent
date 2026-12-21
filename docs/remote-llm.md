# Sharing the LLM (B2) from one laptop

B2's router calls an OpenAI-compatible LLM (Ollama with `qwen2.5:7b-instruct`). A teammate without a GPU can use
the Ollama of another laptop through a Cloudflare quick tunnel; nothing in the configs changes.

## On the laptop with Ollama (the host)

```powershell
ollama pull qwen2.5:7b-instruct        # once
.\scripts\share_llm.ps1                # downloads cloudflared once, checks Ollama and the model, opens the tunnel
```

It prints the line to send, e.g. `$env:TD_LLM_URL = "https://abc-def.trycloudflare.com/v1"`.
Keep that window open (and the laptop awake and online) during the teammate's run; Ctrl+C closes the tunnel.
The URL has no password: send it only to the team, close it after the tests.

## On the teammate's laptop

```powershell
$env:TD_LLM_URL = "https://abc-def.trycloudflare.com/v1"
tricky-doors --config configs/live_phone_b2.yaml --run --judge --note "B2, LLM from Racha's laptop"
```

`TD_LLM_URL` overrides `llm.options.base_url` (a bare `https://host` gets `/v1` added). The run's preflight
checks it before the first tap: `preflight : llm: LLM server https://...trycloudflare.com/v1: qwen2.5:7b-instruct ready`.
Without the variable, the config's `http://localhost:11434/v1` is used (Ollama on the same laptop).

Speed: one call with reasoning is ~5-8 s on an RTX 4060; the tunnel adds well under a second. B2 asks the LLM
only when several skills could act after something happened (17 calls in 84 steps on 18 Dec).

## A bigger model on a Colab T4 (`notebooks/colab_llm_server.ipynb`)

The laptop's 8 GB GPU holds the 7B model at most. A teammate (or a second Google account) can run
`qwen2.5:14b-instruct` on a free Colab T4:

1. Open the notebook in Colab, *Runtime → Change runtime type → T4 GPU*, **Run all** (5-8 min: Ollama install
   and a ~9 GB download).
2. The last setup cell prints three lines; paste them in the agent's PowerShell before `tricky-doors ...`:

```powershell
$env:TD_LLM_URL = "https://abc-def.trycloudflare.com/v1"
$env:TD_LLM_KEY = "<token>"            # the notebook's token check rejects requests without it
$env:TD_LLM_MODEL = "qwen2.5:14b-instruct"
```

The preflight line then reads `llm: LLM server https://...trycloudflare.com/v1: qwen2.5:14b-instruct ready`.
Send the token privately and run the notebook's *stop* cell after the tests. If the tunnel drops during a run,
LLM calls fail and the router falls back to its priority order (the run goes on); compare runs only with the
same model (each run's `meta.json` / result records `llm_model`).
