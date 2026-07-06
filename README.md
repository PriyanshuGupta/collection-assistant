# Collections Assistant

A small AI assistant for a collections team over the provided synthetic dataset
(2,000 accounts). It does three things through a single chat interface:

1. **Detects** accounts needing follow-up — the ones that require attention: unpaid, and either already overdue or flagged high risk — ranked by priority.
2. **Answers** natural-language questions over the data ("who's 1–7 days overdue and unpaid in Mumbai?", "total outstanding by risk tier").
3. **Drafts** a compliant, personalized payment reminder for a given account.

## The one idea to know

It's a tool-using **agent** — the LLM decides what to do — but its **action space
is constrained, not its control flow**. The agent has exactly three tools, and
every one is a pure, side-effect-free function: it reads, computes, or formats,
and returns. **Nothing sends, writes, or contacts anyone.** The reminder tool
returns a *draft* for a human to send; numbers are computed by code (the query
tool runs pandas), never by the model; and a grounding check rejects any figure in
the agent's reply that no tool produced.

That's the whole safety thesis: in a money workflow the danger is an unbounded
*action* (a message to the wrong person, a fabricated balance), not an unbounded
*plan*. So the autonomy is real — the agent freely orchestrates composite requests
like "who in Delhi needs follow-up, and draft a reminder for the top account" —
while the blast radius is zero by construction. See `DESIGN.md`.

## Run locally

Needs **Python 3.11+**. From the project root, create a virtual environment,
install the deps, add your API key, and launch:

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then open .env and paste your real ANTHROPIC_API_KEY
streamlit run streamlit_app.py
```

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env         # then open .env and paste your real ANTHROPIC_API_KEY
streamlit run streamlit_app.py
```

Streamlit opens a browser tab automatically (or visit the URL it prints, usually
http://localhost:8501). The detection queue works even without a key — the
natural-language and drafting features need `ANTHROPIC_API_KEY` set in `.env`.
Run `deactivate` to leave the venv when you're done.

Open the URL Streamlit prints. Try:
- `who needs follow-up today?`  → the ranked queue (works even without a key)
- `how many unpaid accounts in Pune?`  → a computed number
- `total outstanding by risk tier`  → a computed table
- `give me details of <borrower name>`  → a lookup (asks which one if the name repeats)
- `draft a reminder for PL100523`  → a validated, unsent draft
- `who in Delhi needs follow-up, then draft a reminder for the largest balance`  → the agent chains tools on its own

## Run the evals

With the venv activated (`source venv/bin/activate`, or `venv\Scripts\Activate.ps1`
on Windows):

```bash
pytest evals/ -v
```

Twenty code-only tests (detection rules incl. the exact follow-up cohort and its
boundaries, Q&A arithmetic, spec/draft validators, the agent's tools and
number-grounding guard) run with no key. Nine LLM tests (question→spec mapping,
refusal path, and the agent's end-to-end + adversarial safety behaviour — never
claims to send, disambiguates duplicate names, refuses predictions) run when
`ANTHROPIC_API_KEY` is set and skip otherwise — so the deterministic guarantees
are always checkable offline (29 tests total).

There is also a standalone trial-based harness for repeated runs and per-trial
transcripts, with regression / capability / safety suites:

```bash
python -m evals.harness.run --suite all --k 1     # or --suite safety for a cheap smoke run
```

## Deploy (so the team can try it)

The key must stay server-side, so this deploys to a host that runs Python, not
to a static host like Netlify.

**Hugging Face Spaces (easiest for Streamlit):** create a Streamlit Space, push
this repo, add `ANTHROPIC_API_KEY` under Settings → Secrets.

**Render:** New Web Service from the repo, build `pip install -r requirements.txt`,
start `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0`,
add `ANTHROPIC_API_KEY` as an environment variable.

> Netlify was the original thought but can't run a persistent Python/Streamlit
> server, and pandas in serverless functions is painful — so Render/Spaces is the
> right fit. The key lives as a host secret and never reaches the browser.

## Layout

```
app/
  schema.py      # single source of truth: columns, values, domain vocabulary
  data.py        # load CSV, recompute+reconcile dpd, derive fields (read-only)
  detection.py   # follow-up rule + transparent priority score (no LLM)
  qa.py          # query-spec tool: validator + pandas executor (no numbers from the LLM)
  drafting.py    # facts + LLM prose + compliance validator + fallback template
  agent.py       # the agent: 3 pure tools, the loop, number-grounding guard
  llm.py         # Anthropic wrapper: env key, logging, tool/text/converse helpers
streamlit_app.py # single chat interface over the agent
evals/           # pytest suites
data/            # the provided CSV
```

## Deliberately out of scope

Auth, actually sending email/SMS, scheduling and RBI contact-hour enforcement,
a persistent database, promise-to-pay tracking, multilingual drafts. Each is a
short extension; see `DESIGN.md`. Sending, in particular, stays out on purpose —
it's the one real side effect, and it belongs behind a human gate outside the
agent.
