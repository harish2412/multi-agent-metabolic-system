# Multi-Agent Metabolic System

A question answering system for personal metabolic health data. You pick a subject and ask a plain question like "Why did I spike after lunch on October 6th?". A group of agents answers it from that subject's glucose, meal, lab, and gut microbiome data.

## Why I built it

I started this at the Sundai hackathon and built it on my own.

LLMs are good at explaining health data in plain language. They are also known to invent numbers, attach a value to the wrong thing, and suggest causes the data does not show. I wanted to see how much of that I could prevent by design. In this system every number is computed in code, and the LLM only explains results that already exist. Each answer is then checked by rule-based guardrails and a separate critic model before it is shown.

## How it works

```mermaid
flowchart LR
    Q[Question and subject] --> R[Router]
    R --> G[Glucose]
    R --> M[Meal]
    R --> B[Bloodwork]
    R --> U[Gut]
    R -. nothing relevant .-> C
    G --> C[Coordinator]
    M --> C
    B --> C
    U --> C
    C --> K[Critic]
    K --> A[Answer and check results]
```

The pipeline is a LangGraph graph.

**Router.** An LLM reads the question and picks which specialist agents are relevant. Only those agents run, in parallel. Questions that have nothing to do with the subject's data select none. If the Router's reply cannot be parsed, all four specialists run so nothing relevant is skipped.

**Specialists.** Each one works in two steps. Code computes the result first. Then an LLM writes a short explanation from those computed values only. The LLM never sees the raw data.

- The Glucose agent finds every episode above 180 mg/dL in the minute-level glucose readings. It reports the median baseline and the largest spike.
- The Meal agent finds the meal logged closest before the largest spike, within 4 hours.
- The Bloodwork agent classifies A1c, fasting glucose, and BMI against standard clinical cutoffs. It also tests each value against the rest of the cohort with a leave-one-out t-test.
- The Gut agent ranks four gut microbiome scores against the cohort as percentiles, with the same t-test. The dataset doesn't say whether a higher score is better or worse, so this result is always marked exploratory. If the LLM's explanation uses words like "healthy" or "concerning", a plain summary written by code replaces it.

**Coordinator.** An LLM combines the explanations into one short answer. It only mentions domains that were analyzed. It uses correlation language and does not connect findings across domains.

**Critic.** The final answer is checked in two ways.

- Regex guardrails block overconfident, causal, and prescriptive phrasing. They also block findings stated about a domain that was not analyzed, and flag 12-hour times for review.
- An LLM critic compares the answer against the code-computed values, not against the other agents' text. It checks for wrong or misattributed numbers, invented facts, unsupported medical claims, domain violations, and overclaiming. If the critic call fails or returns invalid JSON, the answer is marked as failed.

An answer passes only when both checks pass. The Streamlit app shows the answer, which agents ran, every check result, and the raw computed findings.

## Tech

- Python and LangGraph
- Cerebras API through the OpenAI Python client, using `gpt-oss-120b` by default
- pandas and pyarrow for the data, SciPy for the t-tests
- Streamlit for the UI

## Data

The pipeline reads four files per subject from `data_agent/processed/subject_<id>/`.

- `timeseries.parquet` holds minute-level glucose readings (`libre_gl`)
- `meals.parquet` holds logged meals with calories, carbs, fiber, and fat
- `bio.json` holds age, gender, BMI, A1c, and fasting glucose
- `gut_health.json` holds the gut microbiome scores

These are real health records, so the data folders are gitignored and not part of this repo. The processed files have to be prepared separately in this layout before you run anything.

## How to run

Prepare the data in `data_agent/processed/` first, as described above. Run everything from the repo root, since the data path is relative.

```bash
python -m venv .venv
.venv\Scripts\activate        # on macOS or Linux use source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your Cerebras key. You can get one at https://cloud.cerebras.ai.

```
CEREBRAS_API_KEY=your_key_here
```

Start the app.

```bash
streamlit run app.py
```

You can also run one example from the command line. It asks "Why did I spike after lunch on October 6th?" for subject 11 and prints the answer and the critic result.

```bash
python pipeline.py
```

## Project structure

```
app.py                   Streamlit UI
pipeline.py              LangGraph graph and the run() entry point
llm_client.py            Shared Cerebras client with retries on rate limits
cgm_data.py              Loads one subject's processed files
cohort_stats.py          Percentiles and t-tests against the cohort
agents/
  router_agent.py        Picks which specialists to run
  glucose_agent.py       Finds glucose spikes
  meal_agent.py          Finds the meal closest before a spike
  bloodwork_agent.py     Classifies lab values
  gut_agent.py           Ranks gut scores against the cohort
  coordinator_agent.py   Combines findings into one answer
  critic_agent.py        Guardrails and the LLM critic
requirements.txt
```
