# betsy-
Multi-agent procurement system for restaurants (Fontys MA-AAI personal project)

Betsy is an AI procurement team for small independent restaurants: it helps decide what to buy,
from whom and when, and checks the invoices afterwards.

The project is built one gate at a time. See [docs/ROADMAP.md](docs/ROADMAP.md) for the gates and
their progress.

## Current gate: G01 One agent

One agent, written in Python with LangGraph, that reads a stock message, proposes an order per
supplier with a reason, and waits for the owner to approve, edit or reject it.

```
betsy/           the agent code
tests/           pytest tests
docs/
  ROADMAP.md     gates and sub-phases (checklist)
  decisions/     Decision Log entries
data/            mock restaurant profiles, events, supplier documents, scenarios
```

## Setup (once)

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Run the tests

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pytest
```
