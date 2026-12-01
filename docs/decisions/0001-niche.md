# 0001 · Which businesses does Betsy serve, and why independent restaurants in Eindhoven?

- **Gate:** G00 Foundations
- **Decision date:** 16 November 2026 (validated 16–19 Nov, written 30 Nov)
- **Source of truth:** Notion, Portfolio MA-AAI, "[DL] Which businesses does Betsy serve, and why independent restaurants in Eindhoven?"

## Context

The niche decides the research, the mock data (Bistro Vonk, Café Kiem) and every agent. Without real
users the requirements would be guesses. The challenge brief "Betsy: The Procurement Agent" suggests
interviewing someone who really does the purchasing.

**Research question:** which kind of SME can I reach quickly enough to collect at least 10 answers from
people who really do the purchasing, and where does purchasing cost them real time?

## What makes a good decision here

- **Reachable:** at least 10 answers within one week.
- **Real buyers:** the person answering places the orders in most cases.
- **Real pain:** purchasing costs at least 1 hour a week for most respondents.
- **A network of my own in the Netherlands.**

## Options

| Option | Reachable in a week | Real buyers | Own network in NL |
| --- | --- | --- | --- |
| Manufacturing SMEs (brief's example) | ❌ cold contacts, low response rate | ✅ | ✅ |
| Family network in Italy (knitwear, solar) | ✅ | ✅ | ❌ |
| Multi-site restaurant groups | ❌ no access | 🟡 central purchasing | 🟡 |
| Independent restaurants in Eindhoven | ✅ | ✅ | ✅ |

## Decision

Betsy serves independent restaurants and cafés with one site, starting from Eindhoven, researched
through a short Google Form filled in by owners and managers.

## Why

Form, 14 answers, 16–19 Nov: 14/14 independent; 13/14 with 15 people or fewer; the respondent orders
personally in 9/14; 8/14 spend 3–5 hours a week on ordering, deliveries and invoices, 5/14 spend
1–2 hours; 12/14 decide what to order by looking at shelves and fridges.

The segment is reachable, the respondents are the buyers, and the pain is time, not money. Both
restaurants and cafés are covered in the mock data because 8 respondents run a restaurant and 5 a café
or bar.

| Criterion | Verdict | Result vs target |
| --- | --- | --- |
| Reachable: ≥ 10 answers in a week | ✅ | 14 answers in 3 days |
| Real buyers | ✅ | Respondent orders in 9/14, it rotates in 3/14 |
| Real pain: ≥ 1 h/week for most | ✅ | 13/14 at 1 hour or more |
| Own network in NL | 🟡 | 4 answers via Eindhoven; the 10 Italian answers may not be from Eindhoven |

**Assumptions:** Italian and Dutch independent restaurants buy in the same way; self-reported
frequencies are roughly right.

## Consequences

- Requirements and the mock profiles `data/profiles/bistro-vonk.json` and `data/profiles/cafe-kiem.json`
  are built on these users.
- The sample limit is stated, not hidden.
