# Local Assistant

A local assistant that measures your machine, operates the model correctly for
it, and never asks you to configure anything.

Nothing leaves the machine unless you ask it to. No telemetry, no CDN, no
account — the frontend is plain HTML/CSS/JS served by the backend, so it works
fully offline. Web access exists and is off until a conversation needs it and
you allow it; what that costs and how it is contained is the subject of
[WEB.md](WEB.md).

The thesis, the two laws it is built on, and the measurements that shaped it are
in **[ARCHITECTURE.md](ARCHITECTURE.md)**. Read that first — this file is the manual.
What it still needs and in what order is in **[CAPABILITIES.md](CAPABILITIES.md)**;
web access — the design and what came of it — is in **[WEB.md](WEB.md)**.

## Run it

```bash
py run.py
```

That is the whole installation. On first run it works out what this machine is
missing and fetches it — a chat model that supports tools, an embedding model,
and any Python package it needs — reporting progress the whole way rather than
asking a series of questions nobody can answer before they have used the thing.
A second run costs nothing, because everything is checked before it is fetched.

If you would rather install the Python side yourself first:

```bash
py -m pip install -r requirements.txt
```

Open <http://127.0.0.1:8756>. Ollama must be running; WSL is fine — and if it
runs inside WSL, the app holds one WSL session open while it is running, because
WSL otherwise shuts its VM down when idle and takes Ollama with it. That single
behaviour is what makes a preloaded model stay preloaded. Disable it with
`ASSISTANT_NO_WSL_KEEPALIVE=1`. The endpoint
is discovered rather than configured, including across the port-forward drops WSL
does on its own, and if Ollama is not up yet the app waits and retries instead of
reporting an empty system.

Pull any model you like. Tested ones get known fixes; untested ones still work
and are labelled untested.

On first run it spends about two minutes measuring each installed model against
your GPU. That result is cached and re-derived automatically whenever the
hardware, the model or the app changes. You will not be asked to repeat it.

## The two test suites

```bash
py evals.py
```

261 deterministic assertions about the machinery — grammar contracts, the result
guard, gating, the workspace boundary, the sandbox, grounding, routing,
calibration maths, dependency stopping, code verification, retrieval, the
streaming parser, multi-instance safety. No Ollama needed. Never allowed to be
flaky.

```bash
node web/markdown.test.js
```

30 assertions on the answer renderer, five of them adversarial — a browser is not
required, and neither is a build step.

```bash
py replay.py
```

Real turns through the real model, graded on behaviour — did it call the tool,
did it ask instead of guessing, did it invent a value. Cases come from failures
that actually happened; promote one from the status panel, or POST to
`/api/cases`.

## No settings

There is no model picker, no context slider and no thinking toggle, because each
was a question the user could not answer better than a measurement can. The
runtime calibrates every installed model against this machine, then decides per
turn. The status chip shows what it chose; clicking it explains why, and shows
the context ladder — including the row where your GPU stops keeping up.

Pinning a model (`POST /api/pin`) exists for deliberate experiments only.

## Layout

| Path | What it is |
|---|---|
| `app/runtime/` | Hardware probe, model introspection, calibration, routing, endpoint healing |
| `app/schema.py` | The decision grammar. Start here — it is where the invariants live |
| `app/harness.py` | Tool loop, result guard, confirmation gate, compaction, streaming |
| `app/dependencies.py` | Stops a tool sequence before it has to invent an argument |
| `app/grounding.py` | Deterministic check for values nothing in the conversation supports |
| `app/partial_json.py` | Reads the answer field while it is still being written |
| `app/index.py` | Ranked workspace retrieval (SQLite FTS5, no dependencies) |
| `app/memory.py` | Facts that outlive a conversation |
| `app/collab.py` | Several windows, one workspace, no lost updates |
| `app/cases.py` | Promotes recorded friction into permanent tests |
| `app/tools/` | Tool implementations, argument contracts, risk tiers, sandbox policy |
| `evals.py` / `replay.py` | The two suites |
| `web/markdown.js` | The answer renderer, and the one place untrusted text meets the page |
| `web/actions.js` | Copy, edit, try again, stop, select-to-quote |
| `web/panel.js` | Preview and Draft — the file panel in its two modes |
| `app/files.py` | Files as objects: describe, open, upload, extract text |
| `web/` | Frontend |

## How the rules are implemented

| Rule | Layer | Behaviour |
|---|---|---|
| Everything through constrained decoding | grammar | One branch per decision, one per tool. `use_tools` requires `minItems: 1`, so announcing a tool call without one is unrepresentable. Tool names pin their own argument shapes |
| Intercept empty/error tool results | code | Empty, null, all-blank, crashed and exception results become explicit failures. The model never sees a blank result and improvises over it |
| Never invent an argument | grammar + code | Every call declares `needs_earlier_result`; the harness truncates there. A deterministic backstop catches placeholders (`{value}`, `NUMBER`) and numbers no tool produced |
| Confirm what can actually cause harm | code | The tool's risk tier decides, before execution, regardless of the model's `decision`. File overwrites are gated and waivable per folder per session. `run_code` is gated **only while the sandbox is unproved** — see below |
| Generated code must be verified | code | `run_code` requires `checks`; they run in the same namespace and a failure comes back as an error, not an answer |
| Arithmetic through `calculate` | prompt + code | Mandated, re-prompted once, then flagged as unverified |
| No lost updates between windows | code | Reads record the version seen; a write against a stale version is refused |
| Never lose facts to compaction | code | A regex ledger of files, tools and figures is appended to every summary verbatim |
| Model output is never markup | code | Answers are rendered as DOM nodes — headings, lists, tables, quotes, code. No `innerHTML` anywhere, so a `<script>` in an answer is text, and only `http`/`https`/`mailto` links are clickable |

Beyond the rules, **grounding**: every answer's hard values (numbers, dates,
times, paths) are extracted and tested for membership in the user's words plus
the tool results. Only what survives goes to the model as a named-risk question.
Deterministic first, model last.

## Measured on this machine

RTX 2060 (6 GB), 32 GB RAM:

| | Qwen3.5 4B | Phi-4 mini |
|---|---|---|
| speed | 58 tok/s | 93 tok/s |
| context that stays on GPU | 16k (of 262k advertised) | 8k (of 131k) |
| tool use | 6/6 | 6/6 |
| math via `calculate` | 3/3 | 3/3 |
| multi-step | 2/2 | 2/2 |
| asking instead of guessing | 2/2 | **0/2** |
| acting on clear requests | 2/2 | **0/2** |

Phi is faster and just as good at mechanical work, but its judgement about when
to ask is uncorrelated with ambiguity: it guesses on under-specified requests and
asks pointless questions about fully specific ones. Both are routing signals, not
a ranking — and the router acts on both.

Turn latency: **3.2s** on the first turn, **1.75s** after — the model is warmed at
startup and kept in the GPU rather than reloaded per prompt.

Context usage is shown as a hairline beside the status chip, counted in Ollama's
own tokens. At 72% the earlier turns are summarised automatically and the
conversation continues; the summary carries a deterministic ledger of every file,
tool and figure involved, so compaction cannot quietly lose a fact.

## Working in it

| Action | How |
|---|---|
| Stop a response | The send button becomes a stop button, or press `Esc` |
| Copy a message | Hover the message |
| Ask again | Hover an answer, "Try again" |
| Fix a question | Hover it, "Edit" — the conversation rewinds to that point |
| Quote a line | Select it, "Ask about this" |
| Run a snippet | The Run button on a Python block, never automatic |
| Attach a file | The `+` button, or drop it anywhere. PDF, Word, spreadsheets and text are read |
| Show it a picture | Attach an image — it can see. Or ask about one in the workspace and it will look |
| Open a created file | The card under the answer: Preview here, or Open in your own app |
| Edit a file | Preview it, then Edit. Saves as you type; `Ctrl+S` to save now |
| Recall the last question | `↑` in an empty composer |

Light and dark follow your system. There is no theme switch, because your
operating system already knows the answer.

## Safety boundaries

- Every file tool resolves inside `WORKSPACE` (default `~/AssistantWorkspace`) and
  refuses paths outside it.
- `run_code` runs under a PEP 578 audit-hook policy: no network, no subprocesses,
  no `ctypes`, no filesystem outside its scratch directory, scrubbed environment,
  wall-clock timeout.
- **Code runs without asking, because the sandbox proves itself at startup.** All
  eight escape attempts are executed on your machine every launch; if any one of
  them succeeds, or the check has not run, every snippet is gated again with a
  card explaining why. `ASSISTANT_ALWAYS_CONFIRM_CODE=1` keeps the gate on
  permanently. It shares a kernel and user account with you, so it stops careless
  code, not a CPython exploit.
- Remembered approvals are session-scoped and folder-scoped. `run_code` is never
  waivable.
- State lives in `~/.assistant-state/`.

## Deviation from the original spec

**Frontend is vanilla JS, not React.** React needs an npm install and a build step
for an app whose whole point is running offline and local; the feature set is
identical. Say the word and it becomes a Vite app — a mechanical port, not a
rewrite.

## Friction log

The app writes it itself. Every tool error, decline, retry, deferral, ungrounded
answer and model error is traced as it happens.

```bash
curl -X POST http://127.0.0.1:8756/api/friction-log
```

Exports to `~/.assistant-state/friction.jsonl`; `GET /api/traces` reads it live;
the status panel offers to turn any of it into a permanent test.

Recently closed, from real use:

- Warnings fired on `number: 1` and on the absolute path of a file the assistant
  had just created. Both were noise, and noise trains people to ignore the
  warning that matters.
- Answers showed raw markdown while streaming and rearranged at the end.
- Generated PDFs and Word files contained literal `**bold**` and pipe tables.
- Tables did not render when the model omitted the closing pipe.
- A snippet with a wrong assertion was resubmitted four identical times.

Currently open:

- Phi-4 mini bled `calculate`'s date syntax into a Python snippet. The prompt now
  fences it and the checks catch the result, but small models remain unreliable
  code authors — which is what makes executable verification load-bearing.
- Multi-step chains with a dependency are handled by stopping and re-planning;
  correct, but it costs an extra round trip per dependency.
