# The system around the model

## The thesis

A local LLM is a component. Nobody buys a CPU; they buy a laptop. What turns a
component into a product is everything built around it — the thing that knows the
component's limits, operates it correctly, and never makes the owner think about
either.

That layer barely exists for local AI. The model weights are a solved commodity;
the system around them is not. Every local setup today hands the user a
component and a box of switches, then blames them for the result.

Three failures follow from that, and this codebase is organised around fixing
them in order.

### 1. Hardware anxiety

The user does not know what their machine can do, and nothing tells them. So they
guess, and the guess is silently wrong.

Measured here, on an RTX 2060 (6 GB), `qwen3.5:4b`:

| context | stays on GPU | VRAM | speed |
|---|---|---|---|
| 2k | yes | 2988 MB | 55 tok/s |
| 8k | yes | 3186 MB | 57 tok/s |
| **16k** | **yes** | **3450 MB** | **57 tok/s** |
| 32k | **spills to CPU** | 3565 MB | **27 tok/s** |

The model advertises 262k of context. This machine can use 16k. A user who sets
32k because "bigger is better" loses **half their speed**, is told nothing, and
concludes local AI is slow. That is not a hardware limitation — it is a missing
system.

### 2. The expectation gap

People arrive expecting a free local Claude. They get a 4B model, and the
distance lands as disappointment because nobody set the expectation honestly and
nobody engineered the gap smaller. Both halves matter: the first screen states
the real tok/s and the real context *before* the first disappointment, and the
harness closes as much of the remaining gap as engineering can.

### 3. No operating system

An LLM has no notion of what machine it is on, what you told it last week, which
tool is dangerous, what to do when a tool returns nothing, or that another window
just edited the file it is about to overwrite. Those are all system
responsibilities, and they are what this repository is.

---

## The design law

> **Every control is a question, and every question is a tax on someone who did
> not want to be asked.**

A model picker asks *"which of these do you understand better than I do?"* A
context slider asks *"how much VRAM should the KV cache of a quantised
transformer take on your specific card?"* Shipping those is not flexibility. It
is an unsolved engineering problem handed to the user with a label on it.

So the controls are gone. What remains is one input box and one status chip that
says what was decided and, on click, why. **Confidence, made legible** — the
interface never offers the choice; it always shows the reasoning.

---

## The engineering law

> **grammar > deterministic code > prompt > model self-check > retry**

Enforce every invariant at the cheapest, most reliable layer that can hold it. A
rule in the grammar cannot be violated. A rule in code cannot be argued with. A
rule in the prompt is a suggestion. A retry is an admission that all four failed.

This was learned the hard way. An earlier version reported a model failure —
Qwen announcing a tool call and attaching none, on 3/3 arithmetic prompts — and
wrote a retry for it. The schema had made *"I will use tools, here are none"* a
valid sentence. Restructuring the grammar as a discriminated union with
`minItems: 1` made that sentence unsayable: same model, same prompts, **8/8
correct**, retry deleted.

**The corollary that costs the most to learn:** a measurement that runs through a
different code path than production measures the wrong thing. The capability
probe once used a looser schema than the real loop and confidently reported
"math: avoid" for an artifact of the probe itself.

---

## The measurements that changed the design

Every one of these overturned something I had already built. They are the reason
the architecture looks the way it does.

**Changing `num_ctx` reloads the model — 4.8–7.1s. Switching model reloads —
5.0–5.8s. Every context rung that fits runs at the same speed.**

So "adaptive context per turn" — a feature I had built and was proud of — was
paying a 5-second reload to save VRAM that was not scarce, on every turn. It is
gone. One window is chosen: the largest that stays on the GPU.

The same arithmetic kills speed-based routing. Phi is 35 tok/s faster, worth
0.0065s per token; a 5s reload needs ~770 tokens of answer to repay itself, and
almost no answer is that long. **A model swap now needs a reason speed cannot
provide** — and "this model asks instead of guessing" (measured 2/2 vs 0/2) is
exactly such a reason. Measured effect: an open-ended question went from 22.6s to
1.8s by not swapping for an unmeasured reason.

**Multi-step failures are not planning failures.** Across 10 dependent tasks,
every first step was correct. What broke was any step whose arguments depend on a
result nobody has seen yet — the model fills them in rather than leaving them
blank:

```
write_file(path="count.txt", content="{'number_of_files': 'NUMBER'}")   # Phi
write_file(path="squares.txt", content="144")   # Qwen, before calculate ran
```

Both are the same bug. So the grammar now makes every call declare
`needs_earlier_result`, and the harness stops the sequence there and re-plans
with the real value. Declaring a dependency is a far easier judgement than
satisfying one, and both models make it well.

**A model's clarifying behaviour is not one dial.** The probe measured Phi-4
mini at 0/2 on asking when a request is genuinely ambiguous. It then measured
**3/3 asking pointless questions about fully specific search requests** — "which
file mentions marketing spend?" comes back as "do you remember which document
that was in?"

So "asks too little" and "asks too much" are not opposite ends of one scale; a
model can fail both. They are two fields in the catalogue, two capabilities in
the probe, and two routing rules. A wasted round trip costs the user more than a
5s reload, so a search-phrased request is one of the few things allowed to move
work off a resident model.

**"Received" is not "shown".** The stream retries freely until the user has seen
a word, then never. The first version tracked bytes arriving from Ollama, which
is wrong: a tool-calling turn receives a whole JSON document and displays none of
it, so a drop there is perfectly safe to replay. Only the caller knows what
reached the screen, so the caller decides — `user_has_seen_text` is a callback,
not a flag the client guesses at.

**Two bugs the first real coding turn found**, both invisible until code was
actually being written:

* `{p_count}` inside an f-string was flagged as a placeholder and the snippet was
  refused. The brace and ellipsis heuristics assume their argument is *data being
  written*; source code is full of braces legitimately. They no longer run over
  `code` and `checks`, where the model's own `needs_earlier_result` declaration is
  the guard instead.
* `read_file raised InterfaceError: bad parameter or other API misuse` — a SQLite
  fault wearing a filesystem tool's name. Side-effect-free tools run concurrently
  in threads, and each read records an observation; one connection shared across
  threads is not safe just because `check_same_thread=False` allows it. Every
  statement now goes through one lock.

The second is the more instructive: parallel tool execution and multi-instance
safety were built weeks apart and were individually correct. The bug lived in
their interaction, and only a real turn touching several files at once exposed it.

**Grammar compilation is free.** I predicted a large schema would cost latency
and was wrong: 0.01s unaccounted, full schema as fast as a narrowed one. Schema
narrowing was dropped as a latency idea.

**The connection is not a constant — and then it turned out to be one bug.**
On Windows with Ollama in WSL, three probes two seconds apart returned 200, 200,
refused. Connections dropped mid-stream. Models unloaded seconds after being
loaded with `keep_alive: 2h`. Three symptoms, treated as three problems, worked
around separately for hours.

One command ended it:

    ps -o etimes= -p $(pgrep -f 'ollama serve')   ->   2

Two seconds of uptime. Every time. **WSL2 shuts its virtual machine down when the
last session detaches**, taking Ollama, the loaded model and every open socket
with it. `keep_alive` was being honoured perfectly; the process honouring it kept
dying. Confirmed by holding one session open:

| | Ollama uptime | model after 20–30s idle |
|---|---|---|
| no session held | 2s, always | **gone** |
| one `sleep` held | grows normally | **still resident** |

So the app now holds one trivial WSL process open while it runs
(`runtime/wsl.py`). It is a child process, it exits when the app does, and it
changes no configuration. The alternative was telling every user to edit
`.wslconfig` and learn what `vmIdleTimeout` means — which is precisely the
maintenance this project exists to absorb.

**The lesson worth keeping:** three symptoms that all appeared at the same layer
were one cause a layer below. The retries and backoff I built first were real
improvements, and they were also me making a dying process die more politely.
Measure the layer beneath the one that hurts.

---

## The layers

```
┌──────────────────────────────────────────────────────────┐
│ Interface     one input · one chip · no settings          │
│               streamed, with every decision shown         │
├──────────────────────────────────────────────────────────┤
│ Harness       grammar · tool loop · result guard          │
│               dependency stop · gate · grounding · memory │
├──────────────────────────────────────────────────────────┤
│ Runtime       hardware probe · model introspection        │
│               calibration · routing · endpoint healing    │
├──────────────────────────────────────────────────────────┤
│ Model         Ollama · any GGUF the user pulls            │
└──────────────────────────────────────────────────────────┘
```

### Runtime — `app/runtime/`

| File | Responsibility |
|---|---|
| `hardware.py` | GPU, VRAM, RAM, cores. NVIDIA, Apple Silicon, AMD, CPU fallback |
| `catalogue.py` | Architecture read from the GGUF itself, plus a curated list of tested models carrying quirks introspection cannot reveal |
| `profile.py` | The measured contract: climbs a context ladder watching Ollama's own report of what landed in VRAM, stops at the first spill |
| `router.py` | Per-turn model, context and thinking budget — deterministic, with reasons |
| `endpoint.py` | Finds Ollama and keeps hold of it across WSL port-forwarding drops |

**Measured, not computed.** `catalogue.py` can compute KV-cache size exactly. It
is still the wrong number, because what matters is whether the runtime kept
everything on the GPU — which depends on the driver, the quantisation, and what
else holds the card. Unpredictable, trivially observable. So it is observed.

**Self-invalidating.** A profile records the machine fingerprint, model digest
and calibration version that produced it. Swap the GPU, update the model, update
the app — it re-measures itself. And if Ollama is not up yet, calibration waits
and retries with backoff rather than reporting an empty system as "ready".

### Harness — `app/`

| File | Responsibility |
|---|---|
| `schema.py` | The decision grammar. Start here — it is where the invariants live |
| `harness.py` | Tool loop, result guard, gate, compaction, streaming |
| `dependencies.py` | Stops a sequence before it must invent an argument |
| `grounding.py` | Deterministic check for values nothing supports |
| `partial_json.py` | Reads the answer field while it is still being written |
| `index.py` | Ranked workspace retrieval on SQLite FTS5 |
| `memory.py` | Facts that outlive a conversation |
| `collab.py` | Several windows, one workspace, no lost updates |
| `journal.py` | Everything the assistant changed on disk, and the way back |
| `tools/data_query.py` | Exact answers about spreadsheets, via SQLite |
| `watch.py` | Standing rules that act on files as they arrive |
| `routines.py` | Work that runs to a clock, late if it has to |
| `tasks.py` | The state of a piece of work, kept apart from the transcript |
| `grants.py` | Folders outside the workspace, opened by permission |
| `settings.py` | The few things no measurement can decide |
| `setup.py` | First run: fetch what the machine is missing, visibly |
| `vectors.py` | Meaning-based retrieval, fused with BM25, when affordable |
| `web/policy.py` | What may be requested, and what may never leave |
| `web/fetch.py` | One page, vetted per redirect hop, saved as a file |
| `web/extract.py` | HTML to the words a person would read |
| `web/rank.py` | Which part of a page the model actually sees |
| `web/search.py` | Finding pages without a third party in the middle |
| `runtime/capability.py` | Which features this model may honestly be offered |
| `cases.py` | Promotes recorded friction into permanent tests |

### Streaming, without giving anything up

Streaming and constrained decoding are usually presented as a trade-off: the
model emits JSON, so nothing is readable until the closing brace. That is a
parser limitation, not a format one. `partial_json.py` reads the answer field out
of the partial document as it grows — monotonic, correctly unescaped, holding
back half-written escapes.

The final object is still parsed once, in full, so every rule downstream runs
against real JSON. And **one code path serves both**: `run_turn` takes an `emit`
callback; the collected endpoint passes `None`. A separate streaming
implementation would be a second place for the rules to drift.

### Executable verification

Everywhere else, "did the model get it right?" is hard. For code it is not — the
sandbox can run it. So `run_code` requires `checks`: assert statements about what
the snippet should produce, run in the same namespace immediately after. A failed
check is not a crash, it is a finding: it returns as a tool error naming the
failure, and the model rewrites against it.

Self-consistency is weak in general and strong when the check executes.

### Multi-instance safety

The chat window and the coding window share memory, because memory is one SQLite
file. What they did not share was awareness, and that gap has a classic failure:

```
A reads report.md → B rewrites report.md → A writes back what it read
```

No model quality prevents this; A's write is reasonable given what A knows. So
every read records the version it saw, every write checks that version is still
current, and a stale write is **refused** with an explanation. Deterministic, in
code, at the moment of the write.

Multi-person is deliberately out of scope: it changes the trust model, and the
gate, the workspace boundary and the memory store all assume a single owner.

### Residency: why the first answer is fast too

A model evicted from the GPU costs ~20s to bring back, so the app warms one at
startup and keeps it there. Which one is a measured decision, not a preference —
on 6 GB only one fits:

    qwen3.5:4b @ 16k = 3450 MB      phi4-mini @ 8k = 3461 MB     total 6911 MB

Phi is faster (93 vs 58 tok/s), worth 0.0065s per token; a swap costs ~5s and
needs ~770 tokens of answer to repay. Phi also fails judgement in both
directions, so it is routed away from often. **The resident model is therefore
the one with the best judgement, with speed as the tie-breaker rather than the
criterion.** On a card with room for both, `co_resident_plan` keeps both warm and
the trade-off disappears.

Measured effect: first turn 20s → **3.2s**, subsequent turns **1.75s**.

### Compaction: making room without losing the thread

The window here is 16k, not 200k, so a working session reaches it quickly. The
old behaviour was truncation — old tool output collapsed to a receipt, and the
answer went with it. It is now summarisation, in two halves:

* **A deterministic ledger** — every file path, tool and figure the tools
  produced, extracted by regex. It cannot drift, because nothing interprets it.
* **A model-written narrative** of what was attempted and decided, which is what
  summaries are actually good at.

The ledger is appended verbatim. If the summary forgets that `budget.csv` held
`48000`, the ledger still says so. Recent turns are never folded, and compaction
is always announced — an assistant that quietly forgets is one you stop trusting
with long work.

The usage bar reports **Ollama's own token count**, not a character estimate. The
true number comes back in every response; estimating a number you already have is
just inventing it.

### Rendering: model output is data, never markup

Answers now render headings, lists (one level of nesting), tables, blockquotes,
rules, links, fenced code, inline code, bold and italic.

Every node is built with `createElement` and `textContent`. There is no
`innerHTML` anywhere in `web/markdown.js`, no template string assembled into
HTML, and therefore no path by which text a model wrote becomes a tag. A
`<script>` in an answer renders as the visible characters `<script>`. Links are
built only for `http:`, `https:` and `mailto:`; a `javascript:` URL stays as
literal text you can read but not click.

This is deliberately a subset of markdown. Full CommonMark is hundreds of lines
of edge cases for constructs a local assistant rarely emits, and every one of
them is somewhere the safety property could leak.

Two details worth keeping:

* **Underscore italics are not supported.** They would mangle `snake_case`
  identifiers, which appear far more often in these answers than emphasis does.
* **A table needs its separator row.** Otherwise `run | grep foo | wc -l` becomes
  a table.

`web/markdown.test.js` runs in Node with a minimal DOM stand-in — 22 assertions,
five of them adversarial, no browser required.

### Reversal, which is what permission cannot scale to

A confirmation dialog assumes someone is there to answer it. The moment anything
runs on a schedule, in the background, or across a long multi-step task, there is
no one to ask — and *"it edited eleven files and I don't know which"* is the
failure that ends trust in a tool permanently.

**Confirmation does not scale to unattended work; reversal does.** So before
anything autonomous is built, `journal.py` makes one narrow, absolute promise:
anything the assistant did to your files can be put back exactly as it was, in
one action.

Where the recording happens is the whole design. Instrumenting `write_file`
would have been half a page and would have missed the case that needs it most —
code the model wrote, running in the sandbox, writing files nobody enumerated. So
the journal does not trust tools to declare their effects. It snapshots the
workspace before a batch of tools and diffs it after, and records what actually
changed.

It stays cheap because a scan is `stat` only: a file is re-hashed and copied into
the content-addressed store solely when its size or mtime moved. Measured on this
machine, an unchanged workspace costs **~6 ms**, against turns measured in
seconds. Batches of purely read-only tools skip it entirely — `pure` in the tool
registry already says which those are.

One rule was not in the original design and matters more than the rest: **undo
never overwrites your own later edits.** A file you changed after the assistant
touched it is left alone and named in the result. Reverting the assistant must
not become a way to lose your own work.

The control is one line, inline, on the turn that changed something — *modified
notes.md* and *Undo* — and it disappears once used. Not a changes screen
somewhere else, which is a place people visit only after something has already
gone wrong.

### Exact answers about data

A 4B model cannot add a column of numbers in its head, and no prompt fixes that.
So `query_data` does not let it: the file is loaded into a private in-memory
SQLite database and the arithmetic is the engine's.

The model writes the SQL, which was the decision worth arguing about. A bespoke
JSON query shape could have been constrained by the grammar — but the model has
never seen that shape, and SQL it has seen constantly. Constraining a model to a
dialect it does not know, to avoid one it does, buys syntax and pays in
semantics.

Safety comes from the engine rather than from inspecting the query text.
SQLite's **authorizer callback** vets every operation while the statement is
compiled, so anything that is not a read of the loaded table is refused by
SQLite itself — indifferent to casing, comments, whitespace or stacked
statements, which is exactly where string-matching guards fail. A wrong column
comes back as an error that names the real columns, so the retry is informed
rather than another guess.

Measured on 240 rows: three graded questions, three exact answers.

### Where an exact result outranks the model's own opinion

`audit_answer` runs a deterministic check, then asks the model to adjudicate
what survived — because stage 1 cannot tell an invented figure from a correctly
reworded one.

Measured: asked how many orders a CSV held, the model answered **240** from
SQLite and then added *"IDs ranging from 1000 to 1369"*. The real maximum was
1239. Stage 1 isolated `1369` precisely; stage 2 cleared it.

Where `query_data` or `calculate` ran this turn, stage 2 no longer gets that
say. Their results are the complete truth about the values in question, so a
figure absent from them is not a rewording. One more invariant moved left.

The correction to the correction matters as much: that change immediately
produced a false positive, flagging `106.69` where the query had returned
`106.68958333`. Rounding is deterministic, so it is now recognised in code —
while *"roughly 5100"* from `5024` stays a claim, because it is one.

### Existing between the times you are typing at it

A schedule is a guess about when something is ready; a file appearing is a fact.
`watch.py` acts on the fact. The interesting parts are not the detection:

**Stability before action.** A large file being copied in exists on disk long
before it is complete. A match must be identical across two consecutive polls
before anything runs — the commonest way naive watchers produce confident
nonsense is reading half a file.

**Gates become a queue.** Unattended work hits the same confirmation gates a
conversation does, with nobody there to answer. Auto-approving would make the
gate decorative and dropping the work would make the watcher useless, so the run
stops, the question is kept whole, and it is answered in one pass on return —
through the same `resolve_pending` path a live confirmation takes, because an
approval that executed by a different route would be a second, less tested way
to write to someone's files.

**No self-triggering.** A watcher whose output lands where it is watching would
summarise its own summaries forever. The journal already knows which files each
run touched, so they are marked seen.

**Nothing is still an outcome.** A run that produced no result says so. Silence
and failure look identical to someone who was not there.

### The line that was costing everything

Asked to set up a standing rule — a request with nothing ambiguous in it — the
model kept replying *"Do you want me to set this up now? I need your
confirmation."* Four fixes were attempted before the cause was found:
strengthening the prompt (0/4), a deterministic check on the wording (2/4),
tightening that check (1/6), removing `clarify` from the grammar on retry (2/6).

The cause was one annotation in the tool catalogue: `[ALWAYS needs user
confirmation]`. The model had been *told* the tool was gated, so it asked to be
allowed. Deleting that line took it to **6/6**.

Worth stating as a rule, because it generalises: **the model is not a
participant in the permission system.** It cannot skip a gate, so telling it
about one buys nothing and costs a round trip. The gate exists to show the user
exact arguments and ask once.

### Two failures found by reading a real session

Both came from the same place — the model being asked to do something the
harness could simply do for it.

**"What is the largest file?"** Handed a correct listing, it answered *"Standup
Notes.docx at 35,400 bytes"*, then corrected itself mid-sentence to
`comparison_table.docx` at 35,975. Both numbers were in the tool result;
*comparing* them was the part it could not do. `list_directory` now returns
`largest_file`, `by_size_desc`, `most_recently_changed` and `total_bytes`, so
the question is a lookup rather than a comparison. Sorting a list is the
cheapest arithmetic there is, and doing it in the tool costs nothing.

**"What is this .docx about?"** `read_file` refused it as "not a UTF-8 text
file" — a document this app had written itself. The model then tried `import
docx` inside the sandbox, which has no third-party packages, and told the user
it could not find out. The extractor for exactly this had existed all along in
`files.py`; it was only reachable through the upload path. `read_file` now falls
back to it for `.docx`, `.pdf` and `.xlsx`, and says the text came from the
document so nobody mistakes it for the formatting.

The general shape: **when the model gets something wrong, check first whether it
was asked to do something a tool already knows.**

### Undo, and the redo that makes it usable

Undo without redo is a trap rather than a safety net. One misclick and the work
is gone with no way back — which makes people hesitate before pressing the
button that exists precisely so they need not hesitate.

The store is content-addressed and already holds both sides of every change, so
going forward again costs nothing new. `_apply(changes, forward)` does both
directions: undo expects to find what the assistant left and writes back what
was there before; redo expects to find what the undo put back and writes forward
again. **The protection is symmetrical** — either direction refuses a file that
has moved on since, and names it.

The control is one button that flips between the two.

### Work on a clock

`routines.py`. The scheduling is trivial; the three properties around it are not.

**A missed run runs late and says so.** A laptop is asleep at 08:00 far more
often than it is awake. Silently skipping is what makes people stop relying on a
routine — coming back at ten, you cannot tell "ran and found nothing" from
"never ran". Lateness is per-day, so a week away is not seven runs at once.

**"Has today's run happened" is asked of a date.** Timestamp arithmetic goes
wrong across sleep, wake and clock changes; `2026-08-20 == 2026-08-20` does not.

**Background work waits for the machine.** A local model is the only model, so
whatever holds the GPU makes everything else slow. `harness.busy()` counts turns
a person is waiting on, and routines defer while it is non-zero.

### Background runs get the opposite rules

Both found on the first live run, and they are mirror images of each other.

A routine's prompt necessarily says *"this is a scheduled routine, every day at
08:00"*. That reads as a recurrence to `strip_one_off` — the guard that stops
"every morning" being satisfied by one file written this morning — so it would
have stripped the very writes the routine exists to perform. And the same
framing led the model to propose `schedule_routine`, scheduling itself again:
unattended work creating more unattended work.

So a `watch:` session never gets the recurrence guard, and never gets a standing
tool. **Standing rules are things a person sets up, in a conversation, with the
arguments in front of them.**

### The task, and why it is not the transcript

The three things people mean by hand-off are one thing underneath — *continue
tomorrow*, *chat window to coding window*, *routine leaves me its findings* —
and the primitive that covers all three is not "export a conversation".

A transcript is a **log**: long, mostly restatement, and safe to evict. A task is
the **state**: short, factual, and must not be lost. That separation is what
makes compaction safe at the limit — a summary is allowed to lose detail
precisely because the decisions live somewhere else.

**The harness maintains the task, not the model.** Asking a 4B model to keep a
state record accurate across a long session is asking it to do the one thing
every measurement here says it cannot: carry a plan reliably over many steps.
And a record that is *sometimes* right is worse than none, because its entire
value is being trustworthy once the conversation that produced it is gone.

So almost all of it is derived:

* **Files** come from the journal — what actually changed on disk, a fact rather
  than a claim.
* **Decisions** come from the confirmation gates — what the user approved or
  declined, with the arguments they saw. A confirmation is the one moment where
  intent is unambiguous and on the record.
* **Open questions** come from the approval queue, and from what a background
  run said it could not finish.

The model contributes the goal, in the user's words, because nothing else knows
it.

**There is no "start a task" button.** One comes into existence the first time a
conversation changes something on disk. A conversation that answered a question
is not a piece of work to come back to; one that edited your files is. Making
the user declare it up front would be a control, and every control is a question
asked of someone who did not want to be asked.

Continuing opens a *fresh* conversation attached to the work. What comes back is
the state, not several screens of what was said on the way there. Verified: a
second window with no shared transcript answered "is Beta public or invite-only"
correctly from the decision record alone.

### The web, and why it is mostly containment

This system already holds private files, a code runner and a file writer. Adding
untrusted text completes the classic prompt-injection recipe, and no 4B model
reliably resists a well-written injection. **So the line is not held by the
model.** The design is in `WEB.md`; what it comes down to in code:

**Untrusted content raises the risk tier.** The moment a turn ingests a page it
is *tainted*, and for the rest of that turn `write_file`, `run_code` and
anything that creates a standing rule are gated — including a brand-new file,
which is normally free — with the reason naming the page. Remembered approvals
do not carry across that line. The danger was never that a page says something
malicious; it is that the model *acts* on it, and acting is what the gate
already governs. A page can talk the model into trying. It cannot talk its way
through a gate, because the gate is not listening.

**Nothing of yours may appear in a URL.** Not an exotic exploit — just the model
helpfully looking something up with your data in the query string. Every
distinctive run of text the session has read is checked against the URL,
percent- and base64-decoded first.

**The destination is resolved, not pattern-matched.** `127.0.0.1`,
`2130706433`, `[::1]` and a hostname whose owner points it at your router are
the same place and only one of them looks like it. DNS is resolved here and
every address checked, on every redirect hop.

**The page is not what enters the context.** A Wikipedia article extracts to
118,000 characters against a 65,000-character window that is already half full.
So `rank.py` BM25-ranks the page's own passages against what was being looked
for and sends **1.3% of it**. The whole page is on disk, named in the reply,
openable from the card — kept out of the window, not hidden.

### Two failures with the same shape

Both surfaced while building folder grants, and both produced *confidently wrong
answers made entirely of real numbers* — the expensive kind.

Asked for the largest file in Downloads, the model was granted the folder and
then listed `.` — the workspace — reporting that as the answer about Downloads.
Naming the exact path in the tool's reply fixed the choice and exposed the next
one: retyping the path turned a `mu` inside it into `μ` — it had read those
two letters as the Greek
letter. Three runs out of three. **A path is not something a language model
should be asked to copy**, so the grant now hands back the folder's contents
directly.

That got the folder right and the file wrong: an 88 MB PDF, when a 1.7 GB file
was sitting there. Tool results are truncated at 8,000 characters, `entries`
came first in the dict, and a thousand-file folder made a 20,000-character
payload whose tail — containing `largest_file`, the actual answer — was cut off
before the model ever saw it. It then eyeballed the rows that survived.

**Derived answers go before raw data, because truncation eats the tail.**
0/3 → 3/3.

### Reading outside the workspace

`grants.py`. One folder, named by the user, confirmed at a gate with the path in
front of them, listed in the status sheet, revocable in a click.

**Read-only by default; writing is a second, blunter question.** Undo works
because `journal.py` watches a folder, so the two are tied together and cannot
come apart: opening a folder for writing is what puts it under the journal, and
being under the journal is the only reason writing is allowed. A read-only grant
is deliberately *not* walked — the assistant did nothing there, so there is
nothing to reverse. Writable folders have a size ceiling, because being
journalled means the store keeps a copy of everything in them.

A drive root, a home directory and the places credentials live are refused
outright — a grant is meant for "read my Downloads", not "read everything".

### The bug that deleted 89 real files

Worth recording in full, because it is the most dangerous thing that happened
while building this and the mechanism is not obvious.

Granting write access adds a folder to the watched set **during a turn**. The
journal snapshot taken at the start of that turn knew only the workspace, so on
the way out, every file that had been sitting in the newly-watched folder for
years compared as *absent-then-present* — which the diff calls **created**. And
"undo a creation" means "delete it".

Measured on a real Documents folder: one file written, 89 recorded as created,
and a single undo removed all 89. They came back byte-for-byte, verified against
the recorded hashes, because the store is content-addressed and had already
copied them while syncing — but that is luck standing in for design.

The fix is one line of principle: **widening the view is not an event.** A change
counts only if the file was somewhere already being watched when the snapshot
was taken, so `diff` now takes the roots that were in force at snapshot time.

Two smaller failures in the same feature, both of the silent kind:

* With Documents opened, the model wrote to `Documents/note.txt` — *relative*,
  so it landed in a brand-new `Documents` directory **inside** the workspace. It
  reported success, the journal agreed, and the file was nowhere near where the
  user asked. A relative path whose first segment names an opened folder now
  resolves there, but only when the workspace has no such folder of its own.
* Asked to save into Documents, the model first stopped to ask whether to use
  the workspace instead — a real question, correctly left alone by the
  permission check, and still the wrong move, because the user had already said
  where. Refusals now name the call that would fix them, with the argument
  filled in, so the model proposes rather than asks.

### The design law, corrected

This project held one rule hard: *every control is a question, and every question
is a tax on someone who did not want to be asked.* It is why there is no model
picker, no context slider and no thinking toggle — those are measurements, and
asking a person to guess at them gets a worse answer than the machine already
has.

Two different things were conflated under that rule, and the second was a
mistake.

* A control that asks you to decide something the machine can work out **is** a
  tax. Still true, and nothing in the settings panel is one of those.
* A control that shows what already exists and lets you change it is **not a
  question at all.** It is a readout with a handle on it.

Refusing to build the second kind did not reduce the number of questions. It hid
almost everything the app can do behind knowing to ask for it in prose —
watchers, routines, tasks, grants, undo, the web — and it forced every action,
including *pause that rule* and *close that folder*, through a 4B model that
might mis-execute it. A system whose only interface is a small language model
has no escape hatch when the model misbehaves, and that is a bad property to
design in on purpose.

So: **controls for state, settings only for what no measurement can decide.**

`web/controls.js` is almost entirely state — the standing rules that exist, the
work in progress, the folders open, the facts held, the changes made, the
questions waiting. Eight settings sit at the end, each carrying the reason it
could not be worked out instead of asked. And the panel ends by listing what is
*deliberately not* settable and why, because saying that out loud is the point
rather than an omission:

| Not a setting | Because |
|---|---|
| Which model answers | Measured per request against this machine's speed |
| The context window | Measured; the largest that stays on the GPU |
| Thinking on or off | Measured to cost more than it returns on these models |
| Whether code is sandboxed | Not a preference — verified at startup |
| Whether changes can be undone | Not a preference — everything else rests on it |

Every setting changes real behaviour rather than being stored and admired.
Switching the web off **removes the tools from the grammar**, so the model
cannot express a call it would only be refused; switching background work off
stops every sweep without deleting a single rule; the personalisation fields go
into the system prompt, and measurably — with `Be brief. British English.` set,
*"what colour is the sky"* answers **"Blue."**, and without it, a paragraph
about Rayleigh scattering.

### Long jobs

Work that takes twenty minutes should not hold the conversation hostage, and the
only escape before this was Stop — which throws away everything done so far.

After 25 seconds the activity line grows one control: **Leave it running.** The
turn was already an `asyncio` task feeding a queue, so detaching is simply
declining to cancel it: the stream ends, the conversation is free, and the work
finishes into the same digest that watchers and routines report to. It appears
only when a turn is genuinely long, which on this machine is almost never.

### Retrieval that survives paraphrase

FTS5 matches words. Ask about *"hiring"* when the note says *"recruitment"* and
BM25 returns nothing, because nothing was misspelled.

`vectors.py` adds meaning-based retrieval and **fuses it with BM25 by reciprocal
rank fusion** rather than replacing it — vectors are worse than BM25 at exactly
what BM25 is best at, which is a filename, an error code, or a function name,
where the literal string *is* the query. Ranks are used rather than scores
because the two methods produce numbers that are not on the same scale and never
will be; every attempt to normalise them needs a constant tuned per corpus.

**The model arrives with the product.** `setup.py` fetches it on first run
along with everything else the machine is missing, so this is on by default
rather than being a thing to discover. The ladder underneath is unchanged: if
the model is absent for any reason, search stays on words and says so.

### Three measured failures in retrieval, all found by using it

Building it was quick. Making it *right* was three fixes, none of which the code
would have failed a test for:

**A short file was not indexed at all.** `split()` drops fragments under sixty
characters, because a fragment that short is a heading and its vector means
nothing. A 49-character recipe is not a fragment — it is the whole note, and
exactly the kind of thing someone searches for. It was silently absent.
Indexed files went from 5 to 13 on the same workspace.

**Length was masquerading as relevance.** A fetched Wikipedia page split into
113 chunks came top of every query, including *"something to cook for dinner"* —
not because any passage matched, but because a document with 113 chunks gets 113
draws at being vaguely close to anything, and the fusion counted each one. Now
one result per file, keeping its best passage.

**There was no floor, so noise ranked.** Measured over a real workspace: true
matches land between **0.61 and 0.78**, unrelated documents between **0.42 and
0.54**, and the deliberate nonsense query *"xylophone quantum banana"* reached
**0.512** — against that same long page. A floor at 0.55 sits in the gap.
Returning nothing from the meaning side is the right answer to a query with no
meaning match; BM25 still ran, and it is better at literal queries anyway.

After all three: *"something to cook for dinner"* returns `recipe.txt` first — a
query sharing not one word with it — and *"xylophone quantum banana"* returns
nothing at all.

### First run, without a checklist

The expectation gap this product exists to close starts before the first
question is typed. An assistant that opens on *"install Ollama, pull a model,
pick which one, install these six packages"* has already lost the person it was
built for — not because any step is hard, but because every one is a decision
they cannot make yet.

So `setup.py` decides, does it, and says what it is doing. A chat model that
supports tools, an embedding model, the Python packages that turn "write me a
report" into a real `.docx` — checked before fetched, so a second run costs
nothing and an interrupted one resumes.

**Doing it without asking is not the same as doing it silently.** Three
gigabytes arriving on someone's disk is a thing they are entitled to watch, so
the first-run screen shows the file, the fraction and the size remaining.
Packages are installed one at a time rather than as a batch, because a single
failure in a batch takes the whole batch with it and each of these is
independently useful — a machine that cannot build `lxml` should still get Word
documents.

Staleness is why this was not built earlier, so it is the part that is tested
rather than inspected: vectors are keyed on the content hash that produced them,
an unchanged file is never re-embedded, a changed one has its old vectors
deleted rather than outranked, and a deleted file takes its vectors with it.

### Honest capability, per model

`runtime/capability.py` answers "what can this model actually do here" in three
states rather than two. **Available** is measured reliable. **Withheld** is
measured unreliable with nothing to compensate. **Assisted** is the interesting
one: the model alone is not reliable, but the harness closes the gap, so the
feature is offered *with* that compensation and never without it — which is where
most of this system already lives. Arithmetic is not withheld, it is routed
through `calculate`. Code is not withheld, it is sandboxed and made to prove
itself.

Two rules keep it from flattering the model. An **unmeasured** capability is not
reported as available — before the probe has run, a feature stands on its
compensation and says so. And a feature whose honesty rests on a compensation is
**not offered until that compensation is built**: claiming "reversible in one
action" while nothing recorded the changes would have been the most expensive lie
in the product.

### Permission, earned rather than assumed

`run_code` used to ask before every snippet. That was right when it was a bare
subprocess. It is not right now: under the audit-hook policy a snippet cannot
reach the network, start a process, or touch one file you own — it can compute
and print. **Asking permission for something that cannot do harm is a toll, not a
safeguard.**

But an assumed sandbox is not a sandbox. A refactor, a Python version that
changes audit-hook behaviour, a bootstrap that fails to load — any of these turns
the enforcement off silently, and nothing looks different from outside. So the
escape attempts are **executed at startup on the real machine**, and the
permission is waived only if all eight are blocked. If any succeeds, or the check
has not run, every snippet is gated again with a card saying why.

Verified isolation earns the trust. Assumed isolation does not.

The first run of that check reported a breach — and the breach was in the
*probe*: it built its target with `expanduser('~')`, which returned an unexpanded
`~` because the sandbox scrubs `USERPROFILE` from the environment. The write
never left the scratch directory, so nothing was proved either way. **A probe
that cannot reach its target proves nothing**, and one that fails for the wrong
reason is worse than none, because it erodes trust in the check itself.

### Rendering, and the difference between a file and a document

Three failures with one shape — the system treating a model's *structure* as
plain characters:

* **Answers** showed raw markdown while streaming and rearranged at the end, so a
  finished answer read as still-processing. Rendering is now incremental, pinned
  to one render per animation frame.
* **Generated documents** contained the literal characters `**bold**` and tables
  drawn in pipes. A file was produced; it was not a document. `docs.py` now parses
  the same markdown subset into real Word and PDF structures — styled headings,
  bordered tables, list styles, bold runs, monospaced code.
* **Tables did not render** when the model omitted the closing pipe, which it does
  constantly. A leading pipe and a separator row are enough to know the intent,
  and the intent is what should be rendered. Ragged rows are padded rather than
  dropped.

### Warnings that mean something

The grounding check was flagging `number: 1` and the absolute path of a file it
had just created. Both were noise, and **noise is worse than silence — it teaches
people to scroll past the warning that matters.** Three changes:

* Numbers under three digits are never flagged; a fabrication that changes a
  decision is essentially never a single digit.
* Paths are compared by filename, so `comparison_table.docx` and
  `C:\...\AssistantWorkspace\comparison_table.docx` are recognised as one file.
* The adjudicator is given bare values instead of `kind: value` labels — shown a
  label it echoed the label back, which is literally where "number: 1" came from —
  and may only subtract from the list, never add to it. If the adjudicator cannot
  run, nothing is shown at all rather than unadjudicated guesses.

### Knowing when it is stuck

A snippet whose own assertion was wrong got resubmitted four identical times: the
code was fine, the check was not, and the model could not see the difference. The
harness now counts exact repeats of a failing call, tells the model on the second
that *the check itself may be what is wrong*, and if the turn still ends without
an answer, says which call was retried rather than "stopped after 6 steps".

### The interface, and why it looks like this

Three commitments, and the rest follows.

**The conversation is the interface.** Chrome recedes; running text is the only
thing at full contrast. Every action — copy, edit, try again — is invisible until
its row is hovered. Something wanted once a minute should not hold a permanent
place on screen.

**No theme switch.** A toggle is a question, and the operating system has already
answered it. The palette follows `prefers-color-scheme`, and light is a designed
palette rather than an inversion of the dark one.

**Nothing loads from the network**, which is a constraint and also the right
aesthetic call: a system font is the one the reader's eye is already calibrated
to. Neutrals carry a little warmth rather than being pure grey, because a warm
neutral reads as paper and ink instead of as a screen; accents are desaturated,
because a saturated blue on a dark field vibrates.

The interactions that were missing, and are the difference between a demo and
something you work in:

| Action | Why it earns its place |
|---|---|
| **Stop** | The send button becomes it mid-stream — one control, one place to look. Aborting the request cancels the server task, which stops the model rather than letting it finish into a void |
| **Copy** | On any message |
| **Try again** | Same question, fresh answer |
| **Edit a question** | Rewinds the conversation to just before it. Answering an edited question on top of the answer to the old one produces a reply to a conversation that never happened |
| **Copy / Run on code** | Running is offered, never assumed |
| **Select → Ask about this** | Quotes a selection into the composer, so referring to one line is not copy, click, paste, type |
| `Esc`, `↑` | Stop, then close the panel; up-arrow in an empty composer recalls the last question, as a shell would |

### Draft: the editing surface

The right-hand panel has two modes. **Preview** shows a file. **Draft** lets you
change it, and writes it back as you type.

It is deliberately not a separate feature with its own name and its own window. A
file you are looking at and a file you are changing are the same object, and
making them two places means keeping two places in sync.

What is editable is decided by what the bytes are:

* **Text — markdown, code, data, a generated page** — edits in place. Prose gets
  the reading typeface at a comfortable measure; code keeps monospace, tabs and
  indentation. Editing an essay in a code editor is as uncomfortable as editing
  code in a word processor, and the file already says which it is.
* **`.docx` and `.pdf` — not editable here.** The bytes are a rendering, not the
  content, and an editor over them would be an offer to corrupt them. The honest
  path is to edit the markdown they were generated from and rebuild — which is
  why `create_docx` and `create_pdf` take markdown in the first place.

**On whether it should cover code as well as prose: yes, and as one surface.**
The mechanics are identical — open, change, save — and the value differs only in
what surrounds them. Splitting prose editing from code editing would be two
implementations of the same thing, differing in a typeface.

### The loop that compounds

Every failure is already traced with full context. `cases.py` promotes one into a
permanent test in a click; `replay.py` runs them through the real stack.

Two suites, kept apart on purpose:

- **`evals.py`** — 238 assertions, deterministic, no Ollama. Never allowed to be flaky.
- **`replay.py`** — real turns through the real model, graded on *behaviour*
  (did it call the tool, did it ask instead of guessing), never on wording.

Daily use produces friction; friction becomes a case; cases prevent regressions.

---

## Model-agnostic, honestly

1. **Introspection** — every GGUF reports its layers, head counts, head
   dimensions, trained context and capabilities. Enough to reason about a model
   this codebase has never seen. Pull any model, any size.
2. **A curated list** — for models exercised against both suites, carrying what
   introspection cannot reveal. That Phi-4 mini **never asks for clarification
   (0/2 measured)** is in no GGUF header, and it is exactly what the router needs.

Untested models are labelled untested. Not blocked, and not pretended about.

**To support a model properly:** pull it, run `py evals.py`, run the in-app
capability probe, add it to `SUPPORTED` in `catalogue.py` with what the probe
revealed. That is the whole contract.

---

## What the measurements bought

| Request | Routed to | Why |
|---|---|---|
| "What files are in my workspace?" | whichever is loaded | routine — a swap costs more than it saves |
| "Fix the bug in the file" | Qwen3.5 | under-specified — Phi measured 0/2 at asking instead of guessing |
| "Why is this slow?" | the loaded model, thinking on | open-ended — deliberation is free, a reload is not |
| "thanks!" | the loaded model | trivial — no thinking |

Turn latency, same session: **20s cold, then 1.5–1.8s.**

---

## Roadmap

**Done:** streaming; dependency-aware execution; executable verification; ranked
retrieval; the friction→cases loop; multi-instance safety; the journal and undo
(with redo); exact answers over spreadsheets; vision; watchers; routines; tasks;
web access with taint containment; folder grants; long jobs; hybrid retrieval;
the controls panel and settings.

**Web access is built**: [WEB.md](WEB.md) carries the decisions and what came
of them. The one that matters — untrusted content raises the risk tier, so a
page can persuade the model to act and the attempt still meets a gate it cannot
talk its way through.

**Next, in order:**

1. **A real coding surface.** The pieces exist — sandbox, executable
   verification, ranked retrieval, diffs, multi-instance safety. What is missing
   is a file-tree view, multi-file edits as one reviewable changeset, and running
   the project's own tests as the check.
3. **Speculative prefill during the gate.** A confirmation card is dead time on
   the GPU; the next turn's prompt could be prefilling behind it.
4. **Model-swap avoidance by keeping both resident** where VRAM allows. On 6 GB it
   does not; on 12 GB+ it removes the swap cost entirely and makes routing free.
5. **Multi-person.** Last, and only with a real trust model.

---

## Still weak, honestly

- **Phi-4 mini's judgement about when to ask is simply uncorrelated with
  ambiguity.** It guesses when it should ask and asks when it should act. Both
  directions are now measured and routed around, but it means Phi is only safe
  for mechanical work.
- **Phi-4 mini writes poor code.** Asked for a snippet, it bled `calculate`'s date
  syntax into Python. The prompt now fences that, and the checks catch the result,
  but small models remain unreliable code authors — which is what makes the
  executable verification layer load-bearing rather than decorative.
- **The very first turn after launching still waits** for the initial load,
  though warming at startup means it usually finishes before you have typed.
- **The sandbox shares a kernel and a user account.** Audit hooks stop careless
  code, not hostile code.
- **The router's classifier is regex.** 14/14 on its suite, and it will meet a
  sentence that fools it. Cheap and predictable beats clever — but it needs to
  grow from real usage.
- **Calibration takes ~2 minutes per model on first run.**
