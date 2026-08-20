# What it still needs, and in what order

You named co-working, hand-off, routines and scheduling. All four are right, and
they share one root, which is worth naming before the list.

## The frame: the assistant only exists while you are typing at it

Everything it can do today is request → response. But the work a person actually
has is not shaped like that:

* things that happen **on a clock** — every morning, every Friday
* things that happen **in response to something** — a file arrives, a folder changes
* work that **outlives one conversation** — a project you return to on Thursday
* work that **moves between contexts** — chat to code, this window to that one,
  you now to you tomorrow

None of those fit in a turn. So the capability that matters is not another tool;
it is **existing in time** — and that reframes the four things you named as one
programme rather than four features.

---

## Found while thinking about this: it can already see

The model on this machine reports `vision` among its capabilities. It had never
been shown a picture. Measured before building anything:

| Given | Result |
|---|---|
| A bar chart with four labelled bars | **4/4 values read correctly** |
| A screenshot of an error message | Reported the error **and the port number** |

That was a whole capability sitting idle on hardware you already own, costing
nothing. It is now wired up two ways — attach an image to a message, or let it
call `view_image` on a file in the workspace. Both verified end to end.

The general lesson worth keeping: **before adding capability, check what is
already paid for and unused.** That is the cheapest kind of improvement there is.

---

## The one that must come first: undo — **built**

**Nothing autonomous should be built until the workspace can be rewound.**

Right now every write is gated, which works because you are sitting there. A
routine that runs at 9am while you are asleep has no one to ask, and "it edited
eleven files overnight and I don't know which" is the failure that ends trust in
a tool permanently. Confirmation does not scale to unattended work; **reversal
does.**

The design:

* Every write, every generated document, every edit records a **journal entry**:
  path, before-content hash, after-content, who did it, which turn or routine.
* Content-addressed snapshots of the previous version live beside the journal,
  so "undo" is a copy rather than a guess.
* Granularity is the **turn** and the **run**: "undo that answer's changes",
  "undo last night's routine". Not individual files, because that is not how the
  regret arrives.
* The UI is one control on any turn that touched files: *Revert these changes*,
  with the diff.

This also pays for itself immediately in normal use — it is the answer to
"actually, put that back" — and it is what makes everything below safe to build.

### What was built, and what changed in the design

`app/journal.py`, with the durable side in `store.py` and one endpoint each for
reading and reversing. Two decisions moved during the build:

**The journal does not trust tools to declare what they touched.** The plan said
"every write records a journal entry", which would have meant instrumenting
`write_file`, `create_docx` and `create_pdf` — and would have missed the case
that actually needs it: code the model wrote, running in the sandbox, writing
files nobody enumerated. So the recording watches the *workspace*, before and
after each batch of tools, and records what really changed. Measured cost of a
snapshot on an unchanged workspace: **~6 ms**, against turns that take seconds.

**Undo refuses to overwrite your own later edits.** Not in the original design,
and the omission would have been serious: reverting the assistant must never
silently discard work you did on top of it. A file that changed again since the
assistant touched it is left alone and named in the result.

The granularity is the turn, as planned, and the turn number is recovered from
the journal on restart so a new session cannot reuse an old one's number. The
control appears inline on the turn that changed something, and disappears once
used. 19 assertions cover it; the one that matters most is *"undo refuses to
discard the user's later edit"*.

The capability gate now reflects this: `HARNESS["journal"]` is `True`, and
unattended routines remain withheld on the honest ground that the *routines*
machinery does not exist yet — not that reversal is missing.

---

## Then: existing in time

### Watchers — before schedules — **built**

More valuable than a clock for a workspace assistant, and rarely offered.
"When a PDF lands in `Inbox/`, pull out the invoice fields and append them to
`invoices.csv`." The workspace is already indexed and already watched for
multi-window safety; the missing piece is a trigger.

Watchers beat schedules here because the events are *local and real*: a file
appearing is a fact, where "every morning" is a guess about when something is
ready.

#### What was built, and the one line that was costing everything

`app/watch.py`, plus an approval queue and a digest. Four properties carry it,
and none of them is the detection:

* **A file is not acted on until it has stopped moving.** A large PDF being
  copied in exists on disk long before it is complete. A match must be identical
  across two consecutive polls before anything runs — this is the commonest way
  naive file watchers produce confident nonsense.
* **Unattended work never auto-approves.** Measured, first real run: the watcher
  created `summaries.md`, then wanted to *overwrite* it to add the summary, hit
  the gate with nobody there, and stopped — recorded as `waiting`, the question
  kept whole. On return it showed up in the digest with the exact diff, and one
  click resumed the run from where it had stopped.
* **A watcher never reacts to its own output.** Summarise every `.txt` into a
  `.txt` in the same folder and the summary is a new file, which is summarised,
  forever. The journal already knows which files each run touched, so they are
  accounted for. Unattended, this one fills a disk overnight.
* **It says what happened, including nothing.** A run that produced no result is
  recorded as such, because silence and failure look identical to someone who
  was not there.

Setting a watcher on an existing folder marks what is already there as seen
rather than starting a run per file — the difference between a useful feature
and an alarming one.

**The measurement that mattered.** Asked *"whenever a new .txt arrives in Inbox,
write a one-line summary into summaries.md — set that up"*, the model refused to
act. It replied **"Do you want me to set this up now? I need your confirmation
before creating any automated rules"** — asking permission for something the
harness already gates, with the exact arguments on screen. Two questions where
the design allows one.

What followed is the clearest example in this project of chasing a behaviour at
the wrong layer:

| Attempt | Layer | Result |
|---|---|---|
| Strengthened the prompt's rule about clarifying | prompt | 0/4 |
| Deterministic check on the wording, rejected once | code (retry) | 2/4 |
| Tightened the check for parentheticals and "prefer" | code (retry) | 1/6 |
| Removed the `clarify` branch from the grammar on retry | grammar | 2/6 |
| **Deleted `[ALWAYS needs user confirmation]` from the tool listing** | **prompt** | **6/6** |

Every one of those first four was a defence against a symptom. The cause was one
annotation in the tool catalogue that *told the model the tool was gated* — so it
asked to be allowed. Gating is the harness's job and the user's decision; the
model cannot skip a gate, so telling it about one buys nothing and costs a round
trip. Removing that line took it from 1/6 to 6/6 in a single change.

The wording check and the clarify-free retry grammar were kept as a backstop,
but they are no longer load-bearing, and the eval that matters most now is the
one asserting the annotation never comes back.

### Routines — the clock — **built**

"Every weekday at 8, summarise what changed in the project folder and leave it in
`Daily/`." What makes this hard is not the scheduling, it is:

* **Where the result goes.** A routine that produces an answer nobody sees is
  worse than nothing. Results land as files plus a digest you see on return.
* **What happens at a gate.** Unattended work hits confirmation gates. Those
  become an **approval queue** — the work pauses, and you approve or discard it
  in one pass when you come back, seeing exactly what it wanted to do.
* **Cost.** A routine holds the GPU. It should run when the machine is idle, and
  say so if it could not.

#### What was built

`app/routines.py`. The scheduling is about twenty lines; everything that
mattered was elsewhere.

* **A missed run is run late and said to be late.** A laptop is asleep at 08:00
  far more often than it is awake. Silently skipping is what makes people stop
  relying on a routine — you come back at ten and cannot tell whether it ran and
  found nothing or never ran at all. Verified live: a routine two hours overdue
  caught up on the next tick, wrote its file, and the digest showed it with a
  **ran late** badge. Lateness is per-day, so a week away does not produce seven
  runs at once.
* **"Has today's run happened" is asked of a date, not a timestamp.** Arithmetic
  on timestamps goes wrong when a machine sleeps, wakes, or crosses a clock
  change. Comparing `2026-08-20` to `2026-08-20` does not.
* **It waits for the machine rather than competing for it.** A local model is
  the only model, so a routine that starts mid-sentence makes the user's own
  answer slow — and they blame the app, not the routine they set up last week.
  `harness.busy()` counts turns a person is waiting on; background runs defer.
* **Everything else is the watcher machinery**, deliberately. Gates become held
  questions, changes are journalled and reversible, results land in the same
  digest. A routine is a different trigger, not a different kind of work.

**Two bugs the first live run found, and they are mirror images.** A routine's
prompt necessarily says *"this is a scheduled routine, every day at 18:56"* —
which reads as a recurrence to the guard below, so it would have stripped the
very writes the routine exists to perform. And the same framing led the model to
propose `schedule_routine`: scheduling itself, again. It stopped at the gate so
nothing happened, but the run did no work and the queue filled with a question
nobody asked. Left alone it is a self-replication hazard — unattended work that
creates more unattended work. **Background runs now get the opposite rules:
never the recurrence guard, never a standing tool.**

#### The guard that stops "every morning" being done once

Measured while testing setup: asked to write a note *"every weekday at 8am"*,
the model called `write_file` — once, now. The note appeared, the request was
not done, and nothing said so. That is the worst shape of failure: the user sees
a file and assumes the schedule exists.

A recurrence is stated in plain words, so recognising one needs no judgement,
and neither does what follows: a request naming a rhythm is not satisfied by a
single action. Two false positives found while tuning it, both instructive —
`Daily/log.md` matched because *Daily* was a folder name, and *"this daily
report"* because the adverb described the report rather than the work. Paths are
now stripped before matching, and a bare adverb only counts attached to a time.

Live: **5/6** propose `schedule_routine`, and in the sixth the guard visibly
caught a one-off write and the model came back with the schedule.

#### One more waste removed

The dependency check refused `schedule_routine` with *"its arguments contain
'08', which no tool has produced"* — for a routine the user had asked to run
*"at 8am"*. The model was right and the round trip was pure waste. Times are now
compared as times.

### Long jobs

Work that takes twenty minutes should not hold the conversation hostage. Same
machinery as routines: a run, a result, a place it lands.

---

## Hand-off, done properly — **built**

The primitive is not "export a conversation". It is a **Task**: a durable object
holding the goal, the files involved, decisions taken, and what is still open.

One primitive covers all three things you meant:

* *Continue tomorrow* — reopen the task, not the transcript.
* *Chat window to coding window* — both attach to the same task.
* *Routine to you* — the routine leaves its work as a task with open questions.

The transcript is a log and should stay evictable; the task is the state and must
not be. This is also what makes compaction safe at the limit — the summary can
lose detail because the task record holds the decisions.

### What was built

`app/tasks.py`. The design turns on one decision: **the harness maintains the
task, not the model.** A record that is sometimes right is worse than none,
because its whole value is being trustworthy once the conversation is gone — so
files come from the journal, decisions from the confirmation gates, and open
questions from the approval queue. The model contributes the goal, because
nothing else knows it.

There is no button to press. A task appears the first time a conversation
changes something on disk — a conversation that answered a question is not work
to come back to; one that edited your files is.

All three hand-off cases verified:

* **Continue tomorrow / another window** — a second conversation, no shared
  transcript, answered *"is Beta public or invite-only?"* correctly from the
  decision record, and named the file it was working in.
* **Routine to you** — a standing rule set up inside a piece of work remembers
  which work, so what it could not finish waits on that work rather than nowhere.

The side pane now lists **Work in progress** above the conversations, and
continuing one opens a fresh window with the state at the top — because a
conversation that already knows things for no visible reason is unsettling
rather than impressive.

---

## Reach: what it can act on

| Capability | Why it matters | Cost |
|---|---|---|
| **Web** | Designed in [WEB.md](WEB.md); the containment work is the real content | Medium |
| **Structured data** | It reads a CSV as text and does arithmetic in prose. A `query_data` tool over CSV/Excel/SQLite makes "what were Q3 sales" exact rather than plausible | **Low, high value** |
| **Screen capture** | Now that it can see, "what's wrong with this window" becomes possible without you finding a file | Low |
| **Dictation** | Local Whisper. Genuinely useful, but it is another model competing for 6 GB | Medium |
| **Reaching outside the workspace** | **Built.** One folder, confirmed at a gate. Read-only by default; opening it for writing is what puts it under the journal, which is the only reason writing is allowed. Listed and revocable in the status sheet | Done |
| **Email / calendar** | The largest jump in usefulness and the largest jump in risk — it is where the fabrication failures in the original testing came from. Only after undo, only after the web taint rules | High |

`query_data` is the one I would build first of these. The gap between "reads a
spreadsheet as a wall of text" and "answers a question about it exactly" is
enormous, the implementation is small, and it removes a whole class of confident
wrong answers.

---

## `query_data` — what was built

Measured before building it: nothing, because the tool was obviously right. The
interesting measurements came after.

**The model writes SQL; the engine is what makes that safe.** A bespoke JSON
query shape was the tempting design, because the grammar could constrain it. It
was rejected — the model has never seen that shape, whereas SQL is one of the
most represented languages in any training set. Constraining a model to a
dialect it does not know, to avoid one it does, buys syntax and pays in
semantics.

What makes it safe is not a regex over the query string, which is where SQL
guards go to die. The file is loaded into a **private in-memory database**, and
**SQLite's own authorizer callback** vets every operation as the statement is
compiled. Anything that is not a read of the loaded table is refused by the
engine, so comments, casing, whitespace and stacked statements are all beside
the point. Eight refusal cases are covered, including `/* comment */ drop TABLE`
and `SELECT 1; DROP TABLE data`.

Measured on 240 rows of sales data, three graded questions: **3/3 exact.** The
model reliably calls the tool once without a query to see the columns, then
again with a correct `SELECT`. Total revenue, top rep by group-and-sort, row
count — all right, all from SQLite.

### The failure this surfaced

Asked "how many orders are in sales.csv", the model answered **240** — correct,
straight from the engine — and then volunteered *"order IDs ranging from 1000 to
1369."* The real maximum is 1239. The grounding check isolated exactly one
suspect, `1369`, and the second-stage adjudicator — the same 4B model, asked
about its own output — waved it through. Nothing reached the user.

That is the model self-checking, which is the second-weakest layer in the
ordering this project is built on. Where an exact tool ran it does not have to
be: **its rows are the whole truth about the data, so a figure that is not in
them was not reworded, it was invented.** The invariant moved left, from the
model's judgement to a comparison.

Then that fix produced its own measured false positive, which is the more
instructive half: a query returned an average of `106.68958333`, the answer said
`106.69`, and the check called it invented. It was correct. Rounding is a
deterministic relationship, so it is now recognised in code — a figure that is a
presentational rounding of something in the sources is grounded, while `roughly
5100` from `5024` remains a claim. **A warning that cries wolf is one people
learn to scroll past, which costs more than the miss it was meant to prevent.**

Results render as real tables in the transcript, numbers right-aligned in
tabular figures, with the SQL underneath. A tool whose entire purpose is that
the numbers are exact should not present them as JSON the user has to parse in
order to check the answer.

---

## Where recorded cases live — decided

They now ship with the code, in `./cases`, and anything the user records from
their own friction stays in their state directory. `load_cases()` merges both.

The reasoning: a case like *"arithmetic must route through calculate"* is a
statement about this harness, not about whose machine it runs on. Keeping them
only under `STATE_DIR` meant the opposite of what `cases.py` promises — they did
not travel with the code, a fresh install started with none, and clearing state
silently deleted the regression suite. It also meant `evals.py` was asserting on
the contents of the user's own directory, which is how that eval was passing.

---

## Co-working, beyond not overwriting each other

Today two windows cannot lose each other's work. That is the floor, not the
feature. What is missing:

* **Shared attention** — both windows on the same task see each other's progress.
* **Handover with context** — "take this over" moves the task, not a paste.
* **A shared undo** — reverting a change made by the other window must be
  possible, which is another reason the journal comes first.

---

## What I would build, in order

1. ~~**The journal and undo.**~~ **Done.** Everything autonomous depended on it,
   and it improved today's experience on its own.
2. ~~**`query_data`.**~~ **Done.** Small, and it removed a class of wrong
   answers — see below.
3. ~~**Watchers**, with results as files and a digest.~~ **Done.**
4. ~~**Routines** on the same machinery, plus the approval queue.~~ **Done.**
5. ~~**Tasks**, which turn routines and multiple windows into one continuous
   thread of work.~~ **Done.**
6. ~~**Web**, per WEB.md, once the taint rules have undo underneath them.~~
   **Done.** See the *What was built* section of `WEB.md`.

## What I would not build

* **A plugin system.** Every tool added so far earned its place by a measured
  failure. An extension point invites tools nobody has measured, and the harness
  guarantees only hold for tools whose risk tier someone thought about.
* **Agents that spawn agents.** On a 4B model this multiplies the failure rate
  rather than the capability. The single loop with real guardrails outperforms it.
* **A settings screen for any of the above.** The moment routines need a
  preferences panel, the design law has been lost.
