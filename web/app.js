// Frontend. Vanilla on purpose: no build step, no CDN, nothing to fetch — the
// app stays usable with the network unplugged, which is the whole point.
//
// There is no settings UI in this file, and that is deliberate. The runtime
// decides the model, the context window and the thinking budget from
// measurements; this shows what it decided and why. Confidence, made legible.

const $ = (id) => document.getElementById(id);
const thread = $("thread");

let sessionId = localStorage.getItem("session_id") || null;
let busy = false;
let system = null;

// Typing before the page has finished restoring is normal, and it used to
// duplicate the message: boot() would replay the stored transcript on top of a
// turn already in flight. Once the user has acted, restoring is wrong.
let userHasActed = false;

// ------------------------------------------------------------------ rendering

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function clearWelcome() {
  const w = $("welcome");
  if (w) w.remove();
}

function scroll() {
  thread.scrollTop = thread.scrollHeight;
}

// One render per animation frame, no matter how many tokens arrive between them.
// The renderer rebuilds the node, so calling it per token would be quadratic and
// would fight the browser for the frame it is trying to paint.
let renderPending = false;

function scheduleRender(node, getText) {
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(() => {
    renderPending = false;
    const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
    renderMarkdown(node, getText());
    if (atBottom) scroll(); // follow the text, but never yank a reader back down
  });
}

// Every message is wrapped in a turn, which is what carries its actions. The
// actions are invisible until the row is hovered: something wanted once a
// minute should not hold a permanent place on screen.
function addMessage(role, text, flags) {
  clearWelcome();
  const turn = el("div", "turn");
  const n = el("div", `msg ${role}`);
  if (role === "assistant" || role === "clarify") renderMarkdown(n, text);
  else n.textContent = text ?? "";
  (flags || []).forEach((f) => n.appendChild(el("div", "flag", "⚠ " + f)));
  turn.appendChild(n);

  if (role === "user") {
    const index = userTurnCount++;
    turn.appendChild(messageActions.userBar(n, text ?? "", {
      resend: (edited) => resendFrom(index, edited),
    }));
  } else if (role === "assistant" || role === "clarify") {
    turn.appendChild(messageActions.assistantBar(() => n.textContent, {
      regenerate: () => regenerateLast(),
    }));
  }

  thread.appendChild(turn);
  scroll();
  return n;
}

// How many questions have been asked, so an edit knows which one it is undoing.
let userTurnCount = 0;
let lastUserMessage = null;

// Editing a question rewinds the conversation to just before it. Answering an
// edited question on top of the answer to the old one produces a reply to a
// conversation that never happened.
async function resendFrom(index, text) {
  if (busy) return;
  await fetch("/api/rewind", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, index }),
  }).catch(() => {});
  // Everything from that question onwards leaves the screen too, so what is
  // shown matches what the assistant is now working from.
  const turns = [...thread.querySelectorAll(".turn, .tool, .filecard, .confirm, .note, .compacted")];
  let seen = -1;
  for (const node of turns) {
    if (node.querySelector && node.querySelector(".msg.user")) seen += 1;
    if (seen >= index) node.remove();
  }
  userTurnCount = index;
  send(text);
}

function regenerateLast() {
  if (busy || !lastUserMessage) return;
  resendFrom(userTurnCount - 1, lastUserMessage);
}

// A live account of what is happening, while it happens.
//
// A local model can take twenty seconds to answer, and twenty seconds of a
// motionless screen reads as a hang. The work was always visible in the event
// stream; it just was not being shown. This is one line that says what is
// happening now and how long it has been going.
let activityNode = null;
let activityStarted = 0;
let activityTimer = null;

// After this long, the offer to stop watching appears. Short enough to catch a
// job that is going to take minutes, long enough that an ordinary answer never
// sees it -- most turns here finish inside twenty seconds.
const DETACH_AFTER_SECONDS = 25;

function setActivity(text) {
  clearWelcome();
  if (!activityNode) {
    activityNode = el("div", "activity");
    activityNode.appendChild(el("span", "spinner"));
    activityNode.appendChild(el("span", "activity-text"));
    activityNode.appendChild(el("span", "activity-time"));
    thread.appendChild(activityNode);
    activityStarted = Date.now();
    activityTimer = setInterval(() => {
      if (!activityNode) return;
      const seconds = Math.round((Date.now() - activityStarted) / 1000);
      activityNode.querySelector(".activity-time").textContent =
        seconds >= 2 ? seconds + "s" : "";
      // The offer to leave it running, which appears only once the work is
      // genuinely long. Until now the only way to get the conversation back was
      // Stop, which throws away everything done so far.
      if (seconds >= DETACH_AFTER_SECONDS && !activityNode.querySelector(".detach")) {
        const leave = el("button", "detach", "Leave it running");
        leave.title = "Stop watching. It carries on, and appears in the digest "
                    + "when it is done.";
        leave.onclick = async () => {
          leave.disabled = true;
          try {
            await fetch("/api/detach", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ session_id: sessionId }),
            });
          } catch { leave.disabled = false; }
        };
        activityNode.appendChild(leave);
      }
    }, 500);
  }
  activityNode.querySelector(".activity-text").textContent = text;
  scroll();
}

function clearActivity() {
  if (activityTimer) clearInterval(activityTimer);
  activityTimer = null;
  if (activityNode) activityNode.remove();
  activityNode = null;
}

// What a tool is doing, said the way a person would say it.
const TOOL_ACTIVITY = {
  read_file: (a) => `Reading ${a.path || "a file"}`,
  write_file: (a) => `Writing ${a.path || "a file"}`,
  list_directory: () => "Looking through your workspace",
  search_files: (a) => `Looking for ${a.pattern || "files"}`,
  search_content: (a) => `Searching for "${a.pattern || ""}"`,
  search_workspace: (a) => `Searching your workspace for "${a.query || ""}"`,
  calculate: (a) => `Working out ${a.expression || "the numbers"}`,
  run_code: () => "Running the code",
  create_docx: (a) => `Building ${a.path || "a document"}`,
  create_pdf: (a) => `Building ${a.path || "a PDF"}`,
};

function addNote(text) {
  clearWelcome();
  thread.appendChild(el("div", "note", text));
  scroll();
}

// What the assistant just did to your files, and the way back.
//
// This appears inline, at the moment it happens, rather than on a page you
// would visit only after something had already gone wrong. It is one line: what
// changed, and one control. The control disappears once used, because an undo
// button that stays lit after the undo is a second question nobody asked for.
function addChanges(ev) {
  clearWelcome();
  const row = el("div", "changes");
  row.appendChild(icons.icon("file", 14));

  const text = el("div", "changestext");
  text.appendChild(el("span", "changessummary", ev.summary));
  if (!ev.reversible) {
    text.appendChild(el("span", "changeswarn",
      "one of these was too large to keep a copy of"));
  }
  row.appendChild(text);

  // One button that flips between the two directions. Undo without redo is a
  // trap rather than a safety net: one misclick and the work is gone, which
  // makes people hesitate before pressing the button that exists precisely so
  // they need not hesitate.
  const button = el("button", "undobtn");
  button.title = ev.paths.join("\n");
  let undone = false;

  const paint = () => {
    button.textContent = "";
    button.appendChild(icons.icon(undone ? "retry" : "undo", 14));
    button.appendChild(document.createTextNode(undone ? "Redo" : "Undo"));
  };

  button.addEventListener("click", async () => {
    button.disabled = true;
    const goingBack = !undone;
    try {
      const res = await fetch(goingBack ? "/api/undo" : "/api/redo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entry_id: ev.entry_id }),
      });
      const out = await res.json();
      if (!res.ok) throw new Error(out.detail || "that did not work");
      undone = goingBack;
      // Say what actually happened, including what was deliberately not touched.
      // Both directions "put something back", so saying that is ambiguous. Each
      // one names which state the file is now in.
      const names = out.restored.join(", ");
      const done = out.restored.length
        ? (goingBack ? `Undone — ${names} is as it was before.`
                     : `Redone — ${names} is as the assistant left it.`)
        : "Nothing needed changing.";
      const held = out.skipped.length
        ? " Left alone: " + out.skipped.map((s) => `${s.path} (${s.why})`).join(", ") + "."
        : "";
      text.textContent = done + held;
      row.classList.toggle("undone", undone);
      paint();
    } catch (err) {
      text.appendChild(el("span", "changeswarn", String(err.message || err)));
    } finally {
      button.disabled = false;
    }
  });
  paint();
  row.appendChild(button);

  thread.appendChild(row);
  scroll();
}


// A page the assistant read, shown as a source rather than buried in a tool row.
//
// "You can see exactly what it read" is the property that makes web access
// defensible here, and it is worth nothing if the evidence is folded inside a
// collapsed JSON blob. The card names the address, says how much of the page
// was used, and opens the saved copy.
function addSourceCard(ev) {
  const r = ev.result || {};
  if (!ev.ok || !r.url) return;
  clearWelcome();

  const card = el("div", "source");
  card.appendChild(icons.icon("globe", 15));

  const body = el("div", "sourcebody");
  const title = el("div", "sourcetitle", r.title || r.url);
  body.appendChild(title);

  const host = (() => {
    try { return new URL(r.url).hostname.replace(/^www\./, ""); }
    catch { return r.url; }
  })();
  const sub = el("div", "sourcesub");
  sub.appendChild(el("span", null, host));
  if (r.cached) sub.appendChild(el("span", "sourcenote", "already read this turn"));
  else if (r.passages) sub.appendChild(el("span", "sourcenote",
    `${r.passages} passage${r.passages === 1 ? "" : "s"} used`));
  body.appendChild(sub);
  card.appendChild(body);

  const open = icons.iconButton("open", "Open the saved copy", "act");
  open.onclick = () => addFileCard(r.path, true);
  card.appendChild(open);

  thread.appendChild(card);
  scroll();
}

// What a search found, before anything is fetched. The engine is named because
// search quality is most of answer quality, and a user being served by the
// shallow fallback should know that rather than concluding it is stupid.
function addSearchCard(ev) {
  const r = ev.result || {};
  if (!ev.ok || !Array.isArray(r.results)) return;
  clearWelcome();

  const card = el("div", "searchcard");
  const head = el("div", "searchhead");
  head.appendChild(icons.icon("search", 14));
  head.appendChild(el("span", null, r.query || ""));
  card.appendChild(head);

  r.results.slice(0, 5).forEach((item) => {
    const row = el("div", "searchresult");
    row.appendChild(el("div", "searchtitle", item.title || item.url));
    row.appendChild(el("div", "searchsnippet", (item.snippet || "").slice(0, 180)));
    card.appendChild(row);
  });
  if (r.note) card.appendChild(el("div", "searchnote", r.note));
  thread.appendChild(card);
  scroll();
}

// Tools that produce a file end in a card, not a path inside a sentence.
const FILE_PRODUCING = new Set(["write_file", "create_docx", "create_pdf"]);

// Every path that produces a file goes through here, so a card appears whether
// the write streamed or was confirmed. One place to decide, not two.
function maybeFileCard(ev) {
  if (!ev.ok || !FILE_PRODUCING.has(ev.tool)) return;
  const path = ev.result && ev.result.path;
  if (!path) return;
  // Something just written is something you want to look at. It used to be that
  // only a web page opened by itself and everything else waited to be clicked,
  // which meant the normal case — "write this into a file" — ended with a card
  // and no way to see whether the contents were any good without another action.
  addFileCard(path, true);
}

async function addFileCard(path, autoPreview) {
  try {
    const info = await (await fetch("/api/file/info?path=" + encodeURIComponent(path))).json();
    if (info.detail) return;
    clearWelcome();
    thread.appendChild(previewPanel.card(info, { autoPreview }));
    scroll();
  } catch {
    /* the card is a convenience; its absence must never break the turn */
  }
}

function describeTool(ev) {
  const say = TOOL_ACTIVITY[ev.tool];
  return say ? say(ev.arguments || {}) : `Running ${ev.tool}`;
}

function addToolResult(ev) {
  clearWelcome();
  const box = el("details", `tool${ev.ok ? "" : " err"}`);
  const summary = el("summary");
  summary.appendChild(el("span", null, ev.ok ? "·" : "⛔"));
  summary.appendChild(el("span", "name", ev.tool));
  const args = Object.entries(ev.arguments || {})
    .map(([k, v]) => `${k}=${String(v).slice(0, 48)}`)
    .join("  ");
  if (args) summary.appendChild(el("span", "args", args));
  box.appendChild(summary);
  // Rows read as rows. A query whose whole purpose is that the numbers are
  // exact should not present them as a wall of JSON the user has to parse to
  // check the answer against.
  const table = resultTable(ev);
  box.appendChild(table || el("pre", null, JSON.stringify(ev.result, null, 2)));
  if (!ev.ok) box.open = true;
  thread.appendChild(box);
  scroll();
}

// A tool result that is genuinely tabular, drawn as a table. Returns null for
// everything else, which is most things -- this is not a generic JSON viewer.
function resultTable(ev) {
  const r = ev.result || {};
  const rows = Array.isArray(r.rows) ? r.rows
    : Array.isArray(r.sample) ? r.sample : null;
  if (!ev.ok || !rows || !rows.length || typeof rows[0] !== "object") return null;

  const columns = Array.isArray(r.columns) && r.columns.length
    ? r.columns : Object.keys(rows[0]);
  const wrap = el("div", "tablewrap");
  const table = el("table", "resulttable");

  const head = el("tr");
  columns.forEach((c) => head.appendChild(el("th", null, c)));
  table.appendChild(el("thead")).appendChild(head);

  const body = el("tbody");
  // Enough to recognise the shape of the answer; the full result is still in
  // the model's context, and a hundred rows in a transcript is not reading.
  rows.slice(0, 25).forEach((row) => {
    const tr = el("tr");
    columns.forEach((c) => {
      const value = row[c];
      const cell = el("td", typeof value === "number" ? "num" : null,
                      value === null || value === undefined ? "" : String(value));
      tr.appendChild(cell);
    });
    body.appendChild(tr);
  });
  table.appendChild(body);
  wrap.appendChild(table);

  const extra = rows.length - 25;
  if (extra > 0) wrap.appendChild(el("div", "tablenote", `and ${extra} more rows`));
  if (r.truncated) wrap.appendChild(el("div", "tablenote", r.truncated));
  if (r.query) wrap.appendChild(el("code", "tablequery", r.query));
  return wrap;
}

function renderDiff(diff) {
  const pre = el("pre", "diff");
  for (const line of diff.split("\n")) {
    const cls =
      line.startsWith("+") && !line.startsWith("+++") ? "add"
      : line.startsWith("-") && !line.startsWith("---") ? "del"
      : line.startsWith("@@") ? "hunk"
      : null;
    pre.appendChild(el("span", cls, line + "\n"));
  }
  return pre;
}

// The confirmation gate. Exact parameters, never summarised — for an overwrite
// that means a diff, because confirming a 400-line paste is fatigue, not consent.
function addConfirmCard(pending) {
  clearWelcome();
  const card = el("div", "confirm");
  card.appendChild(el("h3", null, `Confirm: ${pending.tool_name}`));
  card.appendChild(el("div", "reason", pending.reason));

  if (pending.diff) {
    card.appendChild(el("div", "argname", "changes"));
    card.appendChild(renderDiff(pending.diff));
    const full = el("details", "fulltext");
    full.appendChild(el("summary", null, "show the complete proposed file"));
    full.appendChild(el("pre", null, String(pending.preview.content ?? "")));
    card.appendChild(full);
  } else {
    for (const [key, value] of Object.entries(pending.preview || {})) {
      card.appendChild(el("div", "argname", key));
      card.appendChild(el("pre", null, String(value)));
    }
  }

  // High-risk actions are never waivable, so the option is not offered for them.
  let remember = null;
  if (pending.risk !== "high" && pending.remembered_scope) {
    const label = el("label", "remember");
    remember = el("input");
    remember.type = "checkbox";
    label.appendChild(remember);
    label.appendChild(el("span", null, "don't ask again for this folder, this session"));
    card.appendChild(label);
  }

  const actions = el("div", "actions");
  const run = el("button", "primary", "Confirm and run");
  const cancel = el("button", "ghost", "Cancel");
  actions.appendChild(run);
  actions.appendChild(cancel);
  card.appendChild(actions);
  thread.appendChild(card);
  scroll();

  const decide = async (approved) => {
    run.disabled = cancel.disabled = true;
    const status = el("div", "reason", approved ? "Running…" : "Cancelled — nothing ran.");
    card.appendChild(status);
    const data = await post("/api/confirm", {
      session_id: sessionId,
      action_id: pending.id,
      approved,
      remember: !!(remember && remember.checked),
    });
    // The card is a question, and once it is answered it is history.
    //
    // It used to sit there afterwards reading "Running…" forever, with two live
    // buttons and a full diff, several screens above the work it had already
    // authorised. Answered questions should settle: one line saying what was
    // decided, the detail still there if it is wanted.
    if (approved) {
      status.textContent = data ? "Approved — it ran." : "Approved, but the reply was lost.";
    }
    card.classList.add("settled");
    actions.remove();
    if (remember && remember.parentElement) remember.parentElement.remove();
    if (data) render(data);
    if (!data || !data.pending) setBusy(false);
  };
  run.onclick = () => decide(true);
  cancel.onclick = () => decide(false);
}

// The first-run panel. One line for what is happening, one bar for how far
// through, and a plain list of what has already been done.
function showSetup(setup) {
  clearWelcome();
  let panel = $("setupPanel");
  if (!panel) {
    panel = el("div", "setup");
    panel.id = "setupPanel";
    thread.appendChild(panel);
  }
  panel.textContent = "";
  panel.appendChild(el("h2", "setuptitle", "Getting this machine ready"));
  panel.appendChild(el("p", "setupwhy",
    "Downloading what it needs and installing the rest. This happens once."));

  panel.appendChild(el("div", "setupstep", setup.step || "Working"));
  if (setup.detail) panel.appendChild(el("div", "setupdetail", setup.detail));

  const bar = el("div", "setupbar");
  const fill = el("span");
  fill.style.width = (setup.percent || 0) + "%";
  bar.appendChild(fill);
  panel.appendChild(bar);

  (setup.done || []).forEach((d) => {
    const row = el("div", "setupdone");
    row.appendChild(icons.icon("check", 13));
    row.appendChild(el("span", null, d));
    panel.appendChild(row);
  });
  (setup.problems || []).forEach((p) =>
    panel.appendChild(el("div", "setupproblem", p)));
  scroll();
}

let lastDecision = null;

function render(data) {
  if (data.session_id) {
    sessionId = data.session_id;
    localStorage.setItem("session_id", sessionId);
  }
  // The streaming path emits usage as an event; this one carries it on the
  // reply. Without this, anything a resumed turn changed about the conversation
  // -- notably going online -- stayed invisible until the next page load.
  if (data.usage) setUsage(data.usage);
  for (const ev of data.events || []) {
    if (ev.type === "routing") {
      lastDecision = ev;
      setChip(ev.summary, "busy");
    } else if (ev.type === "memory") {
      addNote("Remembered: " + ev.facts.join("; "));
    } else if (ev.type === "thinking") {
      thread.appendChild(el("div", "thinking", ev.content));
    } else if (ev.type === "tool_result") {
      // A file created through a confirmed action arrives on this path, not the
      // streaming one. Without this, approving a write produced no card at all
      // and the file was only ever mentioned in prose.
      if (ev.tool === "fetch_url") { addSourceCard(ev); continue; }
      if (ev.tool === "search_web") { addSearchCard(ev); continue; }
      maybeFileCard(ev);
      addToolResult(ev);
    } else if (ev.type === "changes") {
      addChanges(ev);
    } else if (ev.type === "answer") {
      addMessage("assistant", ev.content, ev.flags);
    } else if (ev.type === "clarify") {
      addMessage("clarify", ev.content);
    } else if (ev.type === "error") {
      addMessage("error", ev.message);
    }
  }
  if (data.pending) {
    addConfirmCard(data.pending);
    setBusy(true); // stay locked until the user decides
  }
}

// ------------------------------------------------------------------- plumbing

let inFlight = null;

// One control, two states. While a response is coming the send button stops it:
// the thing you want is always in the place you are already looking.
function setBusy(state) {
  busy = state;
  const button = $("send");
  button.disabled = false;
  button.classList.toggle("stopping", state);
  icons.setIcon(button, state ? "stop" : "send", 18);
  button.title = state ? "Stop (Esc)" : "Send";
  setChip(null, state ? "busy" : "ok");
}

function stopGenerating() {
  if (!inFlight) return;
  inFlight.abort();
  inFlight = null;
  clearActivity();
  addNote("Stopped.");
  setBusy(false);
}

// Context usage. Shown against the window this GPU actually holds, not the one
// the model advertises -- and reaching the end is a handled event, not a wall,
// so the bar informs rather than alarms.
function setUsage(info) {
  const bar = $("usage");
  const fill = $("usageFill");
  if (!info || !info.context) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  const pct = Math.round(info.fraction * 100);
  fill.style.width = pct + "%";
  bar.className = "usage" + (info.fraction >= 0.95 ? " full"
                            : info.fraction >= info.compact_at ? " high" : "");
  // A conversation that can reach the internet must never look identical to one
  // that cannot.
  const chip = $("chip");
  if (chip) chip.classList.toggle("online", !!info.online);
  const badge = $("onlineBadge");
  if (badge) badge.hidden = !info.online;

  const used = info.prompt_tokens.toLocaleString();
  const limit = Math.round(info.context / 1024) + "k";
  bar.title = `${used} of ${limit} tokens in context (${pct}%). ` +
    `At ${Math.round(info.compact_at * 100)}% the earlier turns are summarised ` +
    "automatically so the conversation keeps going.";
}

function setChip(text, state) {
  if (text) $("chipText").textContent = text;
  else if (lastDecision) $("chipText").textContent = lastDecision.summary;
  $("chipDot").className = "dot" + (state === "ok" ? "" : " " + state);
}

async function post(url, body) {
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      addMessage("error", `${resp.status}: ${(await resp.text()).slice(0, 300)}`);
      return null;
    }
    return await resp.json();
  } catch (err) {
    addMessage("error", "Backend unreachable: " + err.message);
    return null;
  }
}

// The streaming turn. Words appear as they are generated; everything else --
// tool receipts, confirmation cards, grounding flags -- arrives on the same
// channel, in order, so the thread reads as one continuous account of what
// happened rather than a result that materialises at the end.
async function send(text) {
  userHasActed = true;
  lastUserMessage = text;
  addMessage("user", text);
  setBusy(true);
  // "Getting started" describes the app, not the request — it reads like a setup
  // wizard, and it is the first thing shown after every single question. What is
  // actually happening is that the question has been read and is being thought
  // about, so that is what it says.
  setActivity("Reading your question");

  // Attached files travel with the message: their contents are already read, so
  // the assistant is given the text rather than a path it has to go and fetch.
  let payloadText = text;
  // Images go to the model as pictures, not as a description of a picture.
  const imagePaths = attached
    .filter((f) => f.path && /\.(png|jpe?g|webp|gif|bmp)$/i.test(f.path))
    .map((f) => f.path);
  if (attached.length) {
    const parts = attached
      .filter((f) => f.path)
      .map((f) => f.text
        ? `--- attached file: ${f.name} (saved as ${f.path}) ---\n${f.text}`
        : `--- attached file: ${f.name} (saved as ${f.path}); ${f.note || "not readable as text"} ---`);
    if (parts.length) payloadText = text + "\n\n" + parts.join("\n\n");
    attached = [];
    renderAttachments();
  }

  let streamingNode = null;
  let streamed = "";

  const handle = (ev) => {
    switch (ev.type) {
      case "session":
        sessionId = ev.session_id;
        localStorage.setItem("session_id", sessionId);
        break;
      case "routing":
        lastDecision = ev;
        setChip(ev.summary, "busy");
        setActivity(ev.think ? "Thinking it through" : "Working on it");
        // A model switch means a real reload. Saying so turns twenty seconds of
        // apparent hang into twenty seconds of visible, explained work.
        if (ev.load_hint) addNote(ev.load_hint);
        break;
      case "usage":
        setUsage(ev);
        break;
      case "compacted": {
        // Announced, never silent: an assistant that quietly forgets is one you
        // stop trusting with long work.
        const note = el("div", "compacted");
        note.appendChild(el("b", null, `Summarised ${ev.folded} earlier messages `));
        note.appendChild(el("span", null,
          ev.summarised ? "to make room — the details below were kept exactly."
                        : "to make room."));
        if (ev.ledger) note.appendChild(el("div", null, ev.ledger));
        clearWelcome();
        thread.appendChild(note);
        scroll();
        break;
      }
      case "memory":
        addNote("Remembered: " + ev.facts.join("; "));
        break;
      case "delta":
        clearActivity();
        if (!streamingNode) {
          streamingNode = addMessage("assistant", "");
          streamed = "";
        }
        streamed += ev.content;
        // Formatted as it arrives. Showing raw markdown during the stream and
        // converting at the end made the answer look like it was still being
        // processed after it had finished — the words were there, but they read
        // as a work in progress until they suddenly rearranged.
        //
        // Re-rendering on every token would be wasteful, so renders are pinned
        // to the frame rate: at most one per repaint, however fast tokens land.
        scheduleRender(streamingNode, () => streamed);
        break;
      case "answer_end":
        // The text is already on screen; this only attaches what could not be
        // known until the answer was complete.
        if (!streamingNode) streamingNode = addMessage("assistant", ev.content);
        else renderMarkdown(streamingNode, ev.content);
        (ev.flags || []).forEach((f) => streamingNode.appendChild(el("div", "flag", "⚠ " + f)));
        streamingNode = null;
        break;
      case "tool_result":
        if (ev.tool === "fetch_url") { addSourceCard(ev); break; }
        if (ev.tool === "search_web") { addSearchCard(ev); break; }
        addToolResult(ev);
        maybeFileCard(ev);
        setActivity("Working out what to do next");
        break;
      case "changes":
        addChanges(ev);
        break;
      case "detached":
        clearActivity();
        addNote("Left running. " + ev.note + ".");
        setBusy(false);
        break;
      case "deferred":
        addNote(ev.kind === "declared"
          ? `Waiting on the result before ${ev.tool} — continuing with the real value.`
          : `Held back ${ev.tool}: ${ev.reason}. Continuing with the real result.`);
        break;
      case "clarify":
        clearActivity();
        addMessage("clarify", ev.content);
        break;
      case "pending":
        clearActivity();
        addConfirmCard(ev);
        break;
      case "error":
        clearActivity();
        addMessage("error", ev.message);
        break;
    }
  };

  let sawPending = false;
  try {
    // Held so Stop can abort it. Aborting the request closes the stream, which
    // cancels the task on the server, which stops the model mid-sentence rather
    // than letting it finish into a void.
    inFlight = new AbortController();
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: payloadText,
                             images: imagePaths }),
      signal: inFlight.signal,
    });
    if (!resp.ok) {
      addMessage("error", `${resp.status}: ${(await resp.text()).slice(0, 300)}`);
      setBusy(false);
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      // SSE frames are separated by a blank line; a partial frame stays in the
      // buffer until the rest of it arrives.
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) {
        const line = frame.trim();
        if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.type === "pending") sawPending = true;
        handle(ev);
      }
    }
  } catch (err) {
    // A stop is a decision, not a failure, and should not be reported as one.
    if (err.name !== "AbortError") addMessage("error", "Connection lost: " + err.message);
  } finally {
    inFlight = null;
  }

  clearActivity();
  if (!sawPending) setBusy(false);
}

$("composer").onsubmit = (e) => {
  e.preventDefault();
  if (busy) return stopGenerating();
  const text = $("input").value.trim();
  if (!text) return;
  $("input").value = "";
  $("input").style.height = "auto";
  send(text);
};

// Grow with the text, up to a limit. A one-line box that never grows makes
// people write shorter prompts than they meant to.
$("input").addEventListener("input", () => {
  const box = $("input");
  box.style.height = "auto";
  box.style.height = Math.min(box.scrollHeight, 200) + "px";
});

$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});

// ---------------------------------------------------------------- the sheet

function openSheet(build) {
  const body = $("sheetBody");
  body.innerHTML = "";
  const inner = document.querySelector("#sheet .sheet-inner");
  if (inner) inner.classList.remove("wide");
  body.scrollTop = 0;
  build(body);
  $("sheet").hidden = false;
}
$("sheetClose").onclick = () => ($("sheet").hidden = true);
$("sheet").onclick = (e) => {
  if (e.target === $("sheet")) $("sheet").hidden = true;
};

// The chip explains the decision instead of offering to override it.
// The status sheet, rebuilt.
//
// The old one was a wall of sentences over a bordered grid: everything present,
// nothing scannable. The questions people actually bring to it are "how fast is
// this", "how much room is left", and "why did it pick that" — so those are a
// headline number, a fact list, and a short reason, in that order.
$("chip").onclick = async () => {
  system = await (await fetch("/api/system")).json();
  // Fetched alongside the system readout so the sheet still renders in one
  // pass. An async builder would paint the panel and then fill it in, which
  // reads as a glitch on a panel this small.
  let openFolders = [];
  try {
    openFolders = (await (await fetch("/api/grants")).json()).grants || [];
  } catch { /* the sheet is a readout; its extras must not break it */ }

  openSheet((body) => {
    const profiles = Object.entries(system.profiles || {});
    const primary = profiles.length ? profiles[0][1] : null;

    body.appendChild(el("h2", null, "This machine"));
    body.appendChild(el("p", null, system.machine_description));

    // The two numbers that answer the question, at a size you can read at a
    // glance rather than buried in a paragraph.
    if (primary) {
      const stats = el("div", "stat-row");
      const stat = (value, label) => {
        const box = el("div", "stat");
        box.appendChild(el("div", "stat-value", value));
        box.appendChild(el("div", "stat-label", label));
        return box;
      };
      stats.appendChild(stat(Math.round(primary.tokens_per_second) + " tok/s",
                             "measured here"));
      stats.appendChild(stat(Math.round(primary.max_context / 1024) + "k",
                             "context that stays on the GPU"));
      // Deliberately only numbers here. A model name set at 26px next to two
      // figures reads as a third measurement and is not one; it belongs in the
      // fact list below, where a name is what the row is for.
      body.appendChild(stats);
    }

    const fact = (key, value, tone) => {
      const row = el("div", "factrow");
      row.appendChild(el("span", "k", key));
      row.appendChild(el("span", "v" + (tone ? " " + tone : ""), value));
      return row;
    };

    // ---- this conversation
    if (lastDecision) {
      body.appendChild(el("h3", null, "This conversation"));
      const list = el("ul", "why");
      (lastDecision.reasons || []).forEach((r) => list.appendChild(el("li", null, r)));
      body.appendChild(list);
    }

    // ---- folders opened up, and the way to close them
    //
    // Anything that reaches outside the workspace must be visible somewhere the
    // user can find it without remembering it exists, and revocable in one
    // click. A permission you cannot see is a permission you cannot withdraw.
    {
      const open = openFolders;
      if (open.length) {
        body.appendChild(el("h3", null, "Folders it can read"));
        body.appendChild(el("p", "muted",
          "Outside the workspace, read-only — it cannot write to these."));
        open.forEach((g) => {
          const row = el("div", "grantrow");
          const text = el("div", "granttext");
          text.appendChild(el("div", "grantpath", g.path));
          if (g.reason) text.appendChild(el("div", "grantwhy", g.reason));
          row.appendChild(text);
          const close = icons.iconButton("close", "Close this folder", "act");
          close.onclick = async () => {
            close.disabled = true;
            await fetch("/api/grants?path=" + encodeURIComponent(g.path),
                        { method: "DELETE" }).catch(() => {});
            row.remove();
          };
          row.appendChild(close);
          body.appendChild(row);
        });
      }
    }

    // ---- what this model can carry
    //
    // The honest version of "what can it do". A 4B model is not a small large
    // model, and the three states say which parts it carries alone, which parts
    // the harness carries for it, and which are not offered at all.
    if (primary && primary.features) {
      body.appendChild(el("h3", null, "What this model can do"));
      if (primary.features_summary) {
        body.appendChild(el("p", "muted", primary.features_summary));
      }
      const order = { available: 0, assisted: 1, withheld: 2 };
      Object.entries(primary.features)
        .sort((a, b) => order[a[1].state] - order[b[1].state])
        .forEach(([name, info]) => {
          const row = el("div", "featurerow");
          const mark = el("span", "featurestate " + info.state);
          mark.appendChild(icons.icon(
            info.state === "available" ? "check"
            : info.state === "assisted" ? "retry" : "close", 13));
          row.appendChild(mark);
          const text = el("div", "featuretext");
          text.appendChild(el("div", "featurename", name));
          if (info.why) text.appendChild(el("div", "featurewhy", info.why));
          row.appendChild(text);
          body.appendChild(row);
        });
    }

    // ---- what is loaded
    const res = system.residency || {};
    if (res.primary) {
      body.appendChild(el("h3", null, "Loaded"));
      body.appendChild(fact("Resident", res.resident.join(", ")));
      body.appendChild(fact("Why one", res.note.replace(/^.*?, so /, "")));
      const host = system.host || {};
      if (host.holding) body.appendChild(fact("Keeping Ollama alive", "yes"));
      const retired = res.retired || {};
      Object.keys(retired).forEach((m) => body.appendChild(fact(m, "not used here", "bad")));
    }

    // ---- the ladder, which is the honest bit
    for (const [id, p] of profiles) {
      body.appendChild(el("h3", null, id + (p.tested ? "" : " · untested")));
      const table = el("table", "ladder");
      const head = el("tr");
      ["context", "on GPU", "VRAM", "speed"].forEach((h) => head.appendChild(el("th", null, h)));
      table.appendChild(head);
      for (const r of p.rungs || []) {
        const tr = el("tr", r.context === p.max_context ? "chosen" : null);
        tr.appendChild(el("td", null, r.context / 1024 + "k"));
        tr.appendChild(el("td", r.fits_on_gpu ? "good" : "bad", r.fits_on_gpu ? "yes" : "spills"));
        tr.appendChild(el("td", null, Math.round(r.vram_mb) + " MB"));
        tr.appendChild(el("td", null, r.tokens_per_second.toFixed(0) + " tok/s"));
        table.appendChild(tr);
      }
      body.appendChild(table);
      if (p.trained_context > p.max_context) {
        body.appendChild(el("p", null,
          `Advertised as ${Math.round(p.trained_context / 1024)}k of context. ` +
          `${p.max_context / 1024}k fits this GPU; above that it runs on the CPU at ` +
          "about half the speed, so it stays here."));
      }
    }

    // ---- safety
    const sb = system.sandbox || {};
    if (sb.checked_at) {
      body.appendChild(el("h3", null, "Code execution"));
      body.appendChild(fact("Sandbox", sb.verified ? "verified at startup" : "NOT verified",
                            sb.verified ? "good" : "bad"));
      body.appendChild(fact("Escape attempts blocked",
                            `${sb.probes || 0} of ${sb.probes || 0}`,
                            sb.verified ? "good" : "bad"));
      body.appendChild(fact("Asks before running", sb.verified ? "no — it cannot reach anything" : "yes"));
    }

    // ---- memory
    body.appendChild(el("h3", null, "Remembered about you"));
    const memBox = el("div");
    body.appendChild(memBox);
    fetch("/api/memory").then((r) => r.json()).then((facts) => {
      if (!facts.length) {
        memBox.appendChild(el("p", "muted",
          "Nothing yet. Say \u201cremember that\u2026\u201d and it persists across conversations."));
        return;
      }
      facts.forEach((f) => {
        const row = el("div", "memrow");
        row.appendChild(el("span", null, f.fact));
        const del = icons.iconButton("trash", "Forget this", "act danger");
        del.onclick = async () => {
          await fetch("/api/memory/" + encodeURIComponent(f.subject), { method: "DELETE" });
          row.remove();
        };
        row.appendChild(del);
        memBox.appendChild(row);
      });
    });

    // ---- workspace activity and cases, only when there is something to say
    fetch("/api/instances").then((r) => r.json()).then((info) => {
      if (!info.peers.length && !info.recent_activity.length) return;
      body.appendChild(el("h3", null, "This workspace"));
      if (info.peers.length) {
        body.appendChild(fact("Other windows open", String(info.peers.length)));
      }
      info.recent_activity.slice(0, 4).forEach((a) =>
        body.appendChild(fact(a.action + " " + a.path,
                              a.mine ? "this window" : "another window")));
    });

    fetch("/api/cases").then((r) => r.json()).then((data) => {
      body.appendChild(el("h3", null, "Regression cases"));
      body.appendChild(el("p", "muted",
        `${data.cases.length} saved from real failures. Run them with: py replay.py`));
      if (data.promotable.length) {
        data.promotable.slice(0, 3).forEach((f) => {
          const row = el("div", "memrow");
          row.appendChild(el("span", null, f.message.slice(0, 52)));
          const add = el("button", null, "make a test");
          add.onclick = async () => {
            await fetch("/api/cases", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                name: f.message.slice(0, 50),
                messages: [f.message],
                expect: f.suggested_expect,
              }),
            });
            add.textContent = "saved";
            add.disabled = true;
          };
          row.appendChild(add);
          body.appendChild(row);
        });
      }
    });

    const recal = el("button", "ghost", "Re-measure this machine");
    recal.style.marginTop = "28px";
    recal.onclick = async () => {
      recal.disabled = true;
      recal.textContent = "Measuring\u2026";
      await fetch("/api/recalibrate", { method: "POST" });
      $("sheet").hidden = true;
      boot();
    };
    body.appendChild(recal);
  });
};

$("newChat").onclick = () => {
  localStorage.removeItem("session_id");
  location.reload();
};

// Continuing a piece of work opens a *fresh* conversation attached to it, not
// the old transcript. That is the whole point of the distinction: what comes
// back is the state -- which files, what was settled, what is still open -- and
// not several screens of what was said on the way there.
window.continueWork = async (task) => {
  const fresh = "s" + Date.now().toString(36);
  try {
    await fetch("/api/tasks/" + task.id + "/attach", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: fresh }),
    });
  } catch {
    return;
  }
  localStorage.setItem("session_id", fresh);
  location.reload();
};

// ------------------------------------------------------------- attachments

// Files the user brings. Uploaded immediately so the extraction is done before
// the turn starts, and named in the message so the assistant knows they exist
// rather than being told about them in prose it has to parse.
let attached = [];

function renderAttachments() {
  const box = $("attachments");
  box.textContent = "";
  box.hidden = attached.length === 0;
  attached.forEach((file, index) => {
    const chip = el("span", "attachment");
    chip.appendChild(el("span", "attachment-name", file.name));
    chip.appendChild(el("span", "attachment-sub",
      file.characters ? `${previewPanel.humanSize(file.bytes)} · read` : file.note || "saved"));
    const remove = el("button", null, "✕");
    remove.onclick = () => {
      attached.splice(index, 1);
      renderAttachments();
    };
    chip.appendChild(remove);
    box.appendChild(chip);
  });
}

async function uploadFiles(fileList) {
  for (const file of fileList) {
    const pending = { name: file.name, bytes: file.size, note: "reading…" };
    attached.push(pending);
    renderAttachments();
    try {
      const form = new FormData();
      form.append("file", file);
      const resp = await fetch("/api/upload", { method: "POST", body: form });
      const info = await resp.json();
      Object.assign(pending, resp.ok ? info : { note: info.detail || "could not read" });
    } catch (err) {
      pending.note = "upload failed";
    }
    renderAttachments();
  }
}

$("attach").onclick = () => $("fileInput").click();
$("fileInput").onchange = (e) => {
  uploadFiles([...e.target.files]);
  e.target.value = "";
};

// Dropping a file anywhere on the window attaches it.
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer && e.dataTransfer.files.length) uploadFiles([...e.dataTransfer.files]);
});

// Running a snippet from an answer: opt-in, one block at a time. The code is
// sent as a normal request, so it passes through the same sandbox and the same
// confirmation rules as anything else.
document.addEventListener("assistant:run-code", async (event) => {
  const { code, button } = event.detail;
  if (busy) {
    button.disabled = false;
    button.textContent = "Run";
    return;
  }
  await send("Run this exact code and show me the output:\n\n```python\n" + code + "\n```");
  button.disabled = false;
  button.textContent = "Run";
});

$("previewClose").onclick = () => previewPanel.close();
$("previewEdit").onclick = () => previewPanel.toggleEdit();
$("previewOpen").onclick = () => {
  const file = previewPanel.currentFile();
  if (file) {
    fetch("/api/file/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: file.path }),
    });
  }
};

// Selecting part of an answer offers to bring it into the composer, so quoting
// a specific line does not mean copy, click, paste, and type "about this bit".
messageActions.watchSelection(thread, (text) => {
  const input = $("input");
  const quoted = text.split("\n").map((line) => "> " + line).join("\n");
  input.value = (input.value ? input.value + "\n\n" : "") + quoted + "\n\n";
  input.focus();
  input.dispatchEvent(new Event("input"));
  input.setSelectionRange(input.value.length, input.value.length);
});

document.addEventListener("keydown", (event) => {
  // Escape stops a response, then closes the panel. Both are "undo the thing
  // currently happening", in the order you would want them.
  if (event.key === "Escape") {
    if (busy) return stopGenerating();
    if (!$("preview").hidden && document.activeElement.tagName !== "TEXTAREA") {
      previewPanel.close();
    }
  }
  // Up-arrow in an empty composer edits the last question, as a shell would.
  if (event.key === "ArrowUp" && document.activeElement === $("input")
      && !$("input").value && lastUserMessage) {
    event.preventDefault();
    $("input").value = lastUserMessage;
    $("input").dispatchEvent(new Event("input"));
  }
});

// The chrome's icons. Drawn rather than typed, so weight is consistent and
// nothing depends on a font shipping the glyph.
function paintChrome() {
  icons.setIcon($("historyToggle"), "menu", 18);
  icons.setIcon($("newChat"), "plus", 18);
  icons.setIcon($("controlsToggle"), "sliders", 18);
  icons.setIcon($("historyNew"), "plus", 16);
  icons.setIcon($("historyClose"), "close", 16);
  icons.setIcon($("attach"), "plus", 18);
  icons.setIcon($("send"), "send", 18);
  icons.setIcon($("previewOpen"), "open", 16);
  icons.setIcon($("previewClose"), "close", 16);
  icons.setIcon($("sheetClose"), "close", 16);
}

// ---------------------------------------------------------------- history

sessionsPane.onOpen((id) => {
  localStorage.setItem("session_id", id);
  location.reload();
});
$("historyToggle").onclick = () => sessionsPane.toggle();
$("controlsToggle").onclick = () => controlsPanel.open();
$("historyClose").onclick = () => sessionsPane.close();
$("historyNew").onclick = () => {
  localStorage.removeItem("session_id");
  location.reload();
};

// ----------------------------------------------------------------------- boot

function renderExpectations(box, system) {
  box.innerHTML = "";
  const profiles = Object.entries(system.profiles || {});
  const cal = system.calibration || {};

  if (!profiles.length) {
    const line = cal.status === "running"
      ? `Measuring what this machine can do${cal.context ? " · " + cal.context + " context" : ""}…`
      : cal.status === "waiting"
      ? "Waiting for Ollama to answer — this resolves itself, nothing to do."
      : "No calibrated models yet.";
    box.appendChild(el("div", "row", line));
    return;
  }
  // Set expectations with measured numbers, before the first disappointment
  // rather than after it.
  for (const [id, p] of profiles) {
    const row = el("div", "row");
    row.appendChild(el("b", null, id));
    row.appendChild(el("span", null,
      `${p.tokens_per_second.toFixed(0)} tok/s · ${p.max_context / 1024}k context`));
    box.appendChild(row);
  }
}


// ------------------------------------------------- what happened while you were away
//
// Standing rules act on files without being asked again, which raises a
// question the rest of the app does not have to answer: how does someone find
// out what happened when they were not here?
//
// Not a notification per run -- forty files arriving is one thing that
// happened, not forty. Not a permanent panel either, because on almost every
// load there is nothing to say and a control that is usually empty is a control
// people stop reading. It appears at the top of the thread when there is
// something, and it is gone once looked at.

async function showDigest() {
  let data;
  try {
    data = await (await fetch("/api/watchers")).json();
  } catch {
    return; // the digest is an extra; its absence must never break a load
  }
  const digest = data.digest || {};
  const runs = digest.runs || [];
  if (!runs.length && !digest.waiting) return;

  // The welcome stays. On a first run of the day this is the only thing on
  // screen besides it, and replacing the page's own introduction with a report
  // about background work would be the tail wagging the dog.
  const card = el("div", "digest");

  const head = el("div", "digesthead");
  head.appendChild(icons.icon("clock", 15));
  const parts = [];
  const c = digest.counts || {};
  if (c.done) parts.push(`${c.done} ${c.done === 1 ? "change" : "changes"}`);
  if (c.nothing) parts.push(`${c.nothing} with nothing to do`);
  if (c.failed) parts.push(`${c.failed} that failed`);
  head.appendChild(el("span", "digesttitle",
    parts.length ? `While you were away: ${parts.join(", ")}`
                 : "While you were away"));
  card.appendChild(head);

  runs.slice(0, 6).forEach((run) => {
    const row = el("div", "digestrow");
    row.appendChild(el("span", "digeststatus " + run.status, ""));
    const text = el("div", "digesttext");
    text.appendChild(el("div", "digestpath", run.path));
    const line = el("div", "digestsummary", run.summary || run.status);
    // A routine that ran late must say so. Otherwise "ran and found nothing" and
    // "never ran, then caught up at eleven" look identical, and the schedule
    // stops meaning anything.
    if (run.late) line.appendChild(el("span", "digestlate", "ran late"));
    text.appendChild(line);
    row.appendChild(text);
    card.appendChild(row);
  });
  if (runs.length > 6) {
    card.appendChild(el("div", "digestmore", `and ${runs.length - 6} more`));
  }

  // Questions the unattended work stopped to ask. These are the reason the
  // digest is not purely informational: something is actually waiting.
  if (digest.waiting) {
    const held = await (await fetch("/api/approvals")).json();
    (held.approvals || []).forEach((item) => card.appendChild(approvalRow(item)));
  }

  const dismiss = el("button", "digestdone", "Got it");
  dismiss.addEventListener("click", async () => {
    await fetch("/api/digest/seen", { method: "POST" }).catch(() => {});
    card.remove();
  });
  card.appendChild(dismiss);

  thread.insertBefore(card, thread.firstChild);
}

// One held question, answered here rather than by reopening the run. The wording
// is deliberately in the past tense about the trigger and the present about the
// decision: this already happened, and it is still waiting on you.
function approvalRow(item) {
  const row = el("div", "approval");
  const what = item.payload || {};
  row.appendChild(el("div", "approvalwhat",
    `${what.tool_name}: ${item.reason || "needs your say-so"}`));

  const args = Object.entries(what.arguments || {})
    .map(([k, v]) => `${k} = ${String(v).slice(0, 120)}`)
    .join("\n");
  if (args) row.appendChild(el("pre", "approvalargs", args));
  if (what.diff) row.appendChild(renderDiff(what.diff));

  const actions = el("div", "approvalactions");
  const decide = async (approved, button) => {
    [...actions.children].forEach((b) => (b.disabled = true));
    try {
      const res = await fetch("/api/approvals/" + item.id, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved, remember: false }),
      });
      const out = await res.json();
      if (!res.ok) throw new Error(out.detail || "could not answer that");
      row.textContent = approved
        ? "Approved — it carried on from where it stopped."
        : "Declined — nothing was changed.";
      row.className = "approval settled";
      // Whatever it did on resuming belongs in the thread like any other work.
      (out.events || []).forEach((ev) => {
        if (ev.type === "changes") addChanges(ev);
        else if (ev.type === "tool_result") { addToolResult(ev); maybeFileCard(ev); }
      });
      if (out.pending) addConfirmCard(out.pending);
    } catch (err) {
      [...actions.children].forEach((b) => (b.disabled = false));
      row.appendChild(el("div", "flag", String(err.message || err)));
    }
  };

  const yes = el("button", "primary", "Approve");
  yes.addEventListener("click", () => decide(true, yes));
  const no = el("button", "ghost", "Discard");
  no.addEventListener("click", () => decide(false, no));
  actions.appendChild(yes);
  actions.appendChild(no);
  row.appendChild(actions);
  return row;
}

async function boot() {
  paintChrome();
  // Appearance is applied from the stored settings before anything renders, so
  // a chosen theme survives a restart rather than being set and lost.
  controlsPanel.applyAppearance();
  const restoreId = sessionId;
  try {
    system = await (await fetch("/api/system")).json();
  } catch {
    setChip("backend unreachable", "down");
    return;
  }

  // First run: the machine is being made ready. Shown rather than hidden --
  // three gigabytes arriving on someone's disk is a thing they are entitled to
  // watch happen, and a silent five-minute wait reads as a broken app.
  try {
    const setup = await (await fetch("/api/setup")).json();
    if (setup.status === "working") {
      showSetup(setup);
      setTimeout(boot, 1500);
      return;
    }
    if (setup.status === "ready" && (setup.problems || []).length) {
      addNote("Setup finished with something missing: " + setup.problems.join("; "));
    }
    const panel = $("setupPanel");
    if (panel) panel.remove();
  } catch { /* setup is an extra; never let it block a load */ }

  const machineLine = $("machineLine");
  if (machineLine) machineLine.textContent = system.machine_description;
  const box = $("expectations");
  if (box) renderExpectations(box, system);

  const cal = system.calibration || {};
  const profiles = Object.entries(system.profiles || {});
  if (cal.status === "running") {
    setChip("measuring your hardware…", "busy");
    setTimeout(boot, 2500); // calibration is a one-time cost; show it finishing
  } else if (cal.status === "waiting") {
    // Waiting for Ollama is normal on startup, and it resolves itself. Say what
    // is happening rather than showing an empty system that looks broken.
    setChip("waiting for Ollama…", "busy");
    setTimeout(boot, 3000);
  } else {
    setChip(profiles.length ? "ready" : "no models found", profiles.length ? "ok" : "down");
  }

  // The id as it was when the page loaded. A stream that starts meanwhile sets
  // its own session id, and restoring that one would replay the live turn.
  if (restoreId && !userHasActed) {
    const s = await (await fetch("/api/session/" + restoreId)).json();
    if ((s.transcript || []).length) clearWelcome();
    if (thread.querySelector(".msg")) return;  // already rendered
    userTurnCount = 0;
    for (const item of s.transcript || []) {
      if (item.role === "user") { lastUserMessage = item.content; addMessage("user", item.content); }
      else if (item.role === "tool") addToolResult(item);
      else if (item.role === "assistant")
        addMessage(item.kind === "clarify" ? "clarify" : "assistant", item.content, item.flags);
    }
    if (s.decision) {
      lastDecision = s.decision;
      setChip(s.decision.summary, "ok");
    }
    if (s.usage) setUsage(s.usage);
    if (s.pending) {
      addConfirmCard(s.pending);
      setBusy(true);
    }
  }

  showDigest();
  showWorkHeader();
}

// A quiet line saying which piece of work this window belongs to. Without it, a
// conversation continued from the side pane looks like an empty new chat that
// mysteriously knows things.
async function showWorkHeader() {
  if (thread.querySelector(".msg")) return;  // only on a window with no history
  let task = null;
  try {
    const all = await (await fetch("/api/tasks?status=open")).json();
    task = (all.tasks || []).find((t) => (t.sessions || []).includes(sessionId));
  } catch {
    return;
  }
  if (!task || !(task.files.length || task.decisions.length || task.open.length)) return;

  const box = el("div", "workheader");
  box.appendChild(el("div", "workheadertitle", "Continuing: " + task.title));
  box.appendChild(el("div", "workheadersub", task.summary));
  task.files.slice(0, 6).forEach((f) =>
    box.appendChild(el("div", "workheaderitem", `${f.path} — ${f.action}`)));
  task.decisions.slice(-4).forEach((d) =>
    box.appendChild(el("div", "workheaderitem", "Decided: " + d)));
  task.open.forEach((o) =>
    box.appendChild(el("div", "workheaderitem open", "Open: " + o.text)));
  thread.insertBefore(box, thread.firstChild);
}

boot();
