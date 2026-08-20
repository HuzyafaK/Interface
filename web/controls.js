// Controls: what the assistant is currently doing, and the handles to change it.
//
// This project spent a long time on the rule that *every control is a question,
// and every question is a tax on someone who did not want to be asked.* That
// rule is why there is no model picker and no context slider — those are
// measurements, and asking a person to guess at them is asking them to do worse
// than the machine can.
//
// Two things were conflated under it, and the second was a mistake. A control
// that asks you to decide something the machine can work out is a tax. A control
// that shows you what already exists and lets you change it is not a question at
// all — it is a readout with a handle on it. Refusing to build those did not
// reduce the number of questions; it hid most of what the app can do behind
// knowing to ask for it in prose, and it forced every action — pause that
// watcher, close that folder, forget that fact — through a 4B model that might
// mis-execute it.
//
// So this panel is deliberately almost entirely *state*, not preferences: the
// standing rules that exist, the folders that are open, the facts it holds, the
// changes it made. Settings are one section at the end, and each says why it
// could not be worked out instead of asked.

(function (global) {
  "use strict";

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  async function json(url, options) {
    const res = await fetch(url, options);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  function section(body, title, note) {
    body.appendChild(el("h3", null, title));
    if (note) body.appendChild(el("p", "muted", note));
  }

  // One row: what it is, what it is doing, and the ways to act on it. Every
  // list in here has the same shape, so the panel stays readable as it grows.
  function row(body, { title, sub, badge, actions }) {
    const item = el("div", "ctlrow");
    const text = el("div", "ctltext");
    const head = el("div", "ctltitle", title);
    if (badge) head.appendChild(el("span", "ctlbadge", badge));
    text.appendChild(head);
    if (sub) text.appendChild(el("div", "ctlsub", sub));
    item.appendChild(text);
    const bar = el("div", "ctlactions");
    (actions || []).forEach((a) => {
      const b = global.icons.iconButton(a.icon, a.label, "act");
      b.onclick = async () => {
        b.disabled = true;
        try { await a.run(); } catch { b.disabled = false; return; }
        if (a.removes !== false) item.remove();
      };
      bar.appendChild(b);
    });
    item.appendChild(bar);
    body.appendChild(item);
    return item;
  }

  function empty(body, text) {
    body.appendChild(el("p", "muted", text));
  }

  async function build(body) {
    body.appendChild(el("h2", null, "Controls"));
    body.appendChild(el("p", null,
      "Everything the assistant is set up to do, and the handles to change it "
      + "without going through the chat."));

    const [rules, routines, tasks, grants, memory, changes, approvals, settings] =
      await Promise.all([
        json("/api/watchers").catch(() => ({ watchers: [] })),
        json("/api/routines").catch(() => ({ routines: [] })),
        json("/api/tasks?status=open").catch(() => ({ tasks: [] })),
        json("/api/grants").catch(() => ({ grants: [] })),
        json("/api/memory").catch(() => []),
        json("/api/changes?limit=8").catch(() => ({ changes: [] })),
        json("/api/approvals").catch(() => ({ approvals: [] })),
        json("/api/settings").catch(() => ({ values: {}, spec: [] })),
      ]);

    // ---- waiting on you: first, because something is actually blocked -----
    if ((approvals.approvals || []).length) {
      section(body, "Waiting for you",
        "Background work stopped here rather than deciding on its own.");
      approvals.approvals.forEach((a) => row(body, {
        title: a.tool_name,
        sub: a.reason,
        badge: "held",
        actions: [
          { icon: "check", label: "Approve",
            run: () => json("/api/approvals/" + a.id, {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ approved: true, remember: false }) }) },
          { icon: "close", label: "Discard",
            run: () => json("/api/approvals/" + a.id, {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ approved: false, remember: false }) }) },
        ],
      }));
    }

    // ---- standing rules ----------------------------------------------------
    section(body, "Standing rules",
      "These act on their own. Pausing keeps the rule and stops it running.");
    const anyRules = (rules.watchers || []).length || (routines.routines || []).length;
    (rules.watchers || []).forEach((w) => row(body, {
      title: w.name,
      sub: `when ${w.pattern} arrives in ${w.directory} — ${w.instruction}`,
      badge: w.enabled ? null : "paused",
      actions: [
        { icon: w.enabled ? "stop" : "check",
          label: w.enabled ? "Pause this rule" : "Start it again",
          removes: false,
          run: async () => {
            await fetch(`/api/watchers/${w.id}/pause?on=${w.enabled ? "false" : "true"}`,
                        { method: "POST" });
            reopen();
          } },
        { icon: "trash", label: "Delete this rule",
          run: () => fetch("/api/watchers/" + w.id, { method: "DELETE" }) },
      ],
    }));
    (routines.routines || []).forEach((r) => row(body, {
      title: r.name,
      sub: `${r.schedule} — ${r.instruction}`,
      badge: r.enabled ? (r.next_run || null) : "paused",
      actions: [
        { icon: r.enabled ? "stop" : "check",
          label: r.enabled ? "Pause this routine" : "Start it again",
          removes: false,
          run: async () => {
            await fetch(`/api/routines/${r.id}/pause?on=${r.enabled ? "false" : "true"}`,
                        { method: "POST" });
            reopen();
          } },
        { icon: "trash", label: "Delete this routine",
          run: () => fetch("/api/routines/" + r.id, { method: "DELETE" }) },
      ],
    }));
    if (!anyRules) {
      empty(body, "None yet. Ask for something to happen “whenever a file "
                + "arrives” or “every weekday at 8”.");
    }

    // ---- work in progress --------------------------------------------------
    section(body, "Work in progress",
      "What each piece of work has touched and decided, so it can be picked up "
      + "in a new conversation.");
    if (!(tasks.tasks || []).length) empty(body, "Nothing open.");
    (tasks.tasks || []).forEach((t) => row(body, {
      title: t.title,
      sub: t.summary,
      badge: t.open.length ? "needs you" : null,
      actions: [
        { icon: "open", label: "Continue this work", removes: false,
          run: async () => { close(); global.continueWork(t); } },
        { icon: "check", label: "Mark it finished",
          run: () => fetch("/api/tasks/" + t.id + "/close", { method: "POST" }) },
      ],
    }));

    // ---- reach -------------------------------------------------------------
    section(body, "Folders it can reach",
      "Outside the workspace, by your permission. Read-only unless it says "
      + "otherwise; a writable folder is under undo like the workspace is.");
    if (!(grants.grants || []).length) empty(body, "None — only its own workspace.");
    (grants.grants || []).forEach((g) => row(body, {
      title: g.path,
      sub: g.reason || "",
      badge: g.mode === "write" ? "read and write" : "read-only",
      actions: [
        { icon: "close", label: "Close this folder",
          run: () => fetch("/api/grants?path=" + encodeURIComponent(g.path),
                           { method: "DELETE" }) },
      ],
    }));

    // ---- what it changed ---------------------------------------------------
    section(body, "Recent changes",
      "Everything it has done to your files, newest first. Undo puts one back.");
    if (!(changes.changes || []).length) empty(body, "Nothing changed yet.");
    (changes.changes || []).forEach((c) => row(body, {
      title: c.summary,
      sub: new Date(c.ts * 1000).toLocaleString(),
      actions: [
        { icon: "undo", label: "Undo this change",
          run: () => json("/api/undo", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ entry_id: c.id }) }) },
      ],
    }));

    // ---- memory ------------------------------------------------------------
    section(body, "What it remembers about you",
      "Carried into every conversation. Said once, kept until removed.");
    const facts = Array.isArray(memory) ? memory : (memory.facts || []);
    if (!facts.length) {
      empty(body, "Nothing yet. Say “remember that…” in any conversation.");
    }
    facts.forEach((f) => row(body, {
      title: f.fact,
      sub: f.subject,
      actions: [
        { icon: "trash", label: "Forget this",
          run: () => fetch("/api/memory/" + encodeURIComponent(f.subject),
                           { method: "DELETE" }) },
      ],
    }));

    // ---- settings ----------------------------------------------------------
    buildSettings(body, settings);
  }

  function buildSettings(body, settings) {
    const spec = settings.spec || [];
    const values = settings.values || {};
    const titles = {
      you: ["About you", "Only you know these, so they are the only things worth asking."],
      appearance: ["Appearance", "A preference by definition; nothing to measure."],
      reach: ["Reach", "How far it may go without asking again."],
      background: ["Background work", "Whether standing rules run at all."],
    };

    const save = debounce(async (key, value) => {
      await fetch("/api/settings", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ [key]: value }),
      }).catch(() => {});
      if (key === "theme" || key === "density") applyAppearance();
    }, 400);

    ["you", "appearance", "reach", "background"].forEach((name) => {
      const items = spec.filter((s) => s.section === name);
      if (!items.length) return;
      section(body, titles[name][0], titles[name][1]);
      items.forEach((s) => {
        const field = el("div", "setting");
        field.appendChild(el("label", "settinglabel", s.label));

        let input;
        if (s.kind === "choice") {
          input = el("div", "segmented");
          s.choices.forEach((choice) => {
            const b = el("button", "seg" + (values[s.key] === choice ? " on" : ""),
                         choice);
            b.onclick = () => {
              [...input.children].forEach((c) => c.classList.remove("on"));
              b.classList.add("on");
              values[s.key] = choice;
              save(s.key, choice);
            };
            input.appendChild(b);
          });
        } else if (s.kind === "toggle") {
          input = el("button", "toggle" + (values[s.key] ? " on" : ""),
                     values[s.key] ? "On" : "Off");
          input.onclick = () => {
            values[s.key] = !values[s.key];
            input.classList.toggle("on", values[s.key]);
            input.textContent = values[s.key] ? "On" : "Off";
            save(s.key, values[s.key]);
          };
        } else {
          input = el(s.kind === "longtext" ? "textarea" : "input", "settinginput");
          input.value = values[s.key] || "";
          if (s.kind === "longtext") input.rows = 3;
          input.oninput = () => save(s.key, input.value);
        }
        field.appendChild(input);
        field.appendChild(el("div", "settinghelp", s.help));
        body.appendChild(field);
      });
    });

    // Saying what is *not* here, and why, is the point rather than an aside.
    section(body, "Decided by measurement, not by you",
      "These are not settings because the machine can work them out, and asking "
      + "you to guess would get a worse answer.");
    [["Which model answers", "measured per request against this machine's speed"],
     ["The context window", "the largest that stays on the GPU, measured"],
     ["Thinking on or off", "measured to cost more than it returns on these models"],
     ["Whether code is sandboxed", "not a preference — verified at startup"],
     ["Whether changes can be undone", "not a preference — everything else rests on it"],
    ].forEach(([what, why]) => {
      const r = el("div", "ctlrow fixed");
      const t = el("div", "ctltext");
      t.appendChild(el("div", "ctltitle", what));
      t.appendChild(el("div", "ctlsub", why));
      r.appendChild(t);
      body.appendChild(r);
    });
  }

  function debounce(fn, ms) {
    const timers = {};
    return (key, value) => {
      clearTimeout(timers[key]);
      timers[key] = setTimeout(() => fn(key, value), ms);
    };
  }

  // Appearance is applied from the stored settings on every load, so the choice
  // survives a restart rather than being a thing you set and lose.
  async function applyAppearance() {
    try {
      const { values } = await json("/api/settings");
      document.documentElement.dataset.theme =
        values.theme === "system" ? "" : values.theme;
      document.documentElement.dataset.density = values.density || "comfortable";
    } catch { /* appearance is cosmetic; never let it break a load */ }
  }

  function open() {
    global.openSheet((body) => { build(body); });
    // Wider than the status sheet, because this one is a working surface and
    // that one is six facts.
    const inner = document.querySelector("#sheet .sheet-inner");
    if (inner) inner.classList.add("wide");
  }
  function close() {
    const sheet = document.getElementById("sheet");
    if (sheet) sheet.hidden = true;
  }
  // Rebuilt rather than patched in place after a pause: the row's label, badge
  // and next-run time all change together, and reading them off the server is
  // one line against three that could drift.
  function reopen() { open(); }

  global.controlsPanel = { open, close, applyAppearance };
})(window);
