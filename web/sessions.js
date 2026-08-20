// Recent conversations, as a side pane rather than a modal.
//
// History is something you browse alongside your work — you open it, look for
// the thing, and often want it still there while you glance at the answer. A
// modal takes the whole screen for a list, and every choice closes it.
//
// Dates are grouped, not printed. "Today" over a group says the same thing as
// today's date beside every row, in one place instead of twelve, and reading a
// date and comparing it to today is work the interface should have already done.

(function (global) {
  "use strict";

  const { icon, iconButton } = global.icons;

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function startOfDay(date) {
    const copy = new Date(date);
    copy.setHours(0, 0, 0, 0);
    return copy;
  }

  // Names where a name is what people actually use, dates only once they stop.
  function groupFor(timestamp) {
    const when = new Date(timestamp * 1000);
    const today = startOfDay(new Date());
    const days = Math.round((today - startOfDay(when)) / 86400000);
    if (days <= 0) return "Today";
    if (days === 1) return "Yesterday";
    if (days < 7) return when.toLocaleDateString(undefined, { weekday: "long" });
    if (days < 30) return "Earlier this month";
    if (when.getFullYear() === today.getFullYear()) {
      return when.toLocaleDateString(undefined, { month: "long" });
    }
    return when.toLocaleDateString(undefined, { month: "long", year: "numeric" });
  }

  function timeLabel(timestamp) {
    const when = new Date(timestamp * 1000);
    const days = Math.round((startOfDay(new Date()) - startOfDay(when)) / 86400000);
    return days <= 0
      ? when.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })
      : when.toLocaleDateString(undefined, { day: "numeric", month: "short" });
  }

  let onOpen = () => {};

  async function load() {
    const list = document.getElementById("historyList");
    list.textContent = "";
    await loadWork(list);
    let sessions = [];
    try {
      sessions = await (await fetch("/api/sessions")).json();
    } catch {
      list.appendChild(el("p", "muted", "Could not load conversations."));
      return;
    }
    if (!sessions.length) {
      if (!list.childElementCount) {
        list.appendChild(el("p", "muted", "Nothing here yet."));
      }
      return;
    }

    // Pinned conversations are their own group at the top: they were pinned
    // precisely so they would stop moving as new ones arrive.
    const pinned = sessions.filter((s) => s.pinned);
    const rest = sessions.filter((s) => !s.pinned);

    if (pinned.length) {
      list.appendChild(el("div", "history-group", "Pinned"));
      pinned.forEach((s) => list.appendChild(row(s)));
    }

    let group = null;
    for (const session of rest) {
      const name = groupFor(session.updated_at);
      if (name !== group) {
        group = name;
        list.appendChild(el("div", "history-group", name));
      }
      list.appendChild(row(session));
    }
  }

  // Work in progress, above the conversations that produced it.
  //
  // This is the difference the task primitive buys, made visible: a chat is a
  // log of what was said, and picking one to continue means scrolling someone
  // else's transcript to work out where you got to. A piece of work is the
  // state — which files, what was settled, what is still open — and continuing
  // it opens a fresh conversation that already knows all of that.
  async function loadWork(list) {
    let tasks = [];
    try {
      tasks = (await (await fetch("/api/tasks?status=open")).json()).tasks || [];
    } catch {
      return; // the work list is an addition; its absence must not break history
    }
    // Only work that has something to hand over. A task with nothing recorded
    // is just a conversation, and it is already listed below as one.
    tasks = tasks.filter((t) => t.files.length || t.decisions.length || t.open.length);
    if (!tasks.length) return;

    list.appendChild(el("div", "history-group", "Work in progress"));
    tasks.slice(0, 6).forEach((task) => list.appendChild(workRow(task)));
  }

  function workRow(task) {
    const item = el("div", "history-row work");
    item.tabIndex = 0;

    const body = el("div", "history-main");
    body.appendChild(el("div", "history-title", task.title));
    const sub = el("div", "history-sub", task.summary);
    if (task.open.length) sub.appendChild(el("span", "workopen", "needs you"));
    body.appendChild(sub);
    item.appendChild(body);

    // Continuing opens a *new* conversation attached to the work, rather than
    // reopening the old transcript. The state comes back; the chatter does not.
    const go = () => global.continueWork && global.continueWork(task);
    body.addEventListener("click", go);
    item.addEventListener("keydown", (e) => {
      if (e.key === "Enter") go();
    });

    const done = global.icons.iconButton("check", "Mark this work finished", "act");
    done.onclick = async (e) => {
      e.stopPropagation();
      await fetch("/api/tasks/" + task.id + "/close", { method: "POST" }).catch(() => {});
      load();
    };
    const actions = el("div", "history-actions");
    actions.appendChild(done);
    item.appendChild(actions);
    return item;
  }

  function row(session) {
    const item = el("div", "history-row" + (session.pinned ? " pinned" : ""));
    item.tabIndex = 0;

    const title = el("div", "history-title", session.title || "Untitled");
    const meta = el("div", "history-time", timeLabel(session.updated_at));

    const body = el("div", "history-body");
    body.appendChild(title);
    body.appendChild(meta);
    body.onclick = () => onOpen(session.id);
    body.onkeydown = (e) => {
      if (e.key === "Enter") onOpen(session.id);
    };
    item.appendChild(body);

    const actions = el("div", "history-actions");

    const pin = iconButton("pin", session.pinned ? "Unpin" : "Pin", "act");
    if (session.pinned) pin.classList.add("on");
    pin.onclick = async (event) => {
      event.stopPropagation();
      await fetch(`/api/session/${session.id}/pin`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pinned: !session.pinned }),
      });
      load();
    };
    actions.appendChild(pin);

    const rename = iconButton("edit", "Rename", "act");
    rename.onclick = (event) => {
      event.stopPropagation();
      startRename(title, session);
    };
    actions.appendChild(rename);

    // Deleting asks once, in place. A conversation is not recoverable, and a
    // modal for it would be heavier than the thing being deleted.
    const remove = iconButton("trash", "Delete", "act danger");
    remove.onclick = (event) => {
      event.stopPropagation();
      if (item.classList.contains("confirming")) {
        fetch("/api/session/" + session.id, { method: "DELETE" }).then(() => {
          if (localStorage.getItem("session_id") === session.id) {
            localStorage.removeItem("session_id");
          }
          load();
        });
        return;
      }
      item.classList.add("confirming");
      remove.title = "Click again to delete";
      setTimeout(() => {
        item.classList.remove("confirming");
        remove.title = "Delete";
      }, 2600);
    };
    actions.appendChild(remove);

    item.appendChild(actions);
    return item;
  }

  function startRename(titleNode, session) {
    const box = el("input", "history-rename");
    box.value = session.title || "";
    titleNode.replaceWith(box);
    box.focus();
    box.select();

    const finish = async (save) => {
      const value = box.value.trim();
      box.replaceWith(titleNode);
      if (!save || !value || value === session.title) return;
      titleNode.textContent = value;
      session.title = value;
      await fetch(`/api/session/${session.id}/rename`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: value }),
      });
    };
    box.onkeydown = (event) => {
      if (event.key === "Enter") { event.preventDefault(); finish(true); }
      if (event.key === "Escape") finish(false);
    };
    box.onblur = () => finish(true);
  }

  function toggle() {
    const pane = document.getElementById("history");
    const opening = pane.hidden;
    pane.hidden = !opening;
    if (opening) load();
  }

  function close() {
    document.getElementById("history").hidden = true;
  }

  global.sessionsPane = {
    toggle, close, load,
    onOpen: (fn) => { onOpen = fn; },
    groupFor, timeLabel,
  };
})(window);
