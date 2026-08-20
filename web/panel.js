// The preview panel: files the assistant makes, shown rather than described.
//
// Before this, a created file was a sentence containing a path. You were told
// where something was and left to go and find it. A page it wrote was invisible
// unless you went looking on disk.
//
// Generated pages render in a sandboxed iframe. The sandbox attribute has no
// `allow-same-origin`, so a page the model wrote cannot read this app's storage
// or call its API — it renders, and that is all it can do.

(function (global) {
  "use strict";

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function humanSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
    return (bytes / 1024 / 1024).toFixed(1) + " MB";
  }

  const ICONS = {
    page: "page", image: "image", pdf: "file", code: "code", text: "text",
    document: "file", spreadsheet: "file", slides: "file", file: "file",
  };

  let current = null;
  let editing = false;
  let saveTimer = null;

  // What can be edited in place, and what cannot.
  //
  // Text is text: markdown, code, data, a generated page — all of it can be
  // changed here and written straight back. A .docx or .pdf cannot, because the
  // bytes are a rendering, not the content. Offering an editor over them would
  // be offering to corrupt them.
  //
  // For those, the honest path is to edit the source the document was generated
  // from and rebuild it — which is why `create_docx` and `create_pdf` take
  // markdown in the first place.
  const EDITABLE = new Set(["text", "code", "page"]);

  function panel() {
    return document.getElementById("preview");
  }

  function open(info) {
    const box = panel();
    const body = document.getElementById("previewBody");
    const title = document.getElementById("previewTitle");
    const sub = document.getElementById("previewSub");
    current = info;

    title.textContent = info.name;
    sub.textContent = `${info.kind} · ${humanSize(info.bytes)}`;
    body.textContent = "";
    box.hidden = false;
    editing = false;
    document.body.classList.add("with-preview");
    setTimeout(updateBar, 0);

    const url = "/api/file?path=" + encodeURIComponent(info.path) + "&t=" + Date.now();

    if (info.kind === "page") {
      // Rendered through `srcdoc` rather than `src`, which took some finding.
      //
      // Loading the file by URL into a sandbox without `allow-same-origin` gave
      // the document an opaque origin, and the strict CSP served with it then
      // blocked its own inline styles and scripts — the frame came up blank.
      // Adding `allow-same-origin` fixed the rendering and broke the isolation:
      // a page the model wrote would have been able to call this app's API with
      // full privileges. That trade is not worth making.
      //
      // Fetching the markup here and handing it to `srcdoc` keeps the sandbox
      // exactly as strict — the frame still has an opaque origin and cannot
      // reach anything of ours — while taking the response header out of the
      // picture entirely. A `<base>` is injected so relative images and
      // stylesheets in the generated page still resolve.
      const frame = el("iframe", "preview-frame");
      frame.setAttribute("sandbox", "allow-scripts allow-forms allow-popups");
      body.appendChild(frame);
      fetch(url)
        .then((r) => r.text())
        .then((html) => {
          const dir = info.path.includes("/")
            ? info.path.slice(0, info.path.lastIndexOf("/") + 1)
            : "";
          const base = `<base href="/workspace/${dir}">`;
          frame.srcdoc = /<head[\s>]/i.test(html)
            ? html.replace(/<head([\s>])/i, `<head$1${base}`)
            : base + html;
        })
        .catch(() => {
          body.textContent = "";
          body.appendChild(el("p", "muted", "This page could not be loaded."));
        });
    } else if (info.kind === "image") {
      const image = el("img", "preview-image");
      image.src = url;
      image.alt = info.name;
      body.appendChild(image);
    } else if (info.kind === "pdf") {
      const frame = el("iframe", "preview-frame");
      frame.src = url;
      body.appendChild(frame);
    } else {
      fetch(url)
        .then((r) => r.text())
        .then((text) => {
          const pre = el("pre", "preview-text");
          pre.textContent = text.slice(0, 200000);
          body.appendChild(pre);
        })
        .catch(() => body.appendChild(el("p", "muted", "This file cannot be previewed.")));
    }
  }

  function close() {
    panel().hidden = true;
    document.body.classList.remove("with-preview");
    current = null;
    editing = false;
    setStatus("");
  }

  function setStatus(text) {
    const node = document.getElementById("previewStatus");
    if (node) node.textContent = text;
  }

  // ---------------------------------------------------------------- editing

  // The same panel, in its other mode. A file you are looking at and a file you
  // are changing are not different objects and should not be different places.
  //
  // Prose is set in the reading typeface at a comfortable measure; code keeps
  // the monospace and its indentation. The difference is deliberate: editing an
  // essay in a code editor is as uncomfortable as editing code in a word
  // processor, and the file already says which one it is.
  function edit(info) {
    if (!info || !EDITABLE.has(info.kind)) return;
    current = info;
    editing = true;

    const body = document.getElementById("previewBody");
    const url = "/api/file?path=" + encodeURIComponent(info.path) + "&t=" + Date.now();

    fetch(url)
      .then((r) => r.text())
      .then((text) => {
        body.textContent = "";
        const isProse = /\.(md|markdown|txt|rst)$/i.test(info.name);
        const box = el("textarea", "preview-editor" + (isProse ? " prose" : ""));
        box.value = text;
        box.spellcheck = isProse;
        body.appendChild(box);
        box.focus();

        // Saved as you type, after a pause. An explicit save button is a chore
        // and a chance to lose work; a pause is how long it takes to stop
        // thinking about the sentence you just wrote.
        box.oninput = () => {
          setStatus("unsaved");
          clearTimeout(saveTimer);
          saveTimer = setTimeout(() => save(info.path, box.value), 700);
        };
        box.onkeydown = (event) => {
          if (event.key === "s" && (event.ctrlKey || event.metaKey)) {
            event.preventDefault();
            clearTimeout(saveTimer);
            save(info.path, box.value);
          }
          if (event.key === "Tab") {
            // Tab indents rather than leaving the editor, which is what anyone
            // typing code in a box expects it to do.
            event.preventDefault();
            const { selectionStart: a, selectionEnd: b, value } = box;
            box.value = value.slice(0, a) + "  " + value.slice(b);
            box.selectionStart = box.selectionEnd = a + 2;
            box.oninput();
          }
        };
        updateBar();
      })
      .catch(() => setStatus("could not open for editing"));
  }

  async function save(path, content) {
    setStatus("saving…");
    try {
      const resp = await fetch("/api/file/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path, content }),
      });
      if (!resp.ok) throw new Error();
      const info = await resp.json();
      if (current && current.path === path) current = { ...current, bytes: info.bytes };
      setStatus("saved");
      setTimeout(() => setStatus(""), 1200);
      document.dispatchEvent(new CustomEvent("assistant:file-saved", { detail: { path } }));
    } catch {
      setStatus("could not save");
    }
  }

  // The panel's own controls change with the mode, so there is never a button
  // present that does not apply to what is on screen.
  function updateBar() {
    const editButton = document.getElementById("previewEdit");
    const sub = document.getElementById("previewSub");
    if (!editButton || !current) return;
    editButton.hidden = !EDITABLE.has(current.kind);
    editButton.textContent = editing ? "Preview" : "Edit";
    sub.textContent = `${current.kind} · ${humanSize(current.bytes)}`
      + (editing ? " · editing" : "");
  }

  function toggleEdit() {
    if (!current) return;
    if (editing) {
      editing = false;
      open(current);
    } else {
      edit(current);
    }
    updateBar();
  }

  // A file as an object: name, size, and the two things you actually want to do
  // with it. Replaces a path printed inside a sentence.
  function card(info, options) {
    const row = el("div", "filecard");
    const iconWrap = el("span", "fileicon");
    iconWrap.appendChild(global.icons.icon(ICONS[info.kind] || "file", 18));
    row.appendChild(iconWrap);

    const meta = el("div", "filemeta");
    meta.appendChild(el("div", "filename", info.name));
    meta.appendChild(el("div", "filesub", `${info.kind} · ${humanSize(info.bytes)}`));
    row.appendChild(meta);

    const actions = el("div", "fileactions");
    if (info.previewable) {
      const preview = global.icons.iconButton("page", "Preview here", "act");
      preview.onclick = () => open(info);
      actions.appendChild(preview);
    }
    const openIt = global.icons.iconButton("open", "Open in your system's app", "act");
    openIt.onclick = async () => {
      openIt.disabled = true;
      let ok = false;
      try {
        ok = (await fetch("/api/file/open", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: info.path }),
        })).ok;
      } catch { ok = false; }
      global.icons.setIcon(openIt, ok ? "check" : "close");
      openIt.classList.toggle("on", ok);
      setTimeout(() => {
        global.icons.setIcon(openIt, "open");
        openIt.classList.remove("on");
        openIt.disabled = false;
      }, 1400);
    };
    actions.appendChild(openIt);
    row.appendChild(actions);

    // Anything that can be shown opens itself. A file that was just written is
    // a file you want to look at, and "here is a card, click to see whether it
    // is any good" is a step nobody wanted. Only formats the panel genuinely
    // cannot render stay as a card and wait to be opened elsewhere.
    if (options && options.autoPreview && info.previewable) open(info);
    return row;
  }

  global.previewPanel = { open, close, card, humanSize, edit, save, toggleEdit,
                          isEditable: (info) => !!info && EDITABLE.has(info.kind),
                          currentFile: () => current };
})(window);
