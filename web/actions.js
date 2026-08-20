// Things you do to a message once it exists.
//
// The interactions here are the ones a person reaches for constantly and
// notices painfully when they are missing: stop this, copy that, ask that again,
// I typed the question wrong. None of them are clever. All of them are the
// difference between a demo and something you work in.
//
// They stay invisible until the row is hovered or focused. An action that is
// always on screen is a permanent claim on attention for something wanted
// perhaps once a minute.

(function (global) {
  "use strict";

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Confirmation is a tick that fades, not a word that replaces the icon: the
  // button keeps its shape, so the row does not reflow when you use it.
  function flash(button, iconName) {
    icons.setIcon(button, iconName);
    button.classList.add("on");
    setTimeout(() => {
      icons.setIcon(button, "copy");
      button.classList.remove("on");
    }, 1200);
  }

  function copyButton(getText, label) {
    const button = icons.iconButton("copy", label || "Copy");
    button.onclick = () => {
      navigator.clipboard.writeText(getText()).then(() => flash(button, "check"));
    };
    return button;
  }

  // Actions under an assistant answer.
  function assistantBar(getText, handlers) {
    const bar = el("div", "turnbar");
    bar.appendChild(copyButton(getText));

    const again = icons.iconButton("retry", "Try again");
    again.onclick = () => handlers.regenerate();
    bar.appendChild(again);

    return bar;
  }

  // Actions under a message the user wrote.
  function userBar(node, text, handlers) {
    const bar = el("div", "turnbar user");
    bar.appendChild(copyButton(() => text));

    const edit = icons.iconButton("edit", "Edit and ask again");
    edit.onclick = () => startEdit(node, text, handlers);
    bar.appendChild(edit);

    return bar;
  }

  // Editing a question rewinds the conversation to just before it, so the new
  // version is answered from the same starting point rather than on top of the
  // answer it is replacing.
  function startEdit(node, text, handlers) {
    const box = el("textarea", "msg user");
    box.value = text;
    box.style.width = "100%";
    box.style.minHeight = "72px";
    box.style.resize = "vertical";
    node.replaceWith(box);
    box.focus();
    box.setSelectionRange(box.value.length, box.value.length);

    const finish = (send) => {
      const edited = box.value.trim();
      box.replaceWith(node);
      if (send && edited && edited !== text) handlers.resend(edited);
    };
    box.onkeydown = (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        finish(true);
      } else if (event.key === "Escape") {
        finish(false);
      }
    };
    box.onblur = () => finish(false);
  }

  // Selecting text inside an answer offers to bring it into the composer.
  // Reaching for a quote should not mean copying, clicking, pasting and typing
  // "about this bit:".
  function watchSelection(root, onQuote) {
    let bubble = null;

    const hide = () => {
      if (bubble) bubble.remove();
      bubble = null;
    };

    document.addEventListener("selectionchange", () => {
      const selection = document.getSelection();
      if (!selection || selection.isCollapsed) return hide();
      const text = selection.toString().trim();
      if (text.length < 8) return hide();

      const anchor = selection.anchorNode;
      const inside = anchor && root.contains(anchor.nodeType === 3 ? anchor.parentNode : anchor);
      if (!inside) return hide();

      const rect = selection.getRangeAt(0).getBoundingClientRect();
      if (!rect.width && !rect.height) return hide();

      hide();
      bubble = el("div", "selection-action");
      const ask = el("button", "codebtn");
      ask.appendChild(icons.icon("quote", 14));
      ask.appendChild(document.createTextNode("Ask about this"));
      ask.onmousedown = (event) => {
        event.preventDefault(); // keep the selection alive through the click
        onQuote(text);
        hide();
      };
      bubble.appendChild(ask);
      document.body.appendChild(bubble);
      bubble.style.top = window.scrollY + rect.top - bubble.offsetHeight - 8 + "px";
      bubble.style.left = window.scrollX + rect.left + "px";
    });

    document.addEventListener("scroll", hide, true);
  }

  global.messageActions = { assistantBar, userBar, copyButton, watchSelection };
})(window);
