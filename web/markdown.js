// Markdown for answers: headings, lists, tables, quotes, rules, code.
//
// The rule this file exists to keep: **model output is data, never markup.**
// Every node here is built with createElement and textContent. There is no
// innerHTML, no template string assembled into HTML, and no place where text a
// model wrote can become a tag. That is why a `<script>` in an answer renders as
// the visible characters `<script>` and not as a script.
//
// It is deliberately a small subset. A full CommonMark implementation would be
// hundreds of lines of edge cases for constructs a local assistant rarely emits,
// and every one of them is a place for the safety property to leak. This covers
// what answers actually contain.

(function (global) {
  "use strict";

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Only schemes that cannot execute. Anything else stays visible as text, so a
  // `javascript:` link in an answer is something you read, not something you click.
  const SAFE_LINK = /^(https?:|mailto:)/i;

  // Inline spans, longest-first so `**a**` is not read as two `*a*`. Underscore
  // italics are deliberately absent: they would mangle snake_case identifiers,
  // which appear far more often in these answers than emphasis does.
  const INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(\*[^*\n]+\*)|(\[[^\]\n]+\]\([^)\s]+\))/g;

  function renderInline(target, text) {
    let cursor = 0;
    for (const match of String(text).matchAll(INLINE)) {
      if (match.index > cursor) {
        target.appendChild(document.createTextNode(text.slice(cursor, match.index)));
      }
      const token = match[0];
      if (token.startsWith("`")) {
        target.appendChild(el("code", null, token.slice(1, -1)));
      } else if (token.startsWith("**")) {
        target.appendChild(el("strong", null, token.slice(2, -2)));
      } else if (token.startsWith("*")) {
        target.appendChild(el("em", null, token.slice(1, -1)));
      } else {
        const split = token.indexOf("](");
        const label = token.slice(1, split);
        const href = token.slice(split + 2, -1);
        if (SAFE_LINK.test(href)) {
          const anchor = el("a", null, label);
          anchor.href = href;
          anchor.target = "_blank";
          anchor.rel = "noopener noreferrer";
          target.appendChild(anchor);
        } else {
          target.appendChild(document.createTextNode(token));
        }
      }
      cursor = match.index + token.length;
    }
    if (cursor < text.length) {
      target.appendChild(document.createTextNode(text.slice(cursor)));
    }
  }

  const HEADING = /^(#{1,4})\s+(.*)$/;
  const BULLET = /^(\s*)[-*+]\s+(.*)$/;
  const NUMBERED = /^(\s*)\d+[.)]\s+(.*)$/;
  const QUOTE = /^>\s?(.*)$/;
  const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;
  // Models frequently drop the closing pipe, especially on the header row:
  //
  //     | Feature | TensorFlow | PyTorch
  //     | :--- | :--- | :--- |
  //     | Paradigm | Static graphs
  //
  // Requiring a trailing pipe meant none of that was a table and the whole thing
  // rendered as pipe-littered prose. A leading pipe plus a separator row is
  // enough to know the intent, and the intent is what should be rendered.
  const TABLE_ROW = /^\s*\|(.+?)\|?\s*$/;
  const TABLE_SPLIT = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

  function cells(line) {
    return line.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim());
  }

  function renderTable(target, lines) {
    const table = el("table", "md-table");
    const header = cells(lines[0]);
    const head = el("tr");
    header.forEach((text) => {
      const th = el("th");
      renderInline(th, text);
      head.appendChild(th);
    });
    table.appendChild(head);
    for (const line of lines.slice(2)) {
      const row = el("tr");
      const values = cells(line);
      // Ragged rows are normal in generated tables. Pad short ones so the
      // columns stay aligned, and keep extra cells rather than dropping content.
      while (values.length < header.length) values.push("");
      values.forEach((text) => {
        const td = el("td");
        renderInline(td, text);
        row.appendChild(td);
      });
      table.appendChild(row);
    }
    target.appendChild(table);
  }

  // One level of nesting is supported, which is what answers actually use.
  function renderList(target, items, ordered) {
    const list = el(ordered ? "ol" : "ul", "md-list");
    let nested = null;
    for (const item of items) {
      if (item.indent >= 2 && list.lastChild) {
        if (!nested) {
          nested = el(item.ordered ? "ol" : "ul", "md-list");
          list.lastChild.appendChild(nested);
        }
        const li = el("li");
        renderInline(li, item.text);
        nested.appendChild(li);
        continue;
      }
      nested = null;
      const li = el("li");
      renderInline(li, item.text);
      list.appendChild(li);
    }
    target.appendChild(list);
  }

  // Lines that are code rather than prose. Small models often emit a whole
  // function with no fence around it, and rendered as paragraphs it loses its
  // indentation, gains no copy button, and reads as broken.
  const CODE_START = /^\s*(def |class |import |from \s*[\w.]+\s+import|@\w|#!\/|<\?php|function \w+\s*\(|const \w+\s*=|let \w+\s*=|var \w+\s*=|public |private )/;
  const CODE_LINE = /^\s{2,}\S|^\s*(return|if|for|while|with|try|except|elif|else|finally|print|yield|raise|await|async|pass|break|continue)\b|^[\w.\[\]]+\s*[-+*/]?=[^=]|[{};]\s*$/;

  function fenceLooseCode(text) {
    // Only when the answer has no fences at all: if the model fenced anything,
    // it understood the format and its choices should be left alone.
    if (/```/.test(text)) return text;
    const lines = text.split("\n");
    const out = [];
    let index = 0;

    while (index < lines.length) {
      if (!CODE_START.test(lines[index])) {
        out.push(lines[index]);
        index += 1;
        continue;
      }
      const block = [];
      let blanks = 0;
      while (index < lines.length) {
        const line = lines[index];
        if (!line.trim()) {
          // A blank line inside code is normal; two in a row ends the run.
          if (++blanks > 1) break;
          block.push(line);
          index += 1;
          continue;
        }
        if (!CODE_START.test(line) && !CODE_LINE.test(line)) break;
        blanks = 0;
        block.push(line);
        index += 1;
      }
      while (block.length && !block[block.length - 1].trim()) block.pop();
      // Two lines is a fragment; three is a listing worth framing.
      if (block.length >= 3) out.push("```", ...block, "```");
      else out.push(...block);
    }
    return out.join("\n");
  }

  function renderMarkdown(target, text) {
    target.textContent = "";
    const lines = fenceLooseCode(String(text ?? "")).split("\n");
    let i = 0;
    let paragraph = [];

    function flushParagraph() {
      if (!paragraph.length) return;
      const p = el("p", "md-p");
      renderInline(p, paragraph.join("\n"));
      target.appendChild(p);
      paragraph = [];
    }

    while (i < lines.length) {
      const line = lines[i];

      // Fenced code. Everything inside is literal, including markdown syntax.
      if (/^\s*```/.test(line)) {
        const language = line.replace(/^\s*```/, "").trim();
        const body = [];
        i += 1;
        while (i < lines.length && !/^\s*```/.test(lines[i])) {
          body.push(lines[i]);
          i += 1;
        }
        i += 1;
        flushParagraph();
        const code = body.join("\n");
        const block = el("div", "codeblock");

        // A code block is usually something to take away, not to admire. The
        // actions are what make it useful: copy it, or run it if you decide to.
        // Running is offered, never assumed — asking for code is not asking for
        // it to be executed.
        const bar = el("div", "codebar");
        bar.appendChild(el("span", "lang", language || "code"));
        const actions = el("div", "codeactions");

        // The icon set is optional here on purpose. This module renders every
        // answer, so it must not stop working because a sibling script is
        // absent — which is also what lets it be tested on its own in Node.
        const label = (node, name, word) => {
            node.textContent = "";
            if (global.icons) node.appendChild(global.icons.icon(name, 13));
            node.appendChild(document.createTextNode(word));
        };

        const copy = el("button", "codebtn");
        label(copy, "copy", "Copy");
        copy.onclick = () => {
            navigator.clipboard.writeText(code).then(() => {
                label(copy, "check", "Copied");
                setTimeout(() => label(copy, "copy", "Copy"), 1400);
            });
        };
        actions.appendChild(copy);

        if (/^(python|py)?$/i.test(language || "")) {
            const run = el("button", "codebtn");
            label(run, "send", "Run");
            run.onclick = () => {
                run.disabled = true;
                run.textContent = "Running…";
                // The renderer does not know about the API; the app layer does.
                document.dispatchEvent(new CustomEvent("assistant:run-code", {
                    detail: { code, button: run },
                }));
            };
            actions.appendChild(run);
        }

        bar.appendChild(actions);
        block.appendChild(bar);

        const pre = el("pre", "code");
        pre.textContent = code;
        if (language) pre.dataset.language = language;
        block.appendChild(pre);
        target.appendChild(block);
        continue;
      }

      if (!line.trim()) {
        flushParagraph();
        i += 1;
        continue;
      }

      if (RULE.test(line)) {
        flushParagraph();
        target.appendChild(el("hr", "md-rule"));
        i += 1;
        continue;
      }

      const heading = line.match(HEADING);
      if (heading) {
        flushParagraph();
        const level = Math.min(heading[1].length + 1, 5); // h1 belongs to the page
        const node = el("h" + level, "md-h");
        renderInline(node, heading[2]);
        target.appendChild(node);
        i += 1;
        continue;
      }

      // A table needs its separator row to be a table at all; without it these
      // are just lines that happen to contain pipes.
      if (TABLE_ROW.test(line) && i + 1 < lines.length && TABLE_SPLIT.test(lines[i + 1])) {
        flushParagraph();
        const block = [lines[i], lines[i + 1]];
        i += 2;
        while (i < lines.length && TABLE_ROW.test(lines[i])) {
          block.push(lines[i]);
          i += 1;
        }
        renderTable(target, block);
        continue;
      }

      if (QUOTE.test(line)) {
        flushParagraph();
        const body = [];
        while (i < lines.length && QUOTE.test(lines[i])) {
          body.push(lines[i].match(QUOTE)[1]);
          i += 1;
        }
        const quote = el("blockquote", "md-quote");
        renderInline(quote, body.join("\n"));
        target.appendChild(quote);
        continue;
      }

      if (BULLET.test(line) || NUMBERED.test(line)) {
        flushParagraph();
        const ordered = NUMBERED.test(line);
        const items = [];
        while (i < lines.length && (BULLET.test(lines[i]) || NUMBERED.test(lines[i]))) {
          const match = lines[i].match(BULLET) || lines[i].match(NUMBERED);
          items.push({
            indent: match[1].length,
            text: match[2],
            ordered: NUMBERED.test(lines[i]),
          });
          i += 1;
        }
        renderList(target, items, ordered);
        continue;
      }

      paragraph.push(line);
      i += 1;
    }
    flushParagraph();
    return target;
  }

  global.renderMarkdown = renderMarkdown;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { renderMarkdown, renderInline };
  }
})(typeof window !== "undefined" ? window : globalThis);
