// Tests for the markdown renderer, run without a browser:  node web/markdown.test.js
//
// The safety cases are the point. Everything a model writes passes through this
// renderer, so "a tag in an answer stays text" is not a nicety — it is the one
// place untrusted output meets the page, and it must be provably closed.

const assert = require("assert");

// A DOM small enough to run in Node and faithful enough to catch the mistakes
// that matter: whether something became a node or stayed a character.
class Node {
  constructor(tag) {
    this.tagName = tag ? tag.toUpperCase() : "";
    this.children = [];
    this.className = "";
    this.dataset = {};
    this._text = "";
  }
  appendChild(child) {
    this.children.push(child);
    return child;
  }
  get lastChild() {
    return this.children[this.children.length - 1];
  }
  set textContent(value) {
    this._text = value;
    this.children = [];
  }
  get textContent() {
    return this._text + this.children.map((c) => c.textContent).join("");
  }
  querySelectorAll(selector) {
    const wanted = selector.toUpperCase();
    const out = [];
    for (const child of this.children) {
      if (child.tagName === wanted) out.push(child);
      if (child.querySelectorAll) out.push(...child.querySelectorAll(selector));
    }
    return out;
  }
}

global.document = {
  createElement: (tag) => new Node(tag),
  createTextNode: (text) => {
    const node = new Node(null);
    node._text = text;
    return node;
  },
};

const { renderMarkdown } = require("./markdown.js");

let passed = 0;
let failed = 0;

function check(name, fn) {
  try {
    fn();
    passed += 1;
    console.log("  [ok  ] " + name);
  } catch (err) {
    failed += 1;
    console.log("  [FAIL] " + name + " -- " + err.message);
  }
}

function render(text) {
  return renderMarkdown(new Node("div"), text);
}

const count = (node, tag) => node.querySelectorAll(tag).length;

console.log("\nBLOCKS");

check("headings become heading elements, not h1", () => {
  const out = render("# Title\n## Section\n### Detail");
  assert.strictEqual(count(out, "h2"), 1);
  assert.strictEqual(count(out, "h3"), 1);
  assert.strictEqual(count(out, "h4"), 1);
  assert.strictEqual(count(out, "h1"), 0, "h1 belongs to the page, not an answer");
});

check("bulleted lists become one list with items", () => {
  const out = render("- alpha\n- beta\n- gamma");
  assert.strictEqual(count(out, "ul"), 1);
  assert.strictEqual(count(out, "li"), 3);
});

check("numbered lists become an ordered list", () => {
  const out = render("1. first\n2. second");
  assert.strictEqual(count(out, "ol"), 1);
  assert.strictEqual(count(out, "li"), 2);
});

check("nested items nest rather than flatten", () => {
  const out = render("- top\n  - inner\n  - inner two\n- next");
  assert.strictEqual(count(out, "ul"), 2);
  assert.strictEqual(count(out, "li"), 4);
});

check("tables need a separator row to be a table", () => {
  const out = render("| a | b |\n|---|---|\n| 1 | 2 |");
  assert.strictEqual(count(out, "table"), 1);
  assert.strictEqual(count(out, "th"), 2);
  assert.strictEqual(count(out, "td"), 2);
});

check("pipes without a separator stay prose", () => {
  const out = render("run | grep foo | wc -l");
  assert.strictEqual(count(out, "table"), 0);
  assert.ok(out.textContent.includes("grep foo"));
});

// Reported from real use: models routinely omit the closing pipe. Requiring it
// meant the whole comparison rendered as pipe-littered prose.
check("a table with no trailing pipes still renders", () => {
  const out = render([
    "| Feature | TensorFlow | PyTorch",
    "| :--- | :--- | :--- |",
    "| Paradigm | Static graphs",
    "| Prototyping | Pythonic and direct",
  ].join("\n"));
  assert.strictEqual(count(out, "table"), 1);
  assert.strictEqual(count(out, "th"), 3);
  assert.ok(out.textContent.includes("Static graphs"));
});

check("ragged rows are padded rather than dropped", () => {
  const out = render("| a | b | c |\n|---|---|---|\n| 1 |\n| 1 | 2 | 3 |");
  assert.strictEqual(count(out, "td"), 6, "short rows padded to header width");
});

check("an aligned separator row is recognised", () => {
  const out = render("| a | b |\n| :--- | ---: |\n| 1 | 2 |");
  assert.strictEqual(count(out, "table"), 1);
});

check("blockquotes and rules render", () => {
  const out = render("> quoted line\n\n---\n\nafter");
  assert.strictEqual(count(out, "blockquote"), 1);
  assert.strictEqual(count(out, "hr"), 1);
});

check("paragraphs are separated by blank lines", () => {
  const out = render("first para\n\nsecond para");
  assert.strictEqual(count(out, "p"), 2);
});

console.log("\nCODE");

check("fenced code is one block, verbatim", () => {
  const out = render("before\n```python\nif x < 3:\n    pass\n```\nafter");
  const pre = out.querySelectorAll("pre");
  assert.strictEqual(pre.length, 1);
  assert.strictEqual(pre[0].textContent, "if x < 3:\n    pass");
  assert.strictEqual(pre[0].dataset.language, "python");
});

check("markdown inside code is not interpreted", () => {
  const out = render("```\n# not a heading\n- not a list\n| not | a table |\n```");
  assert.strictEqual(count(out, "h2"), 0);
  assert.strictEqual(count(out, "ul"), 0);
  assert.strictEqual(count(out, "table"), 0);
  assert.ok(out.textContent.includes("# not a heading"));
});

check("inline code, bold and italic render", () => {
  const out = render("use `run_code`, it is **required** and *fast*");
  assert.strictEqual(count(out, "code"), 1);
  assert.strictEqual(count(out, "strong"), 1);
  assert.strictEqual(count(out, "em"), 1);
});

check("snake_case is not mangled into italics", () => {
  const out = render("call my_var_name and other_thing_here");
  assert.strictEqual(count(out, "em"), 0);
  assert.ok(out.textContent.includes("my_var_name"));
});

check("markdown inside an inline code span stays literal", () => {
  const out = render("the literal `**not bold**` stays");
  assert.strictEqual(count(out, "strong"), 0);
  assert.ok(out.textContent.includes("**not bold**"));
});

// Reported from real use: the model answered "show me the code" with a bare
// function and no fence, so it rendered as paragraphs — indentation gone, no
// copy button, unreadable.
check("unfenced code is recognised and framed", () => {
  const out = render([
    "Here is the function:",
    "",
    "def reverse_linked_list(head):",
    "    prev = None",
    "    while current is not None:",
    "        prev = current",
    "    return prev",
    "",
    "It runs in linear time.",
  ].join("\n"));
  assert.strictEqual(count(out, "pre"), 1, "the function should be one code block");
  assert.ok(out.querySelectorAll("pre")[0].textContent.includes("    prev = None"),
            "indentation must survive");
  assert.ok(out.textContent.includes("It runs in linear time."), "prose must remain prose");
});

check("prose is never mistaken for code", () => {
  const out = render([
    "There are three points to consider here.",
    "The first is speed, the second is memory, and the third is clarity.",
    "None of this should end up looking like a program.",
  ].join("\n"));
  assert.strictEqual(count(out, "pre"), 0);
});

check("a single code-ish line is left alone", () => {
  const out = render("Set it with `x = 1` or write x = 1 on its own.");
  assert.strictEqual(count(out, "pre"), 0);
});

check("an already-fenced answer is untouched", () => {
  const out = render("```python\ndef f():\n    return 1\n```\n\ndef g():\n    return 2");
  assert.strictEqual(count(out, "pre"), 1, "the model's own fencing decides");
});

console.log("\nSAFETY");

check("a script tag in an answer stays text", () => {
  const out = render("plain <script>alert(1)</script> tag");
  assert.strictEqual(count(out, "script"), 0);
  assert.ok(out.textContent.includes("<script>alert(1)</script>"));
});

check("html in a table cell stays text", () => {
  const out = render("| x | y |\n|---|---|\n| <img onerror=1> | <b>no</b> |");
  assert.strictEqual(count(out, "img"), 0);
  assert.strictEqual(count(out, "b"), 0);
  assert.ok(out.textContent.includes("<img onerror=1>"));
});

check("javascript: links are not clickable", () => {
  const out = render("[click me](javascript:alert(1))");
  assert.strictEqual(count(out, "a"), 0, "must not become a link");
  assert.ok(out.textContent.includes("javascript:alert(1)"));
});

check("http links are clickable and isolated", () => {
  const out = render("see [docs](https://example.com/x)");
  const links = out.querySelectorAll("a");
  assert.strictEqual(links.length, 1);
  assert.strictEqual(links[0].href, "https://example.com/x");
  assert.strictEqual(links[0].rel, "noopener noreferrer");
});

check("data: URLs are not clickable", () => {
  const out = render("[x](data:text/html,<script>1</script>)");
  assert.strictEqual(count(out, "a"), 0);
});

console.log("\nROBUSTNESS");

check("empty and null input render nothing and do not throw", () => {
  assert.strictEqual(render("").textContent, "");
  assert.strictEqual(render(null).textContent, "");
  assert.strictEqual(render(undefined).textContent, "");
});

check("an unclosed code fence still renders", () => {
  const out = render("text\n```python\nprint(1)");
  assert.strictEqual(count(out, "pre"), 1);
  assert.ok(out.textContent.includes("print(1)"));
});

check("a malformed table does not throw", () => {
  const out = render("| a |\n|---|\n| broken | extra | cells |");
  assert.strictEqual(count(out, "table"), 1);
});

check("no text is lost in a mixed document", () => {
  const source = [
    "## Findings",
    "",
    "Two things matter:",
    "",
    "- the **first** point",
    "- the second, see `notes.txt`",
    "",
    "| file | size |",
    "|---|---|",
    "| a.txt | 12 |",
    "",
    "> a quoted remark",
    "",
    "```js",
    "const x = 1;",
    "```",
    "",
    "Done.",
  ].join("\n");
  const out = render(source);
  const text = out.textContent;
  for (const fragment of ["Findings", "first", "notes.txt", "a.txt", "12",
                          "quoted remark", "const x = 1;", "Done."]) {
    assert.ok(text.includes(fragment), "lost: " + fragment);
  }
  assert.strictEqual(count(out, "table"), 1);
  assert.strictEqual(count(out, "pre"), 1);
  assert.strictEqual(count(out, "blockquote"), 1);
});


// The renderer must not require its siblings. It renders every answer, so a
// missing optional script cannot be allowed to blank the conversation — and
// that independence is exactly what lets this file run in Node at all.
check("renders with no icon set present", () => {
  assert.strictEqual(typeof global.icons, "undefined", "test runs without icons.js");
  const out = render("```python\nprint(1)\n```");
  assert.strictEqual(count(out, "pre"), 1);
  assert.ok(out.textContent.includes("Copy"), "buttons still carry their label");
});

console.log(`\n${passed}/${passed + failed} markdown tests pass`);
process.exit(failed ? 1 : 0);
