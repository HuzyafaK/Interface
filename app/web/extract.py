"""HTML to the words that matter.

`trafilatura` and `readability-lxml` both do this well and neither is installed,
so this is the readability idea implemented directly on `lxml`, which is: score
every block by how much of it is prose rather than markup, and keep the subtree
that wins. It is perhaps forty lines and it removes the navigation, the cookie
banner and the footer, which is what actually matters.

Why bother, rather than dumping the page: on a 16k window a single news article
with its chrome is a quarter of the context, and three of them is the whole
conversation. Extraction is not tidiness here, it is what makes the feature
possible at all.

Two things the extraction deliberately does *not* do:

* **It does not run scripts or fetch subresources.** Nothing here executes; it
  parses. A page cannot make this stage do anything.
* **It does not strip anything that looks like an injection.** That would be a
  filter, and a filter invites reliance on it. Untrusted text stays exactly as
  written, is labelled as data, and is contained by the taint rules instead.
"""
from __future__ import annotations

import html
import re
from urllib.parse import urljoin

# Whole subtrees that are never the content of a page.
_STRIP = (
    "script", "style", "noscript", "iframe", "svg", "canvas", "form",
    "nav", "header", "footer", "aside", "template", "button", "select",
)

# Attribute values that mark chrome even when the tag does not.
_CHROME = re.compile(
    r"\b(nav|menu|sidebar|footer|header|banner|cookie|consent|subscribe|"
    r"newsletter|promo|advert|ad-|social|share|comment|related|breadcrumb|"
    r"pagination|masthead|skip-link|toc|table-of-contents|site-index|"
    r"infobox|navbox|metadata|mw-jump|catlinks)\b",
    re.I,
)

_BLOCK_TAGS = {"p", "li", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6",
               "td", "th", "dd", "dt", "figcaption"}


def _text_of(node) -> str:
    return " ".join((node.text_content() or "").split())


def _score(node) -> float:
    """How much of this subtree is prose.

    Link-heavy blocks are menus; comma-heavy blocks are sentences. Both signals
    are from the original readability heuristic and both still work.
    """
    text = _text_of(node)
    if len(text) < 60:
        return 0.0
    link_text = sum(len(_text_of(a)) for a in node.iter("a"))
    link_density = link_text / max(len(text), 1)
    if link_density > 0.5:
        return 0.0
    commas = text.count(",") + text.count("،") + text.count("；")
    paragraphs = len([p for p in node.iter("p", "li") if len(_text_of(p)) > 40])
    return len(text) * (1 - link_density) + commas * 12 + paragraphs * 40


def _to_markdown(node, base_url: str) -> str:
    """The kept subtree as readable text, with structure and links preserved."""
    lines: list[str] = []

    def emit(element):
        tag = str(element.tag).lower() if isinstance(element.tag, str) else ""
        if tag in _BLOCK_TAGS:
            text = _text_of(element)
            if not text:
                return
            if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit():
                lines.append("#" * int(tag[1]) + " " + text)
            elif tag == "li":
                lines.append("- " + text)
            elif tag == "blockquote":
                lines.append("> " + text)
            elif tag == "pre":
                lines.append("```\n" + (element.text_content() or "").strip() + "\n```")
            else:
                lines.append(text)
            return
        for child in element:
            emit(child)

    emit(node)

    # Links are kept as a list at the end rather than inline: inline URLs eat a
    # 16k window alive, and what the model needs is "where could I go next",
    # which is a list.
    seen: list[str] = []
    for anchor in node.iter("a"):
        href = (anchor.get("href") or "").strip()
        label = _text_of(anchor)
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        if len(label) < 3:
            continue
        full = urljoin(base_url, href)
        entry = f"- {label[:90]} → {full}"
        if entry not in seen:
            seen.append(entry)

    body = "\n\n".join(l for l in lines if l.strip())
    if seen[:25]:
        body += "\n\n## Links on this page\n" + "\n".join(seen[:25])
    return body


def title_of(tree) -> str:
    for path in ("//meta[@property='og:title']/@content", "//h1", "//title"):
        found = tree.xpath(path)
        if found:
            value = found[0] if isinstance(found[0], str) else _text_of(found[0])
            value = html.unescape(" ".join(str(value).split()))
            if value:
                return value[:200]
    return ""


def extract(raw_html: str, base_url: str = "") -> dict:
    """(title, text) for a page, keeping only the part a person would read."""
    from lxml import html as lxml_html

    try:
        tree = lxml_html.fromstring(raw_html)
    except Exception:
        # Not parseable as HTML: treat it as the text it is.
        text = re.sub(r"<[^>]+>", " ", raw_html or "")
        return {"title": "", "text": " ".join(text.split())}

    title = title_of(tree)

    for tag in _STRIP:
        for node in tree.iter(tag):
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
    for node in list(tree.iter()):
        if not isinstance(node.tag, str):
            continue
        marker = " ".join(filter(None, [node.get("class"), node.get("id"),
                                        node.get("role"), node.get("aria-label")]))
        if marker and _CHROME.search(marker):
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)

    candidates = [n for n in tree.iter("article", "main", "div", "section", "body")
                  if isinstance(n.tag, str)]
    best, best_score = None, 0.0
    for node in candidates:
        score = _score(node)
        if score > best_score:
            best, best_score = node, score

    if best is None:
        best = tree
    text = _to_markdown(best, base_url)
    if len(text) < 200:
        # The heuristic found nothing convincing; the whole document is better
        # than a confident empty answer.
        text = _to_markdown(tree, base_url)
    return {"title": title, "text": text.strip()}
