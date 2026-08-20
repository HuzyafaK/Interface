// Icons, drawn rather than typed.
//
// The previous version used text labels and typographic characters — "Copy",
// "＋", "↑". Characters borrowed from a font are at the mercy of that font:
// the send arrow came out hairline-thin because the glyph is designed for
// running text, not for a 36px button. And a row of word-buttons under every
// message is visually louder than the message.
//
// These are inline SVG on a 24-unit grid with a 2.0 stroke and round joins, so
// weight is consistent at any size and nothing depends on a font being present.
// Inline also means they inherit `currentColor` and need no network.

(function (global) {
  "use strict";

  const PATHS = {
    // Two overlapping sheets: the shape everyone already reads as "copy".
    copy: '<rect x="9" y="9" width="11" height="11" rx="2"/>' +
          '<path d="M5 15V5a2 2 0 0 1 2-2h8"/>',
    edit: '<path d="M4 20h4L19 9a2.5 2.5 0 0 0-3.5-3.5L4.5 16.5V20z"/>' +
          '<path d="M14 6.5 17.5 10"/>',
    // A circular arrow, which reads as "again" rather than "undo".
    retry: '<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 5v6h-6"/>',
    check: '<path d="M5 13l4 4L19 7"/>',
    globe: '<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17"/>'
         + '<path d="M12 3.5a13 13 0 0 1 0 17a13 13 0 0 1 0-17z"/>',
    search: '<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>',
    clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
    // An arrow curving back on itself and to the left -- the direction is what
    // separates "undo" from `retry`, which curves forward.
    undo: '<path d="M4 13a8 8 0 1 1 2.3 5.7"/><path d="M4 7v6h6"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    // A plain arrow, drawn heavy. The thin one was a font glyph meant for
    // running text; the first replacement was a paper plane, which reads as
    // "send an email" rather than "go". An arrow is the honest shape, and at
    // 2.6 weight on a 34px button it has the presence the glyph lacked.
    send: '<path d="M12 19.5V5.5" stroke-width="2.6"/>' +
          '<path d="M5.5 12 12 5.5 18.5 12" stroke-width="2.6"/>',
    stop: '<rect x="7" y="7" width="10" height="10" rx="2" ' +
          'fill="currentColor" stroke="none"/>',
    close: '<path d="M6 6l12 12M18 6 6 18"/>',
    menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
    // Three sliders. The shape everyone reads as "the things I can change".
    sliders: '<path d="M4 7h9M17 7h3M4 12h3M11 12h9M4 17h13M21 17h-1"/>'
           + '<circle cx="15" cy="7" r="2"/><circle cx="9" cy="12" r="2"/>'
           + '<circle cx="19" cy="17" r="2"/>',
    pin: '<path d="M9 3h6l-1 6 3.5 3.5H6.5L10 9 9 3z"/><path d="M12 12.5V21"/>',
    trash: '<path d="M4 7h16"/><path d="M9 7V5h6v2"/>' +
           '<path d="M6 7l1 13h10l1-13"/>',
    file: '<path d="M13 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V9z"/>' +
          '<path d="M13 3v6h6"/>',
    page: '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M4 9h16"/>',
    image: '<rect x="4" y="5" width="16" height="14" rx="2"/>' +
           '<circle cx="9" cy="10" r="1.4"/><path d="M5 17l4.5-4.5L19 19"/>',
    code: '<path d="M9 8 5 12l4 4"/><path d="m15 8 4 4-4 4"/>',
    text: '<path d="M5 6h14M5 12h14M5 18h9"/>',
    open: '<path d="M14 4h6v6"/><path d="M20 4 11 13"/>' +
          '<path d="M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4"/>',
    chevron: '<path d="m9 6 6 6-6 6"/>',
    quote: '<path d="M7 7h4v4a4 4 0 0 1-4 4"/><path d="M14 7h4v4a4 4 0 0 1-4 4"/>',
  };

  function icon(name, size) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("width", size || 16);
    svg.setAttribute("height", size || 16);
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    // The paths are ours, not model output, so this is markup we wrote.
    svg.innerHTML = PATHS[name] || PATHS.file;
    return svg;
  }

  // An icon button always carries a label for screen readers and a tooltip for
  // everyone else: an icon on its own is a guess until you hover it.
  function iconButton(name, label, className, size) {
    const button = document.createElement("button");
    button.className = className || "act";
    button.type = "button";
    button.title = label;
    button.setAttribute("aria-label", label);
    button.appendChild(icon(name, size));
    return button;
  }

  function setIcon(button, name, size) {
    button.textContent = "";
    button.appendChild(icon(name, size));
  }

  global.icons = { icon, iconButton, setIcon, names: Object.keys(PATHS) };
})(window);
