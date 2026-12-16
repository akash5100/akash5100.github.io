<%*
const content = tp.file.content ?? "";
const figCount = (content.match(/<figcaption>\s*<strong>\s*Fig\.\s*\d+/gi) || []).length + 1;
const sel = (tp.file.selection() ?? "").trim();
let src = "";
let alt = "";
const mdMatch = sel.match(/^!\[([^\]]*)\]\(([^)\s]+)\)$/);
const wikiMatch = sel.match(/^!\[\[([^|\]]+)(?:\|([^\]]+))?\]\]$/);
if (mdMatch) {
  alt = mdMatch[1].trim();
  src = mdMatch[2].trim();
} else if (wikiMatch) {
  src = wikiMatch[1].trim();
  alt = (wikiMatch[2] ?? "").trim();
} else if (sel && !/\s/.test(sel)) {
  src = sel;
}
-%>
<figure style="text-align: center;">
  <img src="<% src ? src : tp.file.cursor() %>" alt="<% alt %>" style="max-width: 100%; height: auto;">
  <figcaption><strong>Fig. <% figCount %>.</strong> <% src ? tp.file.cursor() : "" %></figcaption>
</figure>
