// Relationship map: topics in reading order, links drawn as arcs beside them.
import { h } from "./util.js";

// [type, label, as seen from src, as seen from dst]. Color follows the group, so types share their group's hue.
const GROUPS = [
  { id: "concept", side: "right", title: "Concepts", types: [
    ["prerequisite", "Uses earlier definition", "Uses earlier definition in", "Defines a term used later in"],
    ["defined_later", "Term defined later", "Uses a term defined later in", "Defines a term used earlier in"],
    ["also_defines", "Same term defined", "Also defined in", "Also defined in"],
    ["mention", "Related mention", "Related mention in", "Related mention in"]] },
  { id: "reference", side: "right", title: "References", types: [["references", "Refers to", "Refers to", "Referred to by"]] },
  { id: "similar", side: "left", title: "Similarity", types: [["similar", "Similar", "Similar to", "Similar to"]] },
  { id: "structure", side: "left", title: "Structure", types: [
    ["parent", "Part of", "Part of", "Contains"],
    ["continues", "Continues", "Continues", "Continued in"],
    ["next", "Next", "Followed by", "Follows"]] },
];
const TYPES = Object.fromEntries(GROUPS.flatMap((g) => g.types.map(([id, label, from, to]) => [id, { id, label, from, to, group: g }])));
/** What to call a link. If only the term model found the term, nobody defines it: both topics just name it. */
const typeOf = (e) => (e.method === "term_model" ? "mention" : e.type);
const known = (graph) => graph.edges.filter((e) => TYPES[typeOf(e)]);

/** What a link rests on. The weight ranks links, it is no probability. */
function basis(e) {
  if (e.score != null) return `similarity ${e.score.toFixed(2)}`;
  const why = e.method === "term_model" ? "found by the term model, " : e.evidence_role === "heading" ? "a heading names the term, " : "";
  return `${why}weight ${e.confidence}`;
}

/** Links of one topic, grouped under phrases such as "Refers to"; shared by the reader and the map. */
export function topicLinks(graph, key, { types, onopen }) {
  const nodes = new Map(graph.nodes.map((n) => [n.key, n]));
  const labels = new Map(graph.concepts.map((c) => [c.id, c.label]));
  const groups = new Map();
  for (const e of known(graph)) {
    const type = TYPES[typeOf(e)];
    if ((e.src !== key && e.dst !== key) || (types && !types.has(type.id))) continue;
    const outgoing = e.src === key;
    const phrase = outgoing ? type.from : type.to;
    const other = nodes.get(outgoing ? e.dst : e.src);
    if (!other) continue;
    if (!groups.has(phrase)) groups.set(phrase, { group: type.group.id, items: [] });
    groups.get(phrase).items.push({ e, other });
  }
  const order = Object.values(TYPES).flatMap((t) => [t.from, t.to]);
  return [...groups].sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0])).map(([phrase, { group, items }]) =>
    h("div", { class: "link-group" },
      h("h3", {}, h("i", { class: `swatch ${group}` }), phrase),
      h("ul", {}, items.map(({ e, other }) => h("li", {},
        h("button", { class: "link", onclick: () => onopen(other) }, other.title),
        e.via && h("span", { class: "via" }, e.via.map((v) => labels.get(v) ?? v).join(", ")),
        e.evidence && h("q", {}, e.evidence),
        h("small", {}, basis(e)))))));
}

const shown = new Set(Object.keys(TYPES).filter((t) => t !== "next"));
const ROW = 30;

export function mapView(graph, { openTopic }) {
  const index = new Map(graph.nodes.map((n, i) => [n.key, i]));
  const edges = known(graph).filter((e) => index.has(e.src) && index.has(e.dst));
  const counts = {};
  for (const e of edges) counts[typeOf(e)] = (counts[typeOf(e)] ?? 0) + 1;
  let selected = null;

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true"); // the side panel lists the same links as text
  const tip = h("div", { class: "tip", hidden: true });
  const panel = h("aside", { class: "links-panel", "aria-live": "polite" });
  const rows = graph.nodes.map((n) => h("button", {
    class: "map-row", title: n.title, style: { "--depth": Math.min(n.path.length, 4) },
    onclick: () => select(selected === n.key ? null : n.key),
    ondblclick: () => openTopic(n),
    onmouseenter: () => highlight(n.key), onmouseleave: () => highlight(selected),
    onfocus: () => highlight(n.key), onblur: () => highlight(selected),
  }, h("span", {}, n.title)));
  const plot = h("div", { class: "map-plot" }, svg, h("div", { class: "map-rows" }, rows), tip);

  const filters = h("div", { class: "filters", role: "group", "aria-label": "Link types" },
    GROUPS.filter((g) => g.types.some(([t]) => counts[t])).map((g) => h("div", { class: "filter-group" },
      h("span", { class: "filter-title" }, h("i", { class: `swatch ${g.id}` }), g.title),
      g.types.filter(([t]) => counts[t]).map(([t, label]) => h("label", {},
        h("input", { type: "checkbox", checked: shown.has(t), onchange: (e) => {
          e.target.checked ? shown.add(t) : shown.delete(t);
          draw();
          select(selected);
        } }), `${label} `, h("small", {}, counts[t]))))));

  const svgEl = (tag, attrs) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  };

  function draw() {
    const width = plot.clientWidth;
    if (!width) return;
    const label = Math.min(400, width * 0.56);
    const side = (width - label) / 2;
    plot.style.setProperty("--side", `${side}px`);
    const height = graph.nodes.length * ROW;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", width);
    svg.setAttribute("height", height);
    const visible = edges.filter((e) => shown.has(typeOf(e)));
    const longest = Math.max(1, ...visible.map((e) => Math.abs(index.get(e.src) - index.get(e.dst))));
    svg.replaceChildren(...visible.map((e) => {
      const { id, group } = TYPES[typeOf(e)];
      const dir = group.side === "right" ? 1 : -1;
      const x = dir > 0 ? side + label + 2 : side - 2;
      const [a, b] = [index.get(e.src), index.get(e.dst)];
      // ends are offset within the row so arrows into and out of a topic don't sit on each other
      const y1 = (a + 0.5) * ROW + (b > a ? 5 : -5);
      const y2 = (b + 0.5) * ROW + (b > a ? -5 : 5);
      const reach = (0.2 + 0.8 * Math.sqrt(Math.abs(a - b) / longest)) * (side - 14) / 0.75;
      const d = `M${x},${y1} C${x + dir * reach},${y1} ${x + dir * reach},${y2} ${x},${y2}`;
      const g = svgEl("g", { class: `arc ${group.id}`, "data-src": e.src, "data-dst": e.dst });
      const hit = svgEl("path", { d, class: "hit" });
      hit.addEventListener("mousemove", (ev) => showTip(ev, e, g));
      hit.addEventListener("mouseleave", () => { tip.hidden = true; g.classList.remove("hover"); });
      hit.addEventListener("click", () => select(e.src));
      g.append(svgEl("path", { d, class: "line" }), hit);
      if (!["similar", "also_defines", "mention"].includes(id)) {
        g.append(svgEl("path", { class: "head", d: `M${x},${y2} l${dir * 7},-3.5 v7 z` }));
      }
      return g;
    }));
    highlight(selected);
  }

  function showTip(ev, e, g) {
    const [src, dst] = [graph.nodes[index.get(e.src)], graph.nodes[index.get(e.dst)]];
    tip.replaceChildren(h("strong", {}, src.title), h("span", {}, TYPES[typeOf(e)].from.toLowerCase()), h("strong", {}, dst.title),
      e.evidence ? h("q", {}, e.evidence) : "");
    tip.hidden = false;
    g.classList.add("hover");
    const box = plot.getBoundingClientRect();
    tip.style.left = `${Math.min(Math.max(0, ev.clientX - box.left + 12), box.width - tip.offsetWidth)}px`;
    tip.style.top = `${ev.clientY - box.top + 16}px`;
  }

  function highlight(key) {
    const near = new Set([key]);
    for (const g of svg.children) {
      const on = key != null && (g.dataset.src === key || g.dataset.dst === key);
      g.classList.toggle("on", on);
      if (on) near.add(g.dataset.src).add(g.dataset.dst);
    }
    plot.classList.toggle("focused", key != null);
    rows.forEach((r, i) => {
      r.classList.toggle("near", near.has(graph.nodes[i].key));
      r.classList.toggle("selected", graph.nodes[i].key === selected);
      r.setAttribute("aria-pressed", graph.nodes[i].key === selected);
    });
  }

  function select(key) {
    selected = key;
    highlight(key);
    const node = graph.nodes[index.get(key)];
    if (!node) {
      panel.replaceChildren(h("p", { class: "muted" }, "Select a topic to see its links and the text behind each one. Arrows point to the topic that has the definition or is referred to."));
      return;
    }
    const links = topicLinks(graph, key, { types: shown, onopen: (n) => select(n.key) });
    panel.replaceChildren(h("h2", {}, node.title), h("button", { class: "primary", onclick: () => openTopic(node) }, "Read topic"),
      ...(links.length ? links : [h("p", { class: "muted" }, "No links of the types shown.")]));
  }

  select(null);
  const observer = new ResizeObserver(draw);
  observer.observe(plot);
  return h("div", { class: "map" }, filters, h("div", { class: "map-body" }, plot, panel));
}
