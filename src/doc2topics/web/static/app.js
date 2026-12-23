import { api, date, docPath, duration, h, num, openDialog, pages, plural, toast } from "./util.js";
import { createForm, same } from "./fields.js";
import { settingsPage } from "./settings.js";
import { mapView, topicLinks } from "./map.js";
import { stagesView } from "./stages.js";

const view = document.getElementById("view");
let visit = 0; // increases on navigation, so late answers for a page already left are dropped
let timer;

const docHash = (name, rest = "") => `#/doc/${encodeURIComponent(name)}${rest}`;
const isActive = (job) => job && ["queued", "running"].includes(job.status);

// -- routing

async function route() {
  const id = ++visit;
  clearTimeout(timer);
  const [page, ...args] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  for (const a of document.querySelectorAll("[data-nav]")) {
    const current = a.dataset.nav === (page === "settings" ? "settings" : "library");
    current ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  }
  const root = h("div", {});
  try {
    if (page === "settings") await settingsPage(root);
    else if (page === "doc") await documentPage(root, id, ...args);
    else await libraryPage(root, id);
  } catch (e) {
    root.replaceChildren(h("div", { class: "page" }, h("p", { class: "notice error" }, e.message), h("a", { href: "#/" }, "Back to documents")));
  }
  if (id !== visit) return;
  view.replaceChildren(root);
  document.title = page === "settings" ? "Settings – doc2topics" : root.dataset.title ? `${root.dataset.title} – doc2topics` : "doc2topics";
}

/** Repeats `check` every 1.5 s while this page is open and `check` returns true. */
function poll(id, check) {
  timer = setTimeout(async () => {
    if (id !== visit) return;
    let again = true;
    try { again = await check(); } catch { /* server restarting: keep trying */ }
    if (again && id === visit) poll(id, check);
  }, 1500);
}

function jobStatus(job) {
  const last = job.log.at(-1);
  if (isActive(job)) {
    return h("div", { class: "job" }, h("span", { class: "spinner" }), h("span", {}, job.stage),
      job.status === "running" && h("span", { class: "muted" }, duration(job.seconds)),
      last && h("span", { class: "job-log", title: job.log.join("\n") }, last));
  }
  return job.status === "failed" ? h("div", { class: "job failed" }, `${job.kind === "relate" ? "Map not rebuilt" : "Not converted"}: ${job.error}`) : null;
}

// -- documents

async function libraryPage(root, id) {
  let data = await api("/documents");
  const list = h("div", {});
  const input = h("input", { type: "file", accept: data.supported.join(","), hidden: true, onchange: () => add(input.files[0]) });
  const drop = h("div", { class: "drop",
    ondragover: (e) => { e.preventDefault(); drop.classList.add("over"); },
    ondragleave: () => drop.classList.remove("over"),
    ondrop: (e) => { e.preventDefault(); drop.classList.remove("over"); add(e.dataTransfer.files[0]); },
  }, h("button", { class: "primary", onclick: () => input.click() }, "Convert a document"), input,
    h("span", { class: "muted" }, "or drop a file here: PDF, EPUB, Word, PowerPoint, HTML or Markdown"));

  async function add(file) {
    input.value = "";
    if (!file) return;
    const doc = await runDialog({ title: `Convert ${file.name}`, file, action: "Convert", path: "/documents" });
    if (doc) refresh();
  }

  async function refresh() {
    data = await api("/documents");
    if (id !== visit) return false;
    render();
    const active = data.documents.some((d) => isActive(d.job));
    clearTimeout(timer);
    if (active) poll(id, refresh);
    return false;
  }

  function render() {
    list.replaceChildren(data.documents.length ? h("table", { class: "docs" },
      h("thead", {}, h("tr", {}, h("th", {}, "Document"), h("th", { class: "n" }, "Topics"), h("th", { class: "n" }, "Tokens"), h("th", {}, "Converted"))),
      h("tbody", {}, data.documents.map((d) => h("tr", {},
        h("td", {}, h("a", { class: "doc-title", href: docHash(d.name) }, d.title),
          h("span", { class: "muted" }, d.source), d.job && jobStatus(d.job),
          d.quality === "preview" && h("div", { class: "job failed" }, d.messages[0])),
        h("td", { class: "n" }, d.converted ? num(d.topics) : "–"),
        h("td", { class: "n" }, d.converted ? num(d.tokens) : "–"),
        h("td", {}, d.converted ? date(d.created) : isActive(d.job) ? "In progress" : "Not converted")))))
      : h("p", { class: "muted" }, "No documents yet. Converted documents appear here."));
  }

  render();
  if (data.documents.some((d) => isActive(d.job))) poll(id, refresh);
  root.append(h("div", { class: "page" }, h("h1", {}, "Documents"), drop, list,
    h("p", { class: "muted path" }, "Stored in ", h("code", {}, data.out_dir))));
}

/** Options for one run. Starts from Settings plus the document's previous options; only differences are sent. */
async function runDialog({ title, file, action, path, previous = {}, needsFile = false, source = "" }) {
  let settings;
  try { settings = await api("/settings"); } catch (e) { toast(e.message, true); return; }
  const isPdf = (file?.name ?? source).toLowerCase().endsWith(".pdf");
  const fields = settings.sections.flatMap((s) => s.fields.map((f) => ({ ...f, section: s })))
    .filter((f) => settings.per_run.includes(f.path) && (isPdf || !f.path.startsWith("pdf.")));
  const names = { "embeddings.provider": "Embeddings", "vlm.provider": "Picture descriptions" };

  return openDialog(title, (close) => {
    const form = createForm("run");
    const error = h("p", { class: "notice error", hidden: true });
    const start = h("button", { class: "primary", type: "submit" }, action);
    const picker = needsFile && h("input", { type: "file", id: "run-file", accept: source.slice(source.lastIndexOf(".")), required: true });

    async function submit(e) {
      e.preventDefault();
      if (form.errors()) return;
      const body = new FormData();
      const upload = file ?? (picker ? picker.files[0] : null);
      if (upload) body.append("file", upload);
      body.append("options", JSON.stringify(form.changes(settings.values)));
      start.disabled = true;
      start.textContent = upload ? "Uploading…" : "Starting…";
      try {
        close(await api(path, { method: "POST", form: body }));
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        start.disabled = false;
        start.textContent = action;
      }
    }

    return h("form", { onsubmit: submit },
      settings.error && h("p", { class: "notice error" }, settings.error),
      picker && h("div", { class: "field" }, h("label", { for: "run-file" }, "Original file"), h("div", { class: "control" }, picker),
        h("p", { class: "help" }, `The app has no copy of ${source}. Choose it once; it is kept for next time.`)),
      h("p", { class: "muted" }, "These apply to this document only. Everything else comes from ",
        h("a", { href: "#/settings", onclick: () => close() }, "Settings"), "."),
      fields.map((f) => form.add({ ...f, label: names[f.path] ?? f.label },
        { value: f.path in previous ? previous[f.path] : settings.values[f.path] })),
      error,
      h("div", { class: "actions" }, h("button", { type: "button", onclick: () => close() }, "Cancel"), start));
  });
}

async function documentPage(root, id, name, tab, file) {
  const doc = await api(docPath(name));
  tab ??= doc.converted ? "read" : "stages"; // a failed first run still has its logs
  root.dataset.title = doc.title;
  const busy = isActive(doc.job);
  const reload = () => route();
  if (busy) poll(id, async () => {
    const fresh = await api(docPath(name));
    if (id !== visit) return false;
    if (!isActive(fresh.job)) {
      if (fresh.job?.status === "done") toast(fresh.job.kind === "relate" ? "Map rebuilt" : "Converted");
      reload();
      return false;
    }
    status.replaceChildren(jobStatus(fresh.job));
    return true;
  });

  async function rerun() {
    const started = await runDialog({
      title: doc.converted ? "Convert again" : "Convert", action: doc.converted ? "Convert again" : "Convert",
      path: `${docPath(name)}/convert`, previous: doc.last_overrides, needsFile: !doc.has_source, source: doc.source,
    });
    if (started) reload();
  }
  async function relate() {
    try { await api(`${docPath(name)}/relate`, { method: "POST" }); reload(); } catch (e) { toast(e.message, true); }
  }
  async function remove() {
    const yes = await openDialog(`Delete “${doc.title}”?`, (close) => [
      h("p", {}, doc.converted ? `This removes its folder, with ${plural(doc.topics, "topic")}, pictures and the map:` : "This removes its folder:"),
      h("p", {}, h("code", {}, `out/${doc.name}`)), h("p", {}, "It can't be undone."),
      h("div", { class: "actions" }, h("button", { onclick: () => close() }, "Cancel"), h("button", { class: "danger", onclick: () => close(true) }, "Delete"))]);
    if (!yes) return;
    try {
      await api(docPath(name), { method: "DELETE" });
      toast(`Deleted ${doc.title}`);
      location.hash = "#/";
    } catch (e) { toast(e.message, true); }
  }

  const status = h("div", { class: "doc-status" }, doc.job && jobStatus(doc.job));
  const tabLink = (key, label) => h("a", { href: docHash(name, `/${key}`), "aria-current": tab === key ? "page" : null }, label);
  root.append(h("div", { class: "doc-head" },
    h("div", {}, h("h1", {}, doc.title),
      h("p", { class: "muted" }, [doc.source, doc.converted && plural(doc.topics, "topic"), doc.converted && `${num(doc.tokens)} tokens`].filter(Boolean).join(" · "))),
    h("div", { class: "doc-actions" },
      h("button", { onclick: rerun, disabled: busy }, doc.converted ? "Convert again" : "Convert"),
      doc.converted && h("button", { onclick: relate, disabled: busy }, "Rebuild map"),
      doc.converted && h("a", { class: "button", href: `/api${docPath(name)}/download` }, "Download"),
      h("button", { onclick: remove, disabled: busy }, "Delete")),
    status,
    doc.messages.length > 0 && h("div", { class: `notice${doc.quality === "preview" ? " error" : ""}` }, doc.messages.map((m) => h("p", {}, m))),
    h("nav", { class: "tabs", "aria-label": "Document views" }, doc.converted && [tabLink("read", "Topics"), tabLink("map", "Map")], tabLink("stages", "Stages"))));

  if (tab === "stages") return root.append(await stagesView(name, busy));
  if (!doc.converted) return;
  if (tab === "map") {
    const openTopic = (n) => (location.hash = docHash(name, `/read/${encodeURIComponent(n.file)}`));
    root.append(doc.graph ? mapView(doc.graph, { openTopic })
      : h("div", { class: "page" }, h("p", { class: "muted" }, "This document has no map yet. Use “Rebuild map” to create it.")));
  } else {
    await reader(root, doc, file);
  }
}

// -- reading

async function reader(root, doc, file) {
  const at = Math.max(0, doc.topic_list.findIndex((t) => t.file === file));
  const entry = doc.topic_list[at];
  if (!entry) return root.append(h("div", { class: "page" }, h("p", { class: "muted" }, "No topics were found in this document.")));
  const topic = await api(`${docPath(doc.name)}/topics/${encodeURIComponent(entry.file)}`);
  const href = (t) => docHash(doc.name, `/read/${encodeURIComponent(t.file)}`);

  let section = [];
  const toc = doc.topic_list.flatMap((t) => {
    const heading = same(t.path.slice(0, 1), section.slice(0, 1)) ? null : t.path[0];
    section = t.path;
    return [heading && h("li", { class: "toc-section" }, heading),
      h("li", {}, h("a", { href: href(t), "aria-current": t === entry ? "page" : null, style: { "--depth": Math.max(0, Math.min(t.path.length - 1, 3)) } },
        h("span", {}, t.title), h("small", {}, num(t.tokens))))];
  });

  const content = h("div", { class: "prose" });
  content.innerHTML = topic.html; // built and sanitized by web/render.py
  const copy = h("button", { onclick: async () => {
    try { await navigator.clipboard.writeText(topic.markdown); toast("Markdown copied"); } catch { toast("The browser blocked copying", true); }
  } }, "Copy Markdown");

  const node = doc.graph?.nodes.find((n) => n.file === entry.file);
  const links = node ? topicLinks(doc.graph, node.key, {
    types: new Set(["prerequisite", "defined_later", "also_defines", "mention", "references", "similar", "continues"]),
    onopen: (n) => (location.hash = href(n)),
  }) : [];
  const step = (t, label) => t ? h("a", { href: href(t) }, h("small", {}, label), t.title) : h("span", {});

  const tocBox = h("details", { class: "toc", open: matchMedia("(min-width: 860px)").matches }, h("summary", {}, "Contents"), h("ol", {}, toc));
  root.append(h("div", { class: "reader" }, tocBox,
    h("article", {},
      h("div", { class: "topic-meta" }, h("span", {}, [entry.path.join(" › "), pages(entry.pages), `${num(entry.tokens)} tokens`].filter(Boolean).join(" · ")), copy),
      content,
      h("nav", { class: "steps", "aria-label": "Neighbouring topics" }, step(doc.topic_list[at - 1], "Previous"), step(doc.topic_list[at + 1], "Next"))),
    h("aside", { class: "links-panel" }, links.length ? [h("h2", {}, "Connected topics"), links] : h("p", { class: "muted" }, "No linked topics."))));
  const scroll = tocScroll.name === doc.name ? tocScroll.top : 0;
  requestAnimationFrame(() => { tocBox.scrollTop = scroll; tocBox.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" }); window.scrollTo(0, 0); });
  tocBox.addEventListener("scroll", () => Object.assign(tocScroll, { name: doc.name, top: tocBox.scrollTop }));
}
const tocScroll = { name: null, top: 0 };

window.addEventListener("hashchange", route);
route();
