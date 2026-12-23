// The "Stages" tab: what each step of a conversion stored, its log, and deleting it.
import { api, docPath, duration, fileSize, h, openDialog, toast } from "./util.js";

const STATUS = { done: "Done", reused: "Done", incomplete: "Incomplete", failed: "Failed", running: "Running" };
const when = (seconds) => new Date(seconds * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

function settingsText(value) {
  if (value === null || value === "") return "–";
  if (Array.isArray(value)) return value.join(", ") || "–";
  return typeof value === "object" ? Object.entries(value).map(([k, v]) => `${k} ${settingsText(v)}`).join(", ") || "–" : String(value);
}

export async function stagesView(name, busy) {
  const base = docPath(name);
  const root = h("div", { class: "page stages" });

  async function remove(question, detail, path) {
    const yes = await openDialog(question, (close) => [h("p", {}, detail),
      h("div", { class: "actions" }, h("button", { onclick: () => close() }, "Cancel"), h("button", { class: "danger", onclick: () => close(true) }, "Delete"))]);
    if (!yes) return;
    try { await api(path, { method: "DELETE" }); toast("Deleted"); } catch (e) { toast(e.message, true); }
    await load();
  }

  function result(stage, r) {
    const path = `${base}/stages/${stage.stage}/${r.key}`;
    const log = h("pre", { class: "stage-log", tabindex: 0, "aria-label": `Log of ${stage.label}` });
    const details = h("details", {}, h("summary", {}, "Log"), log);
    details.addEventListener("toggle", async () => {
      if (!details.open) return;
      try { log.textContent = await api(`${path}/log`); } catch (e) { log.textContent = e.message; }
    });
    const settings = Object.entries(r.settings ?? {});
    return h("li", { class: r.in_last_run ? "" : "older" },
      h("div", { class: "stage-line" },
        h("span", { class: `stage-status ${r.status}` }, STATUS[r.status] ?? r.status),
        h("span", { class: "muted" }, [when(r.started), r.seconds != null && duration(Math.round(r.seconds)), fileSize(r.size),
          r.in_last_run ? r.reused && "used again by the latest run" : "from an earlier run"].filter(Boolean).join(" · ")),
        h("button", { class: "link", disabled: busy, "aria-label": `Delete this result of ${stage.label}`,
          onclick: () => remove("Delete this stored result?", "Its output and log are removed. The next conversion does this stage again. The topics stay as they are.", path) }, "Delete")),
      (r.error || r.summary) && h("p", { class: r.status === "failed" ? "stage-error" : "" }, r.error || r.summary),
      r.status === "incomplete" && h("p", { class: "muted" }, "Convert again to retry only what is missing."),
      details,
      settings.length > 0 && h("details", {}, h("summary", {}, "Settings it depends on"),
        h("dl", { class: "stage-settings" }, settings.map(([k, v]) => [h("dt", {}, k), h("dd", {}, settingsText(v))]))));
  }

  function render({ stages, caches }) {
    const stored = stages.some((s) => s.results.length);
    const open = new Set([...root.querySelectorAll("details.earlier[open]")].map((d) => d.dataset.stage));
    root.replaceChildren(
      h("p", { class: "muted" }, "Each stage works from the stored output of the one before it. Converting again only does the stages whose input or settings changed, and goes on after a failure."),
      h("ol", { class: "stage-list" }, stages.map((s) => {
        const latest = s.results.filter((r) => r.in_last_run), older = s.results.filter((r) => !r.in_last_run);
        return h("li", {}, h("h2", {}, s.label),
          s.skipped != null && h("p", { class: "muted" }, `Skipped: ${s.skipped}`),
          !s.results.length && s.skipped == null && h("p", { class: "muted" }, "Nothing stored."),
          latest.length > 0 && h("ul", {}, latest.map((r) => result(s, r))),
          older.length > 0 && h("details", { class: "earlier", "data-stage": s.stage, open: open.has(s.stage) },
            h("summary", {}, `Earlier results (${older.length})`), h("ul", {}, older.map((r) => result(s, r)))));
      })),
      stored && h("div", {}, h("button", { disabled: busy,
        onclick: () => remove("Delete all stage results?", "All stored outputs and logs of this document are removed. The topics, and the pages and answers below, stay.", `${base}/stages`) }, "Delete all stage results")),
      h("h2", {}, "Saved pages and answers"),
      h("p", { class: "muted" }, "What OCR engines and models returned. Kept separately, so doing a stage again doesn’t ask, or pay, for it twice."),
      caches.length ? h("table", { class: "docs" }, h("tbody", {}, caches.map((c) => h("tr", {},
        h("td", {}, h("span", {}, c.label), c.detail && h("span", { class: "muted" }, c.detail)),
        h("td", { class: "n" }, fileSize(c.size)),
        h("td", {}, h("button", { class: "link", disabled: busy, "aria-label": `Delete ${c.label}`,
          onclick: () => remove(`Delete “${c.label}”?`, c.may_cost ? "Getting this again may be billed by the online service." : "It is created again when needed, which can take a while.",
            `${base}/caches/${encodeURIComponent(c.name)}`) }, "Delete")))))) : h("p", { class: "muted" }, "Nothing saved."));
  }

  async function load() { render(await api(`${base}/stages`)); }
  await load();
  return root;
}
