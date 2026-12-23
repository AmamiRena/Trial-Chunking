import { api, h, plural, toast } from "./util.js";
import { createForm } from "./fields.js";

let draft = {}; // unsaved edits survive going to another page and back

window.addEventListener("beforeunload", (e) => { if (Object.keys(draft).length) e.preventDefault(); });

export async function settingsPage(view) {
  const data = await api("/settings");
  let saved = data.values;

  const count = h("span", {});
  const save = h("button", { class: "primary", type: "submit" }, "Save changes");
  const discard = h("button", { type: "button", onclick: () => { form.write(saved); update(); } }, "Discard");
  const bar = h("div", { class: "savebar" }, count, discard, save);

  const form = createForm("set", update);
  function update() {
    draft = form.changes(saved);
    const [n, bad] = [Object.keys(draft).length, form.errors()];
    bar.hidden = !n && !bad;
    count.textContent = bad ? `${plural(bad, "setting")} to correct` : plural(n, "unsaved change");
    save.disabled = bad > 0;
  }

  async function submit(e) {
    e.preventDefault();
    if (form.errors() || !Object.keys(draft).length) return;
    save.disabled = true;
    try {
      const fresh = await api("/settings", { method: "PATCH", json: draft });
      saved = fresh.values;
      banner.hidden = true;
      form.write(saved);
      toast("Saved to config.yaml");
    } catch (err) {
      toast(err.message, true);
    }
    update();
  }

  const banner = h("p", { class: "notice error", hidden: !data.error },
    `config.yaml has a problem, so defaults are shown below. ${data.error ?? ""}`);
  const pending = draft;

  view.append(h("div", { class: "settings" },
    h("nav", { class: "side", "aria-label": "Settings sections" },
      [{ id: "keys", title: "API keys" }, ...data.sections].map((s) =>
        h("button", { class: "side-link", onclick: () => document.getElementById(`section-${s.id}`).scrollIntoView({ behavior: "smooth" }) }, s.title))),
    h("div", { class: "settings-body" },
      h("h1", {}, "Settings"),
      h("p", { class: "muted" }, "Saved to ", h("code", {}, data.config_path),
        ". The command line uses the same file with ", h("code", {}, "-c config.yaml"), "."),
      banner,
      keysSection(data),
      h("form", { onsubmit: submit, novalidate: true },
        data.sections.map((s) => h("section", { id: `section-${s.id}` },
          h("h2", {}, s.title), h("p", { class: "muted" }, s.intro),
          s.fields.map((f) => form.add(f, { value: saved[f.path], defaultValue: data.defaults[f.path] })))),
        bar))));
  form.write(pending);
  update();
}

function keysSection(data) {
  const list = h("div", {});
  const show = (keys) => list.replaceChildren(...keys.map(keyRow));

  async function change(path, options, message) {
    try {
      show(await api(path, options));
      toast(message);
    } catch (e) {
      toast(e.message, true);
    }
  }

  function keyRow(key) {
    const input = h("input", { type: "password", id: `key-${key.name}`, autocomplete: "off", spellcheck: "false",
      placeholder: key.source ? "Replace key" : "Paste key" });
    const ending = key.ending ? ` (ends in ${key.ending})` : "";
    const status = key.source === "terminal" ? `Set in the terminal${ending}` : key.source ? `Saved${ending}` : "Not set";
    return h("form", { class: "field key-row", onsubmit: (e) => {
      e.preventDefault();
      if (input.value.trim()) change(`/keys/${key.name}`, { method: "PUT", json: { value: input.value } }, `${key.name} saved`);
    } },
      h("label", { for: input.id }, key.provider, h("code", {}, key.name)),
      h("div", { class: "control" },
        h("span", { class: key.source ? "key-status set" : "key-status" }, status),
        key.source !== "terminal" && [input, h("button", { type: "submit" }, "Save key")],
        key.source === "file" && h("button", { type: "button", class: "link", onclick: () =>
          change(`/keys/${key.name}`, { method: "DELETE" }, `${key.name} removed`) }, "Remove")),
      h("p", { class: "help" },
        key.source === "terminal" ? "Change it in the terminal that starts the app." :
        !key.installed ? `Needs an extra package: pip install 'doc2topics[${key.provider}]'` : ""));
  }

  show(data.keys);
  return h("section", { id: "section-keys" }, h("h2", {}, "API keys"),
    h("p", { class: "muted" }, "Only needed for the providers you choose below. Keys are stored as plain text in ",
      h("code", {}, data.env_path), ", readable only by your user account."),
    list);
}
