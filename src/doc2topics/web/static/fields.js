// One form control per setting type; used by the Settings page and by the convert dialog.
import { h } from "./util.js";

export const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const splitList = (text) => [...new Set(text.split(/[,\n]/).map((s) => s.trim()).filter(Boolean))];

function number(input, integer, required = true) {
  const text = input.value.trim();
  if (text === "" && !input.validity.badInput && !required) return null;
  const n = Number(text);
  if (text === "" || input.validity.badInput || !Number.isFinite(n)) throw new Error("Enter a number");
  if (integer && !Number.isInteger(n)) throw new Error("Enter a whole number");
  if (input.min !== "" && n < Number(input.min)) throw new Error(`Must be at least ${input.min}`);
  if (input.max !== "" && n > Number(input.max)) throw new Error(`Must be at most ${input.max}`);
  return n;
}

/** Returns {el, read, write}. read() throws an Error with a message for the user. */
function control(field, id, describedBy) {
  const common = { id, "aria-describedby": describedBy };
  const num = (props) => h("input", { type: "number", inputmode: "decimal", ...props });

  switch (field.type) {
    case "bool": {
      const el = h("input", { ...common, type: "checkbox", class: "switch", role: "switch" });
      return { el, read: () => el.checked, write: (v) => (el.checked = v) };
    }
    case "choice": {
      const el = h("select", common, field.options.map((o) => h("option", { value: o }, o)));
      return { el, read: () => el.value, write: (v) => (el.value = v) };
    }
    case "int":
    case "number": {
      const el = num({ ...common, min: field.min, max: field.max, step: field.type === "int" ? 1 : "any" });
      return { el, read: () => number(el, field.type === "int"), write: (v) => (el.value = v) };
    }
    case "level": {
      const el = h("select", common, h("option", { value: "auto" }, "automatic"),
        [1, 2, 3, 4, 5, 6].map((n) => h("option", { value: n }, n === 1 ? "1 (chapters)" : n === 2 ? "2 (sections)" : n)));
      return {
        el,
        read: () => (el.value === "auto" ? "auto" : Number(el.value)),
        write: (v) => {
          if (![...el.options].some((o) => o.value === String(v))) el.append(h("option", { value: v }, v));
          el.value = v;
        },
      };
    }
    case "pages": {
      const from = num({ ...common, min: 1, step: 1, placeholder: "first", "aria-label": "First page" });
      const to = num({ min: 1, step: 1, placeholder: "last", "aria-label": "Last page" });
      return {
        el: h("span", { class: "page-range" }, from, "to", to),
        read: () => {
          const [a, b] = [number(from, true, false), number(to, true, false)];
          if (a === null && b === null) return null;
          if (a === null || b === null) throw new Error("Enter both pages, or leave both empty");
          if (a > b) throw new Error("The first page is after the last page");
          return [a, b];
        },
        write: (v) => ([from.value, to.value] = v ?? ["", ""]),
      };
    }
    case "list": {
      const el = h("textarea", { ...common, rows: 2 });
      return { el, read: () => splitList(el.value), write: (v) => (el.value = v.join(", ")) };
    }
    case "map": {
      const el = h("textarea", { ...common, rows: 3, placeholder: "Concept: other name, another name" });
      return {
        el,
        read: () => {
          const out = {};
          for (const line of el.value.split("\n").filter((l) => l.trim())) {
            const at = line.indexOf(":");
            const names = at > 0 ? splitList(line.slice(at + 1)) : [];
            if (!names.length || !line.slice(0, at).trim()) throw new Error(`Write “${line.trim()}” as concept: other name`);
            out[line.slice(0, at).trim()] = names;
          }
          return out;
        },
        write: (v) => (el.value = Object.entries(v).map(([k, names]) => `${k}: ${names.join(", ")}`).join("\n")),
      };
    }
    default: {
      const el = h("input", { ...common, type: "text", spellcheck: "false", autocomplete: "off" });
      return { el, read: () => el.value.trim() || null, write: (v) => (el.value = v ?? "") };
    }
  }
}

/**
 * A labelled group of fields. `values` are the starting values; `onchange` runs after each edit.
 * `get(path)` reads a field, or undefined when it isn't in the form; `errors()` counts invalid ones.
 */
export function createForm(prefix, onchange = () => {}) {
  const rows = new Map();

  function add(field, { value, defaultValue }) {
    const id = `${prefix}-${field.path.replaceAll(".", "-")}`;
    const ctl = control(field, id, `${id}-help`);
    const help = h("p", { class: "help", id: `${id}-help` });
    const reset = defaultValue === undefined ? null
      : h("button", { type: "button", class: "link", onclick: () => { ctl.write(defaultValue); edited(); } }, "Use default");
    const el = h("div", { class: `field field-${field.type}` }, h("label", { for: id }, field.label),
      h("div", { class: "control" }, ctl.el, reset), help);
    const row = { field, ctl, el, error: null };

    const refresh = () => {
      let v;
      try { v = ctl.read(); row.error = null; } catch (e) { row.error = e.message; }
      help.textContent = row.error ?? field.help ?? "";
      el.classList.toggle("invalid", !!row.error);
      if (reset) reset.hidden = !row.error && same(v, defaultValue);
      if (field.provider) ctl.el.placeholder = field.defaults[get(field.provider)] ?? "";
    };
    const edited = () => {
      for (const other of rows.values()) { // a model name only fits the provider it was typed for
        if (other.field.provider === field.path) other.ctl.write(null);
      }
      for (const r of rows.values()) r.refresh();
      onchange();
    };
    el.addEventListener("input", (e) => e.target !== reset && edited());
    row.refresh = refresh;
    ctl.write(value);
    rows.set(field.path, row);
    refresh();
    return el;
  }

  function get(path) {
    const row = rows.get(path);
    if (!row) return undefined;
    try { return row.ctl.read(); } catch { return undefined; }
  }

  return {
    add,
    get,
    errors: () => [...rows.values()].filter((r) => r.error).length,
    write(values) {
      for (const [path, row] of rows) if (path in values) row.ctl.write(values[path]);
      for (const row of rows.values()) row.refresh();
    },
    /** Fields that differ from `base`. */
    changes: (base) => Object.fromEntries([...rows.keys()].map((p) => [p, get(p)]).filter(([p, v]) => v !== undefined && !same(v, base[p]))),
  };
}
