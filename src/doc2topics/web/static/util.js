// Small helpers shared by all pages.

/** h("a", {href, onclick, class}, ...children). Strings become text nodes, never HTML. */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "style") Object.entries(v).forEach(([p, x]) => el.style.setProperty(p, x));
    else if (["value", "checked", "disabled", "textContent"].includes(k)) el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...children.flat(Infinity).filter((c) => c != null && c !== false));
  return el;
}

export async function api(path, { method = "GET", json, form } = {}) {
  let res;
  try {
    res = await fetch(`/api${path}`, {
      method,
      headers: json !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: json !== undefined ? JSON.stringify(json) : form,
    });
  } catch {
    throw new Error("Can't reach the app. Check that `doc2topics serve` is still running.");
  }
  if (res.status === 204) return null;
  if (res.ok && res.headers.get("content-type")?.startsWith("text/plain")) return res.text();
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : detail?.[0]?.msg ?? `The app returned an error (${res.status})`);
  }
  return body;
}

export const docPath = (name) => `/documents/${encodeURIComponent(name)}`;
export const num = (n) => n.toLocaleString("en");
export const plural = (n, word) => `${num(n)} ${word}${n === 1 ? "" : "s"}`;
export const pages = (p) => (!p ? "" : p[0] === p[1] ? `p. ${p[0]}` : `pp. ${p[0]}–${p[1]}`);
export const date = (iso) =>
  iso ? new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "";
export const fileSize = (bytes) => (bytes < 1e5 ? `${Math.max(1, Math.round(bytes / 1e3))} KB` : `${(bytes / 1e6).toFixed(1)} MB`);
export const duration = (s) => (s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`);

let toastTimer;
export function toast(text, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = text;
  el.className = isError ? "show error" : "show";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.className = ""), isError ? 9000 : 3500);
}

/** Modal built on <dialog>; resolves with whatever `close` was called with (undefined on Escape). */
export function openDialog(title, build) {
  return new Promise((resolve) => {
    let result;
    const close = (value) => { result = value; dialog.close(); };
    const dialog = h("dialog", { "aria-labelledby": "dialog-title" }, h("h2", { id: "dialog-title" }, title));
    dialog.append(...[build(close)].flat());
    dialog.addEventListener("close", () => { dialog.remove(); resolve(result); });
    document.body.append(dialog);
    dialog.showModal();
  });
}
