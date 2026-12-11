// Small helpers: building the page, talking to the server, messages and dialogs.

/** Make an element. Text is always inserted as text, so a record can never run as code. */
export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else if (k === "value" || k === "checked" || k === "disabled" || k === "srcObject") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  fill(el, kids, false);
  return el;
}

/** Replace what is inside an element. */
export function fill(el, kids, clear = true) {
  if (clear) el.replaceChildren();
  for (const kid of [kids].flat(9)) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
  return el;
}

export class ApiError extends Error {
  constructor(status, body) {
    super(body.message || "Something went wrong.");
    Object.assign(this, { status, code: body.code || "", body });
  }
}

let onSignedOut = () => {};
export const whenSignedOut = (fn) => { onSignedOut = fn; };

export async function api(method, path, body) {
  const form = body instanceof FormData;
  let r;
  try {
    r = await fetch("/api" + path, {
      method,
      headers: body && !form ? { "Content-Type": "application/json" } : {},
      body: form ? body : body ? JSON.stringify(body) : method === "POST" || method === "PUT" ? "" : undefined,
    });
  } catch {
    throw new ApiError(0, { code: "OFFLINE", message: "The server is not answering. Check that the application is running." });
  }
  if (r.status === 204) return null;
  const data = (r.headers.get("content-type") || "").includes("json") ? await r.json() : {};
  if (!r.ok) {
    if (r.status === 401 && data.code === "SIGN_IN") onSignedOut();
    throw new ApiError(r.status, data);
  }
  return data;
}
export const get = (path, params) => {
  const q = new URLSearchParams(Object.entries(params || {}).filter(([, v]) => v !== "" && v !== null && v !== undefined));
  return api("GET", path + (q.size ? "?" + q : ""));
};

export function toast(text, bad = false) {
  const el = h("div", { class: "toast" + (bad ? " bad" : ""), role: bad ? "alert" : "status" }, text);
  document.getElementById("toasts").append(el);
  setTimeout(() => el.remove(), bad ? 8000 : 4000);
}

/** Run something from a button: no double clicks, and errors are shown. Returns undefined if it failed. */
export async function run(button, fn) {
  if (button) { if (button.disabled) return; button.disabled = true; }
  try { return await fn(); }
  catch (e) { if (!(e instanceof ApiError)) console.error(e); if (e.status !== -1) toast(e.message, true); }
  finally { if (button) button.disabled = false; }
}

export function dialog(title, wide = false) {
  const body = h("div", { class: "stack" }), foot = h("footer", {});
  const d = h("dialog", { class: wide ? "wide" : "", "aria-label": title },
    h("div", { tabindex: "-1", autofocus: true }, h("header", {}, h("h2", {}, title), h("button", { class: "btn sm", type: "button", onclick: () => d.close() }, "Close")), body, foot));
  d.addEventListener("close", () => d.remove());
  d.addEventListener("click", (e) => { if (e.target === d) d.close(); });
  document.body.append(d);
  d.showModal();
  return { el: d, body, foot, close: () => d.close(), onclose: (fn) => d.addEventListener("close", fn) };
}

/** Ask before doing something that cannot be undone. */
export function confirm(title, text, action) {
  return new Promise((done) => {
    const d = dialog(title);
    let yes = false;
    fill(d.body, h("p", {}, text));
    fill(d.foot, [h("button", { class: "btn", type: "button", onclick: d.close }, "Keep"),
      h("button", { class: "btn danger", type: "button", onclick: () => { yes = true; d.close(); } }, action)]);
    d.onclose(() => done(yes));
  });
}

// ---- showing values

const IST = "Asia/Kolkata";
export const when = (t) => (t ? new Date(t).toLocaleString("en-IN", { timeZone: IST, day: "numeric", month: "short", hour: "numeric", minute: "2-digit" }) : "");
export const day = (t) => new Date(t).toLocaleDateString("en-IN", { timeZone: IST, day: "numeric", month: "short" });
export const weekday = (t) => new Date(t).toLocaleDateString("en-IN", { timeZone: IST, weekday: "short" });
export const today = () => new Date().toLocaleDateString("en-CA", { timeZone: IST });
export const kg = (w) => (w === null || w === undefined || w === "" || Number.isNaN(+w) ? "" : (+w).toLocaleString("en-IN", { maximumFractionDigits: 1 }));
export const percent = (r, digits = 1) => (r === null || r === undefined ? "–" : (100 * r).toFixed(r === 1 || r === 0 ? 0 : digits) + "%");
export const plural = (n, one, many = one + "s") => `${n.toLocaleString("en-IN")} ${n === 1 ? one : many}`;
export const capital = (s) => (s ? s[0].toUpperCase() + s.slice(1) : "");

// ---- what every screen shares

export const shared = { summary: null, refresh: async () => {}, alive: () => true };
