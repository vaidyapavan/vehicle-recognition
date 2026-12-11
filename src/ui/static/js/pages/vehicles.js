// Client requirement 2: vehicle master.
import { api, capital, confirm, dialog, fill, get, h, plural, run, shared, toast, when } from "../core.js";
import { KINDS, latest, pager, plate, searchBox, segments } from "../parts.js";

/** Add a vehicle, or change one. */
export function vehicleForm(vehicle, onsaved) {
  const v = vehicle || {}, d = dialog(vehicle ? "Vehicle" : "Add a vehicle");
  const input = (name, props = {}) => h("input", { value: v[name] || "", maxlength: 120, autocomplete: "off", ...props });
  const f = { number: input("number", { class: "number", maxlength: 16, required: true, placeholder: "MH12AB1234" }), owner: input("owner"), transporter: input("transporter"),
    phone: input("phone", { type: "tel", maxlength: 20 }), colour: input("colour", { maxlength: 40 }), kind: h("select", {}, KINDS.map((k) => h("option", { value: k }, capital(k)))), notes: h("textarea", { maxlength: 2000 }) };
  f.kind.value = v.kind || "truck";
  f.notes.value = v.notes || "";
  const save = h("button", { class: "btn main", type: "submit", form: "vehicle" }, vehicle?.id ? "Save changes" : "Add vehicle");
  const form = h("form", { class: "form", id: "vehicle", onsubmit: (e) => { e.preventDefault(); run(save, async () => {
    const body = Object.fromEntries(Object.entries(f).map(([k, el]) => [k, el.value]));
    const saved = v.id ? await api("PUT", `/vehicles/${v.id}`, { ...body, version: v.version }) : await api("POST", "/vehicles", body);
    d.close();
    toast(v.id ? "Changes saved" : `${saved.number} added`);
    onsaved?.(saved);
  }); } },
    h("label", { class: "field" }, "Vehicle number", f.number), h("label", { class: "field" }, "Type", f.kind), h("label", { class: "field" }, "Owner", f.owner), h("label", { class: "field" }, "Transporter", f.transporter),
    h("label", { class: "field" }, "Phone", f.phone), h("label", { class: "field" }, "Colour", f.colour), h("label", { class: "field full" }, "Notes", f.notes));
  fill(d.body, [form, v.visits > 0 && h("a", { href: `#/transactions?vehicle=${v.id}` }, `See its ${plural(v.visits, "transaction")}`)]);
  const del = h("button", { class: "btn danger", type: "button", onclick: async () => {
    if (!(await confirm(`Delete ${v.number}?`, "It is removed from the vehicle master for good.", "Delete vehicle"))) return;
    run(del, async () => { await api("DELETE", `/vehicles/${v.id}`); d.close(); toast(`${v.number} deleted`); onsaved?.(null); });
  } }, "Delete");
  fill(d.foot, [v.id && h("div", { class: "left" }, del), save]);
  if (!v.number) f.number.focus();
}

export default async function vehicles() {
  const box = h("section", { class: "panel" }), only = latest(), f = { q: "", kind: "", page: 1 };
  async function load() {
    const data = await only(get("/vehicles", f));
    if (!shared.alive()) return;
    fill(box, data.items.length ? [h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, ["Number", "Type", "Owner", "Transporter", "Phone"].map((t) => h("th", {}, t)), h("th", { class: "right" }, "Visits"), h("th", {}, "Last visit"))),
      h("tbody", {}, data.items.map((v) => h("tr", { class: "click", onclick: () => vehicleForm(v, load) }, h("td", {}, h("button", { class: "link", type: "button", "aria-label": `Open ${v.number}` }, plate(v.number))), h("td", {}, capital(v.kind)), h("td", {}, v.owner), h("td", {}, v.transporter), h("td", { class: "num" }, v.phone),
        h("td", { class: "right num" }, v.visits || ""), h("td", {}, when(v.last_visit))))))), pager(data, (p) => { f.page = p; run(null, load); })]
      : h("div", { class: "empty" }, h("p", {}, f.q || f.kind ? "No vehicle matches." : "The vehicle master is empty."), !f.q && h("button", { class: "btn", type: "button", onclick: add }, "Add a vehicle")));
  }
  const add = () => vehicleForm(null, load);
  const reload = () => { f.page = 1; run(null, load); };
  await load();
  return h("div", { class: "page" }, h("header", {}, h("h1", {}, "Vehicle master"), h("button", { class: "btn main", type: "button", onclick: add }, "Add a vehicle")),
    h("div", { class: "row" }, segments([["", "All"], ...KINDS.map((k) => [k, capital(k)])], "", (v) => { f.kind = v; reload(); }, { label: "Type" }), searchBox("Find a number, owner or transporter", (v) => { f.q = v; reload(); })), box);
}
