// Client requirement 2: transactions, with their photos and comparison.
import { api, confirm, dialog, fill, get, h, kg, run, shared, toast, when } from "../core.js";
import { latest, pager, pairView, photo, plate, searchBox, segments, verdict } from "../parts.js";
import { vehicleForm } from "./vehicles.js";

const STATUS = { OPEN: ["warn", "Waiting"], COMPLETED: ["good", "Completed"], CANCELLED: ["", "Cancelled"] };
const statusTag = (s) => h("span", { class: `tag ${STATUS[s][0]}` }, STATUS[s][1]);

export default async function transactions(query) {
  const box = h("section", { class: "panel" }), only = latest(), f = { q: "", status: "", day: "", vehicle: query.vehicle || "", page: 1 };

  async function load() {
    const data = await only(get("/transactions", f));
    if (!shared.alive()) return;
    fill(box, data.items.length ? [h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Ticket"), h("th", {}, "Vehicle"), h("th", {}, "Material"), ["First, kg", "Second, kg", "Net, kg"].map((t) => h("th", { class: "right" }, t)), h("th", {}, "Status"), h("th", {}, "Started"))),
      h("tbody", {}, data.items.map((t) => h("tr", { class: "click", onclick: () => run(null, () => open(t.id)) }, h("td", { class: "num" }, h("button", { class: "link", type: "button", "aria-label": `Open transaction ${t.id}` }, t.id)), h("td", {}, plate(t.number)), h("td", {}, t.material),
        h("td", { class: "right num" }, kg(t.first_weight)), h("td", { class: "right num" }, kg(t.second_weight)), h("td", { class: "right num" }, h("b", {}, kg(t.net_weight))), h("td", {}, statusTag(t.status)), h("td", {}, when(t.created_at))))))),
      pager(data, (p) => { f.page = p; run(null, load); })] : h("div", { class: "empty" }, h("p", {}, f.q || f.status || f.day || f.vehicle ? "No transactions match." : "No transactions yet."), h("a", { class: "btn", href: "#/weighing" }, "Start a weighing")));
  }
  const reload = () => { f.page = 1; run(null, load); };

  async function open(id) {
    const t = await get(`/transactions/${id}`), d = dialog(`Transaction ${t.id}`, true);
    const at = (stage) => t.images.findLast((i) => i.stage === stage), first = at("FIRST"), second = at("SECOND"), match = t.matches.findLast((m) => second && [m.first_image_id, m.second_image_id].includes(second.id));
    const input = (name, props = {}) => h("input", { value: t[name] ?? "", autocomplete: "off", ...props });
    const e = { number: input("number", { class: "number", maxlength: 16, required: true }), material: input("material", { maxlength: 80 }), first_weight: input("first_weight", { class: "weight", inputmode: "decimal" }), second_weight: input("second_weight", { class: "weight", inputmode: "decimal" }), notes: h("textarea", { maxlength: 2000 }) };
    e.notes.value = t.notes;
    const weight = (el) => el.value.replace(/[, ]/g, "") || null;
    const send = (cancelled) => api("PUT", `/transactions/${t.id}`, { number: e.number.value, material: e.material.value, notes: e.notes.value, first_weight: weight(e.first_weight), second_weight: weight(e.second_weight), cancelled, version: t.version });
    const after = (text) => { d.close(); toast(text); load(); shared.refresh(); };
    const off = t.status === "CANCELLED";
    const save = h("button", { class: "btn main", type: "submit", form: "transaction" }, "Save changes");
    const cancel = h("button", { class: "btn danger", type: "button", onclick: () => run(cancel, async () => { await send(!off); after(off ? "Transaction restored" : "Transaction cancelled"); }) }, off ? "Restore" : "Cancel transaction");
    const del = h("button", { class: "btn danger", type: "button", onclick: async () => {
      if (!(await confirm(`Delete transaction ${t.id}?`, "It is removed for good. Its photos are kept.", "Delete transaction"))) return;
      run(del, async () => { await api("DELETE", `/transactions/${t.id}`); after("Transaction deleted"); });
    } }, "Delete");
    fill(d.body, [h("div", { class: "row between" }, h("div", { class: "row" }, plate(t.number, { size: "lg" }), statusTag(t.status)), t.vehicle ? h("span", { class: "muted" }, [t.vehicle.owner, t.vehicle.transporter].filter(Boolean).join(", ") || "In the vehicle master") : h("button", { class: "btn sm", type: "button", onclick: () => vehicleForm({ number: t.number }, () => after("Vehicle added")) }, "Add to the vehicle master")),
      t.net_weight !== null && h("div", { class: "lcd" }, h("div", {}, h("span", {}, "First"), h("b", {}, kg(t.first_weight))), h("div", {}, h("span", {}, "Second"), h("b", {}, kg(t.second_weight))), h("div", { class: "net" }, h("span", {}, "Net, kg"), h("b", {}, kg(t.net_weight)))),
      match && verdict(match), first && second ? pairView(first, second) : first ? photo(first, { maxHeight: 320 }) : h("p", { class: "muted" }, "No photos."),
      h("form", { class: "form", id: "transaction", onsubmit: (x) => { x.preventDefault(); run(save, async () => { await send(off); after("Changes saved"); }); } },
        h("label", { class: "field" }, "Vehicle number", e.number), h("label", { class: "field" }, "Material", e.material),
        h("label", { class: "field" }, "First weight", h("span", { class: "unit" }, e.first_weight), h("small", {}, when(t.first_at))), h("label", { class: "field" }, "Second weight", h("span", { class: "unit" }, e.second_weight), h("small", {}, when(t.second_at))),
        h("label", { class: "field full" }, "Notes", e.notes)), h("p", { class: "small muted" }, `Started by ${t.operator}, ${when(t.created_at)}`)]);
    fill(d.foot, [h("div", { class: "left" }, cancel, off && del), save]);
  }

  const shown = segments([["", "All"], ["OPEN", "Waiting"], ["COMPLETED", "Completed"], ["CANCELLED", "Cancelled"]], "", (v) => { f.status = v; reload(); }, { label: "Status" });
  const date = h("input", { type: "date", "aria-label": "Day", style: { width: "auto" }, onchange: () => { f.day = date.value; reload(); } });
  await load();
  if (query.open) setTimeout(() => run(null, () => open(+query.open)));
  return h("div", { class: "page" }, h("header", {}, h("h1", {}, "Transactions"), h("a", { class: "btn main", href: "#/weighing" }, "Start a weighing")),
    h("div", { class: "row" }, shown, date, searchBox("Find a number, material or ticket", (v) => { f.q = v; reload(); })), box);
}
