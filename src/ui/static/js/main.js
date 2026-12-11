import { api, ApiError, fill, get, h, run, shared, whenSignedOut } from "./core.js";
import { stopCamera } from "./parts.js";
import weighing from "./pages/weighing.js";
import transactions from "./pages/transactions.js";
import vehicles from "./pages/vehicles.js";
import compare from "./pages/compare.js";
import number from "./pages/number.js";
import photos from "./pages/photos.js";
import test from "./pages/test.js";

const PAGES = [
  ["weighing", "Weighing", weighing], ["transactions", "Transactions", transactions], ["vehicles", "Vehicle master", vehicles], null,
  ["compare", "Image comparison", compare], ["number", "Number recognition", number], ["photos", "Photos", photos], null,
  ["test", "7-day test", test],
];
const CLIENT = document.querySelector("meta[name=client]").content;
const app = document.getElementById("app");
let main, nav, foot, visit = 0;

/** The page before the application: sign in, or make an account. */
function signIn(message = "", joining = false) {
  stopCamera();
  main = null;
  document.title = `${joining ? "Create account" : "Sign in"} | Vehicle Recognition`;
  const field = (label, props, hint) => {
    const input = h("input", { required: true, ...props });
    return [input, h("label", { class: "field" }, label, input, hint && h("small", {}, hint))];
  };
  const [name, nameRow] = field("Your name", { autocomplete: "name", maxlength: 40 }, "Shown on the records you change.");
  const [user, userRow] = field("Username", { autocomplete: "username", maxlength: 30, autocapitalize: "none", spellcheck: "false", value: localStorage.getItem("username") || "",
    ...(joining && { value: "", minlength: 3, pattern: "[A-Za-z0-9][A-Za-z0-9._\\-]{2,29}", title: "3 to 30 letters, numbers, dots or dashes, with no spaces" }) });
  const [pass, passRow] = field("Password", { type: "password", autocomplete: joining ? "new-password" : "current-password", maxlength: 200, minlength: joining ? 8 : null }, joining && "At least 8 characters.");
  const [again, againRow] = field("Password again", { type: "password", autocomplete: "new-password", maxlength: 200 });
  const go = h("button", { class: "btn main big", type: "submit" }, joining ? "Create account" : "Sign in");
  const error = h("p", { class: "error", role: "alert" }, message);
  const form = h("form", { onsubmit: async (e) => {
    e.preventDefault();
    if (go.disabled) return;
    if (joining && pass.value !== again.value) { error.textContent = "The two passwords are not the same."; return again.select(); }
    go.disabled = true;
    error.textContent = "";
    try {
      const body = { username: user.value, password: pass.value };
      await (joining ? api("POST", "/sign-up", { ...body, name: name.value }) : api("POST", "/sign-in", body));
      localStorage.setItem("username", user.value.trim());
      await start();
    } catch (x) { error.textContent = x.message; (joining ? user : pass).select(); }
    go.disabled = false;
  } }, h("div", { class: "stack tight" }, h("h1", {}, joining ? "Create account" : "Vehicle Recognition"), h("p", { class: "muted" }, [joining && "Vehicle Recognition", CLIENT].filter(Boolean).join(", "))),
    joining && nameRow, userRow, passRow, joining && againRow, error, go,
    h("p", { class: "switch" }, joining ? "Already have an account? " : "New user? ",
      h("button", { class: "link", type: "button", onclick: () => signIn("", !joining) }, joining ? "Sign in" : "Sign up")));
  fill(app, h("div", { class: "signin" }, form));
  (joining ? name : user.value ? pass : user).focus();
}

async function start() {
  shared.summary = await get("/summary");
  nav = h("nav", { "aria-label": "Screens" });
  foot = h("div", { class: "foot" });
  main = h("main", { id: "main", tabindex: "-1", style: { outline: "none" } });
  fill(app, [shared.summary.demo && h("div", { class: "banner" }, "Demonstration data. Nothing here is from the real 7-day test."),
    h("div", { class: "frame" }, h("div", { class: "side" }, h("div", { class: "brand" }, h("b", {}, "Vehicle Recognition"), h("span", {}, CLIENT)), nav, foot), main)]);
  drawSide();
  show();
}

function drawSide() {
  const s = shared.summary, here = location.hash.slice(2).split("?")[0] || "weighing";
  const counts = { weighing: s.open, photos: s.unchecked_photos };
  const hints = { weighing: "waiting for the second weight", photos: "not checked yet" };
  fill(nav, PAGES.map((p) => (p ? h("a", { href: `#/${p[0]}`, "aria-current": p[0] === here ? "page" : null }, p[1],
    counts[p[0]] > 0 && h("span", { class: "count num", title: `${counts[p[0]]} ${hints[p[0]]}` }, counts[p[0]])) : h("hr", {}))));
  const states = { ready: "Ready", loading: "Starting", failed: "Not working" };
  const d = s.day, text = d === null ? "Set the first day" : d === 0 ? "Test not started" : d > s.days ? "Test finished" : `Day ${d} of ${s.days}`;
  fill(foot, [h("a", { class: "days", href: "#/test" }, h("span", {}, text), h("span", { class: "days" }, Array.from({ length: s.days }, (_, i) => h("i", { class: i < (d || 0) ? "on" : "" })))),
    h("span", { class: `state ${s.state}` }, states[s.state] || s.state),
    h("span", {}, s.operator, " ", h("button", { type: "button", onclick: () => run(null, async () => { await api("POST", "/sign-out"); signIn(); }) }, "Sign out"))]);
}

async function show() {
  if (!main) return;
  stopCamera();
  document.querySelectorAll("dialog").forEach((d) => d.close());
  const [name, query] = location.hash.slice(2).split("?");
  const page = PAGES.find((p) => p?.[0] === name) || PAGES[0];
  const mine = ++visit;
  shared.alive = () => mine === visit && main;
  document.title = `${page[1]} | Vehicle Recognition`;
  drawSide();
  try {
    const el = await page[2](Object.fromEntries(new URLSearchParams(query || "")));
    if (mine === visit && main) { fill(main, el); window.scrollTo(0, 0); }
  } catch (e) {
    if (!(e instanceof ApiError)) console.error(e);
    if (mine === visit && main) fill(main, h("div", { class: "panel empty" }, h("p", {}, e.message), h("button", { class: "btn", type: "button", onclick: show }, "Try again")));
  }
}

shared.refresh = async () => {
  if (!main) return;
  try { shared.summary = await get("/summary"); drawSide(); } catch { /* the next screen will say what is wrong */ }
};
window.addEventListener("hashchange", () => { show(); shared.refresh(); });
setInterval(() => { if (!document.hidden) shared.refresh(); }, 30000);
whenSignedOut(() => main && signIn("You were signed out. Sign in again."));
start().catch(() => signIn());
