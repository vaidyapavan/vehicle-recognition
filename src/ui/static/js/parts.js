// Pieces used on several screens.
import { api, ApiError, capital, fill, h, percent, run, shared, toast, when } from "./core.js";

export const KINDS = ["truck", "bus", "car", "motorcycle", "tractor", "other"];
export const CONDITIONS = {
  light: ["Light and weather", ["day", "evening", "night", "harsh sun", "rain", "fog or dust"]],
  angle: ["Camera angle", ["straight", "angled", "steep"]],
  movement: ["Vehicle movement", ["stopped", "slow", "fast"]],
};
const PROBLEMS = {
  blocked: "The picture is blank. Something may be covering the camera.",
  too_dark: "The photo is very dark. Switch on a light and take it again.",
  no_vehicle: "No vehicle was found. Make sure the whole vehicle is in the photo.",
  no_plate: "No number plate was found. Move closer, or type the number.",
  bad_number: "The number read is not a valid Indian number. Check it against the plate.",
};
export const VERDICTS = { SAME: "Same vehicle", DIFFERENT: "Different vehicles", REVIEW: "Check needed" };

export const src = (image, thumb) => `/api/images/${typeof image === "object" ? image.id : image}/file${thumb ? "?thumb=true" : ""}`;

/** MH12AB1234 as MH 12 AB 1234. */
export function spaced(n) {
  const m = /^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{4})$/.exec(n) || /^(\d{2})(BH)(\d{4})([A-Z]{1,2})$/.exec(n);
  return m ? m.slice(1).filter(Boolean).join(" ") : n;
}

/** A number drawn as a commercial number plate. Dashed if the system is not sure of it. */
export function plate(number, { size = "", unsure = false } = {}) {
  if (!number) return h("span", { class: `plate none ${size}` }, h("span", {}, "No number read"));
  return h("span", { class: `plate ${size}${unsure ? " unsure" : ""}` }, h("span", {}, spaced(number)));
}
export const readPlate = (image, size = "") => {
  const r = image.recognition;
  return plate(r?.number, { size, unsure: r && !r.trusted });
};

/** A photo, with the plate and vehicle marked. */
export function photo(image, { marks = true, maxHeight = 460 } = {}) {
  const r = image.recognition, w = image.width, t = image.height;
  const at = ([a, b, c, d]) => ({ left: `${(100 * a) / w}%`, top: `${(100 * b) / t}%`, width: `${(100 * (c - a)) / w}%`, height: `${(100 * (d - b)) / t}%` });
  return h("div", { class: "photo", style: { aspectRatio: `${w} / ${t}`, maxWidth: `${Math.round((maxHeight * w) / t)}px` } },
    h("img", { src: src(image), alt: r?.number ? `Vehicle ${r.number}` : "Vehicle photo" }),
    marks && r?.vehicle_box && h("div", { class: "mark car", style: at(r.vehicle_box) }),
    marks && r?.plate_box && h("div", { class: "mark", style: at(r.plate_box) }));
}

export const thumb = (id, mini) => h("img", { class: "thumb" + (mini ? " mini" : ""), src: src(id, true), alt: "", loading: "lazy" });
export const problems = (image) => (image.recognition?.problems || []).map((p) => h("p", { class: "error" }, PROBLEMS[p] || p));

/** A row of buttons of which one is chosen. */
export function segments(options, value, onpick, { clear = false, label = "" } = {}) {
  const el = h("div", { class: "seg", role: "group", "aria-label": label });
  const draw = () => fill(el, options.map(([v, text]) => h("button", { type: "button", "aria-pressed": String(v === value), onclick: () => {
    value = clear && v === value ? "" : v; draw(); onpick(value);
  } }, text)));
  draw();
  return el;
}

export function conditionPicker(image, onsaved) {
  const now = { light: "", angle: "", movement: "", ...image.conditions };
  return h("div", { class: "three" }, Object.entries(CONDITIONS).map(([k, [label, names]]) => {
    const pick = h("select", { onchange: () => { now[k] = pick.value; run(null, async () => onsaved?.(await api("PUT", `/images/${image.id}/conditions`, now))); } },
      h("option", { value: "" }, "Not set"), names.map((n) => h("option", { value: n }, capital(n))));
    pick.value = now[k];
    return h("label", { class: "field" }, label, pick);
  }));
}

function meter(label, value) {
  return h("div", { class: "meter" }, h("span", {}, `${label}: ${value === null ? "not available" : percent(value, 0)}`),
    value !== null && h("div", {}, h("i", { style: { width: `${100 * value}%` } })));
}

/** The result of a comparison. */
export function verdict(match) {
  return h("div", { class: `verdict ${match.decision}`, role: "status" },
    h("div", {}, h("strong", {}, VERDICTS[match.decision]), h("p", {}, match.reason),
      match.warning && h("p", { class: "warn" }, match.warning), match.fraud_alert && h("p", { class: "warn" }, "Do not weigh this vehicle until someone has checked it.")),
    h("div", { class: "stack tight" }, meter("Numbers alike", match.plate_similarity), meter("Vehicles look alike", match.visual_similarity)));
}
export const verdictTag = (d) => h("span", { class: `tag ${d}` }, VERDICTS[d]);

export function pairView(first, second, labels = ["First weight", "Second weight"], maxHeight = 320) {
  return h("div", { class: "pair" }, [[first, labels[0]], [second, labels[1]]].map(([im, label]) =>
    h("figure", {}, photo(im, { maxHeight }), h("figcaption", {}, h("span", {}, h("b", {}, label), " ", h("span", { class: "muted small" }, when(im.created_at))), readPlate(im)))));
}

/** Yes or no: is it really the same vehicle? */
export function sameButtons(value, onpick) {
  const el = h("div", { class: "row" });
  const draw = () => fill(el, [["yes", true, "Same vehicle"], ["no", false, "Different vehicles"]].map(([c, v, text]) =>
    h("button", { type: "button", class: `btn ${c}`, "aria-pressed": String(value === v), onclick: () => { value = v; draw(); onpick(v); } }, text)));
  draw();
  return el;
}

// ---- taking a photo

const cams = { stream: null, timer: null };
export function stopCamera() {
  cams.stream?.getTracks().forEach((t) => t.stop());
  clearTimeout(cams.timer);
  cams.stream = cams.timer = null;
}

/**
 * Where a photo comes from: a weighbridge camera, this computer's camera, or a file.
 * `onphoto` gets the stored photo with everything the system saw in it.
 */
export function taker(onphoto, { small = false, multiple = false, text = "Or drop a photo here." } = {}) {
  const box = h("div", {});
  const send = async (blob, name, source) => {
    const f = new FormData();
    f.append("source", source);
    f.append("file", blob, name);
    return api("POST", "/anpr/recognize", f);
  };
  const working = (label) => { stopCamera(); fill(box, h("div", { class: "busy", role: "status" }, h("div", { class: "spin" }), label)); };
  const guard = async (label, fn) => {
    working(label);
    try { await fn(); }
    catch (e) { if (!(e instanceof ApiError)) console.error(e); toast(e.message, true); start(); }
  };
  const files = (list) => {
    const pics = [...list].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp)$/i.test(f.name));
    if (!pics.length) return toast("Choose a JPG, PNG or WebP photo.", true);
    if (!multiple || pics.length === 1) return guard("Reading the photo", async () => onphoto(await send(pics[0], pics[0].name, "upload"), reset));
    guard(`Reading ${pics.length} photos`, async () => {
      let bad = 0, last;
      for (const [i, f] of pics.entries()) {
        working(`Reading photo ${i + 1} of ${pics.length}`);
        try { last = await send(f, f.name, "upload"); } catch (e) { if (e.status === 401) throw e; bad++; }
      }
      if (bad) toast(`${bad} of ${pics.length} photos could not be read.`, true);
      if (last) onphoto(last, reset, pics.length - bad); else reset();
    });
  };
  const input = h("input", { type: "file", accept: "image/jpeg,image/png,image/webp", multiple, hidden: true, onchange: (e) => files(e.target.files) });

  async function webcam() {
    try {
      cams.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: "environment" } });
    } catch { return toast("This computer's camera could not be opened. Check that the browser is allowed to use it.", true); }
    const video = h("video", { autoplay: true, playsinline: true, srcObject: cams.stream });
    video.muted = true;
    fill(box, h("div", { class: "live" }, video, h("div", { class: "row" },
      h("button", { class: "btn main big", type: "button", onclick: () => {
        const c = h("canvas", {});
        [c.width, c.height] = [video.videoWidth, video.videoHeight];
        if (!c.width) return;
        c.getContext("2d").drawImage(video, 0, 0);
        c.toBlob((b) => guard("Reading the photo", async () => onphoto(await send(b, "camera.jpg", "webcam"), reset)), "image/jpeg", 0.95);
      } }, "Take photo"), h("button", { class: "btn", type: "button", onclick: () => { stopCamera(); start(); } }, "Cancel"))));
  }

  function camera(i, name) {
    const img = h("img", { alt: `Live view from ${name}` });
    const next = async () => {
      if (!img.isConnected) return;
      const r = await fetch(`/api/cameras/${i}/frame`).catch(() => null);
      if (!img.isConnected) return;
      if (!r?.ok) { toast((await r?.json().catch(() => null))?.message || "The camera is not answering.", true); return start(); }
      URL.revokeObjectURL(img.src);
      img.src = URL.createObjectURL(await r.blob());
      cams.timer = setTimeout(next, 400);
    };
    fill(box, h("div", { class: "live" }, img, h("div", { class: "row" },
      h("button", { class: "btn main big", type: "button", onclick: () => guard("Reading the photo", async () => onphoto(await api("POST", `/cameras/${i}/capture`), reset)) }, "Take photo"),
      h("button", { class: "btn", type: "button", onclick: () => { stopCamera(); start(); } }, "Cancel"))));
    setTimeout(next);
  }

  function start() {
    const named = shared.summary?.cameras || [];
    const web = shared.summary?.computer_camera && window.isSecureContext && navigator.mediaDevices;
    const zone = h("div", { class: "take" + (small ? " small" : ""),
      ondragover: (e) => { e.preventDefault(); zone.classList.add("over"); }, ondragleave: () => zone.classList.remove("over"),
      ondrop: (e) => { e.preventDefault(); files(e.dataTransfer.files); } },
      h("div", { class: "row", style: { justifyContent: "center" } },
        named.map((n, i) => h("button", { class: "btn main big", type: "button", onclick: () => camera(i, n) }, `${n} camera`)),
        web && h("button", { class: `btn big${named.length ? "" : " main"}`, type: "button", onclick: webcam }, "Use camera"),
        h("button", { class: `btn big${named.length || web ? "" : " main"}`, type: "button", onclick: () => input.click() }, multiple ? "Choose photos" : "Choose a photo")),
      h("p", {}, text), input);
    fill(box, zone);
  }
  function reset() { stopCamera(); input.value = ""; start(); }
  start();
  return box;
}

// ---- checking what a photo really shows

/** Form for the actual number, vehicle type and conditions. */
export function checkForm(image, onsaved) {
  const r = image.recognition || {}, was = image.truth;
  const number = h("input", { class: "number", value: was ? was.number : r.number || "", maxlength: 16, autocomplete: "off", spellcheck: "false", placeholder: "MH12AB1234" });
  const kind = h("select", {}, [["", "Not checked"], ...KINDS.map((k) => [k, capital(k)]), ["none", "No vehicle in the photo"]].map(([v, t]) => h("option", { value: v }, t)));
  kind.value = was ? was.kind : ["truck", "bus", "car", "motorcycle"].includes(r.vehicle_kind) ? r.vehicle_kind : "";
  const unread = h("input", { type: "checkbox", checked: was ? !was.readable : false, onchange: () => { number.disabled = unread.checked; } });
  number.disabled = unread.checked;
  const save = h("button", { class: "btn main", type: "submit" }, was ? "Save changes" : "Save as checked");
  return h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); run(save, async () => {
    const saved = await api("POST", "/ground-truth/image", { image_id: image.id, number: unread.checked ? "" : number.value, readable: !unread.checked, kind: kind.value });
    toast("Saved");
    shared.refresh();
    onsaved?.(saved);
  }); } },
    h("label", { class: "field" }, "Actual number on the vehicle", number, h("small", {}, "Compare it with the plate in the photo, and correct it if the system is wrong.")),
    h("label", { class: "tick" }, unread, "Nobody could read this number from the photo"),
    h("label", { class: "field" }, "Actual vehicle type", kind),
    conditionPicker(image, (im) => { image.conditions = im.conditions; }), h("div", {}, save));
}

/** Whether the number was right, once checked. */
export function checkedTag(image) {
  if (!image.truth) return h("span", { class: "tag" }, "Not checked");
  if (!image.truth.readable) return h("span", { class: "tag" }, "Not readable");
  return image.truth.number === image.recognition?.number ? h("span", { class: "tag good" }, "Read correctly") : h("span", { class: "tag bad" }, "Misread");
}

export function readingFacts(image) {
  const r = image.recognition;
  if (!r) return h("p", { class: "muted" }, "This photo has not been read.");
  const yes = (ok, a, b) => h("span", { class: `tag ${ok ? "good" : "warn"}` }, ok ? a : b);
  return h("dl", { class: "kv" },
    h("dt", {}, "Valid number"), h("dd", {}, r.number ? yes(r.valid, "Yes", "No, check it") : "–"),
    h("dt", {}, "Confidence"), h("dd", { class: "row" }, r.number ? [percent(r.confidence, 0), yes(r.trusted, "High", "Low, check it")] : "–"),
    h("dt", {}, "Vehicle"), h("dd", {}, r.vehicle_kind ? `${capital(r.vehicle_kind)}, ${percent(r.vehicle_confidence, 0)} sure` : "Not found"),
    image.vehicle !== undefined && r.number && [h("dt", {}, "Vehicle master"), h("dd", {}, image.vehicle ? `Registered${image.vehicle.owner ? " to " + image.vehicle.owner : ""}` : "Not registered")],
    h("dt", {}, "Time taken"), h("dd", {}, `${(r.ms / 1000).toFixed(2)} s`));
}

// ---- lists

export function pager(data, go) {
  if (data.pages < 2) return null;
  return h("div", { class: "pager" },
    h("button", { class: "btn sm", type: "button", disabled: data.page <= 1, onclick: () => go(data.page - 1) }, "Previous"),
    h("span", { class: "num" }, `Page ${data.page} of ${data.pages}`),
    h("button", { class: "btn sm", type: "button", disabled: data.page >= data.pages, onclick: () => go(data.page + 1) }, "Next"));
}

/** Search as the operator types, ignoring answers that arrive late. */
export function searchBox(placeholder, onsearch) {
  let timer;
  return h("input", { type: "search", class: "grow", placeholder, "aria-label": placeholder, oninput: (e) => { clearTimeout(timer); timer = setTimeout(() => onsearch(e.target.value), 250); } });
}
export function latest() {
  let n = 0;
  return async (promise) => { const mine = ++n, v = await promise; if (mine !== n) throw new ApiError(-1, { message: "" }); return v; };
}
