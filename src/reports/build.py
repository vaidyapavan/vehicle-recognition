"""The client's reports, built from the database."""
from __future__ import annotations

import datetime as dt
import io

import cv2
import numpy as np
from sqlalchemy.orm import Session

from src.config import Settings
from src.db.models import Image
from src.reports import stats
from src.reports.document import Report, ReportError  # noqa: F401 - ReportError is for callers

NAMES = {"recognition": ("recognition-accuracy-report", "Image recognition accuracy report"), "comparison": ("comparison-results", "Image comparison results"),
         "number": ("number-accuracy-report", "Vehicle number recognition accuracy report"), "crud": ("crud-testing-report", "CRUD functionality testing report"),
         "final": ("final-7-day-report", "Final 7-day machine testing and evaluation report"), "daily": ("daily-report", "Daily testing and performance report")}
MIN_SAMPLE = 30     # fewer than this is too few to draw a conclusion from
TEAL, GREY = "#0b7573", "#b4c5c4"


# ---------------------------------------------------------------- words and numbers

def pct(r: float | None) -> str:
    return "not measured" if r is None else "100%" if r == 1 else "0%" if r == 0 else f"{100 * r:.1f}%"


def of(s: dict) -> str:
    return f"{s['right']:,} of {s['of']:,}"


def full(s: dict) -> str:
    """96 of 100 (96.0%)"""
    return f"{of(s)} ({pct(s['rate'])})" if s["of"] else "none checked"


def likely(s: dict) -> str:
    """How far the result could be from the true rate, given how many were checked."""
    if not s["range"]:
        return ""
    return f"With this many checked, the true rate is likely between {100 * s['range'][0]:.0f}% and {100 * s['range'][1]:.0f}%."


def seconds(ms: float | None) -> str:
    return "not measured" if ms is None else f"{ms / 1000:.2f} s"


def day_text(d: dt.date) -> str:
    return f"{d.day} {d:%B %Y}"


def count(n: int, one: str, many: str = "") -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"


# ---------------------------------------------------------------- charts

def _figure(height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": GREY, "text.color": "#122b2c",
                         "axes.labelcolor": "#4b6263", "xtick.color": "#4b6263", "ytick.color": "#122b2c"})
    fig, ax = plt.subplots(figsize=(7, height), dpi=180)
    ax.spines[["top", "right"]].set_visible(False)
    return plt, fig, ax


def _png(plt, fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return buf.getvalue()


def bar_chart(rows: list[tuple[str, dict]], title: str) -> bytes:
    """One bar for each condition."""
    plt, fig, ax = _figure(0.55 + 0.34 * len(rows))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [100 * s["rate"] for _, s in rows], 0.62, color=TEAL)
    for i, (_, s) in zip(y, rows):
        ax.text(101.5, i, f"{100 * s['rate']:.0f}%  ({of(s)})", va="center", fontsize=9)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    return _png(plt, fig)


def day_chart(days: list[tuple[str, float | None]], title: str, percent: bool) -> bytes:
    """One column for each day of the test."""
    plt, fig, ax = _figure(1.5)
    x = np.arange(len(days))
    v = [np.nan if r is None else 100 * r if percent else r for _, r in days]
    ax.bar(x, np.nan_to_num(v), 0.6, color=TEAL)
    top = 100 if percent else max([a for a in v if a == a] or [1]) or 1
    for i, a in zip(x, v):
        ax.text(i, (a if a == a else 0) + top * 0.02, "–" if a != a else f"{a:.0f}%" if percent else f"{a:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [n for n, _ in days])
    ax.set_ylim(0, top * 1.15)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    return _png(plt, fig)


def _picture(s: Session, store, key: int) -> bytes | None:
    """A photo, small enough for a report. The vehicle or the plate is what matters, so the surroundings are kept as they are."""
    row = s.get(Image, key)
    if row is None:
        return None
    try:
        im = store.load(row.path)
    except Exception:       # a missing file should not stop the report
        return None
    scale = 640 / max(im.shape[:2])
    if scale < 1:
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    side = 640
    h, w = im.shape[:2]         # the same shape for every photo, so that they line up
    canvas = np.full((480, side, 3), 238, np.uint8)
    k = min(side / w, 480 / h)
    small = cv2.resize(im, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    y, x = (480 - small.shape[0]) // 2, (side - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


# ---------------------------------------------------------------- sections

def _conditions(r: Report, rows: list[dict], what: str) -> None:
    if not rows:
        r.text("No photos have been tagged with their light, angle or movement yet, so there are no results for each condition.")
        return
    r.chart(bar_chart([(f"{x['name'].capitalize()}", x) for x in rows], what),
            f"{what}. " + "; ".join(f"{x['name']} {full(x)}" for x in rows))
    if any(x["of"] < MIN_SAMPLE for x in rows):
        r.text(f"Results from fewer than {MIN_SAMPLE} photos can change a lot as more are checked.")


def number_section(r: Report, s: Session, store, n: dict, pictures: int = 6) -> None:
    e = n["exact"]
    if not e["of"]:
        r.text(f"The system read {count(n['photos'], 'photo')}. None of the numbers has been checked against the vehicle yet.")
        return
    t = n["trusted"]
    r.text(f"The system read {full(e)} of the checked vehicle numbers without a single mistake.", likely(e))
    r.table(["Measure", "Result"], [
        ["Photos taken", f"{n['photos']:,}"], ["Photos with a valid Indian number read", f"{n['valid']:,}"],
        ["Numbers checked against the vehicle", f"{e['of']:,}"], ["Read exactly right", full(e)], ["Characters read right", pct(n["characters"])],
        ["Numbers the system was sure of", f"{t['of']:,}"], ["Wrong, among those it was sure of", full({**t, 'right': t['of'] - t['right'], 'rate': stats.rate(t['of'] - t['right'], t['of'])})],
        ["Photos nobody could read", f"{n['unreadable']:,}"]], (1,), (3, 2))
    r.text("When the system is not sure of a number it asks the operator to check it, so the mistakes that matter most are those it was sure of.")
    r.heading("By light, angle and movement", 2)
    _conditions(r, n["by"], "Numbers read exactly right")
    if n["errors"]:
        r.heading("Numbers read wrongly", 2)
        r.table(["Photo", "Actual number", "Number read", "System was sure", "Conditions"],
                [[x["image_id"], x["actual"], x["read"] or "nothing", "Yes" if x["trusted"] else "No", ", ".join(x["tags"])] for x in n["errors"][:40]], (), (1, 2, 2, 1.6, 2.4))
        if len(n["errors"]) > 40:
            r.text(f"The first 40 of {len(n['errors'])} are listed.")
        shots = [(p, f"Photo {x['image_id']}. Actual {x['actual']}, read {x['read'] or 'nothing'}") for x in n["errors"][:pictures] if (p := _picture(s, store, x["image_id"]))]
        r.pictures(shots)


def vehicle_section(r: Report, s: Session, store, v: dict, pictures: int = 3) -> None:
    if not v["checked"]:
        r.text("No photos have had their vehicle type checked yet.")
        return
    r.text(f"The system found the vehicle in {full(v['found'])} of the checked photos.", likely(v["found"]),
           f"It named the type correctly for {full(v['kind'])} of the trucks, buses, cars and motorcycles." if v["kind"]["of"] else "")
    r.table(["Vehicle", "Photos checked", "Recognised", "Rate"], [[x["name"].capitalize(), x["of"], x["right"], pct(x["rate"])] for x in v["by_kind"]], (1, 2, 3))
    if any(x["name"] in ("tractor", "other") for x in v["by_kind"]):
        r.text("The system has no separate type for tractors and other vehicles, so for those only finding the vehicle counts.")
    r.heading("By light, angle and movement", 2)
    _conditions(r, v["by"], "Vehicles recognised")
    shots = [(p, f"Photo {x['image_id']}. Actual {x['actual']}, system said {x['read']}") for x in v["errors"][:pictures] if (p := _picture(s, store, x["image_id"]))]
    if shots:
        r.heading("Examples of mistakes", 2)
        r.pictures(shots)


def compare_section(r: Report, s: Session, store, c: dict, pictures: int = 4) -> None:
    if not c["checked"]:
        r.text(f"The system compared {count(c['total'], 'pair')} of photos. None has been checked by a person yet.")
        return
    asked = c["review_same"] + c["review_different"]
    r.text(f"A person checked {count(c['checked'], 'pair')} of photos. The system decided {c['accuracy']['of']:,} of them itself and was right on {full(c['accuracy'])}. "
           f"It left the other {asked:,} to the operator.", likely(c["accuracy"]))
    r.table(["What was true", "System: same vehicle", "System: different vehicles", "System: check needed"],
            [["Same vehicle", c["tp"], c["fn"], c["review_same"]], ["Different vehicles", c["fp"], c["tn"], c["review_different"]]], (1, 2, 3), (1.4, 1, 1, 1))
    r.table(["Measure", "Result"], [["Different vehicles wrongly accepted as the same (false acceptance rate)", full(c["far"])],
                                    ["Same vehicle wrongly rejected (false rejection rate)", full(c["frr"])],
                                    ["Pairs left to the operator", full(stats.score(asked, c["checked"]))], ["Fraud alerts raised", f"{c['alerts']:,}"]], (1,), (3, 1.3))
    r.heading("By light, angle and movement", 2)
    _conditions(r, c["by"], "Pairs decided correctly without the operator")
    if c["errors"]:
        r.heading("Wrong decisions", 2)
        r.table(["Pair", "What was true", "System said", "Reason it gave"], [[x["match_id"], x["actual"].capitalize(), x["read"].capitalize(), x["reason"]] for x in c["errors"][:30]], (), (0.7, 1.3, 1.3, 4))
        for x in c["errors"][:pictures // 2]:
            shots = [(p, f"Pair {x['match_id']}, {w} photo") for i, w in zip(x["images"], ("first", "second")) if (p := _picture(s, store, i))]
            r.pictures(shots, 2)


def crud_section(r: Report, c: dict, speed: dict, detail: bool = True) -> None:
    run = c["runs"][-1] if c["runs"] else None
    if run:
        total = run["passed"] + run["failed"]
        r.text(f"The latest test run passed {run['passed']} of {total} checks, on {dt.datetime.fromisoformat(run['at']).astimezone(stats_tz()):%-d %B at %-I:%M %p}. "
               "It creates, reads, updates and deletes test records the way the screens do, compares every answer with what was entered, and removes the records afterwards.",
               f"It was run {len(c['runs'])} times in this period." if len(c["runs"]) > 1 else "")
        bad = [x for x in c["latest"] if not x["passed"]]
        if detail or bad:
            r.table(["Area", "Check", "Result", "Detail"], [[x["area"], x["name"], "Pass" if x["passed"] else "FAIL", x["detail"]] for x in (c["latest"] if detail else bad)], (), (1.5, 2.6, 0.7, 2.6))
    else:
        r.text("The CRUD test was not run in this period.")
    if c["records"]:
        r.heading("Records changed by operators", 2)
        names = {"vehicle": "Vehicles", "transaction": "Transactions", "photo": "Photos", "actual": "Actual numbers", "match": "Comparisons checked"}
        r.table(["Records", "Created", "Updated", "Deleted"], [[names.get(k, k), v["CREATE"], v["UPDATE"], v["DELETE"]] for k, v in sorted(c["records"].items())], (1, 2, 3))


def system_section(r: Report, st: dict) -> None:
    sp, up = st["speed"], st["uptime"]
    r.table(["Measure", "Typical", "95% within"], [["Reading a photo", seconds(sp["look"]["p50"]), seconds(sp["look"]["p95"])],
            ["Comparing two photos, with reading them", seconds(sp["pair"]["p50"]), seconds(sp["pair"]["p95"])], ["Any request to the application", seconds(sp["pages"]["p50"]), seconds(sp["pages"]["p95"])]], (1, 2), (2.4, 1, 1))
    r.text(f"The application answered {count(sp['requests'], 'request')}, and {sp['failed']:,} failed ({pct(sp['failed_rate'])})." if sp["requests"] else "",
           f"It was running for {pct(up['rate'])} of the time between its first start and last stop of each day." if up["rate"] is not None else "",
           f"It used at most {up['gpu_mb'] / 1024:.1f} GB of graphics memory." if up["gpu_mb"] else "")
    if sp["codes"]:
        r.table(["Failure", "Times"], [[x["code"], x["n"]] for x in sp["codes"]], (1,))


def stats_tz():
    from src.api.common import IST

    return IST


# ---------------------------------------------------------------- whole reports

def _headline(st: dict) -> list[list[str]]:
    c = st["compare"]
    run = st["crud"]["runs"][-1] if st["crud"]["runs"] else None
    return [["1. Image recognition: vehicles found", full(st["vehicle"]["found"])],
            ["2. Image comparison: right when it decided", full(c["accuracy"])],
            ["2. Image comparison: different vehicles wrongly accepted", full(c["far"])],
            ["3. Number recognition: numbers read exactly right", full(st["number"]["exact"])],
            ["4. CRUD test: checks passed", f"{run['passed']} of {run['passed'] + run['failed']}" if run else "not run"],
            ["Time to read a photo", seconds(st["speed"]["look"]["p50"])]]


def conclusions(st: dict) -> list[str]:
    """What the numbers say, in plain words, and what to do about it."""
    out, n, c = [], st["number"], st["compare"]
    if n["exact"]["of"]:
        sure = n["trusted"]
        out.append(f"Number recognition read {full(n['exact'])} numbers exactly. When the system was sure of a number, it was right {pct(sure['rate'])} of the time.")
        weak = [x for x in n["by"] if x["of"] >= MIN_SAMPLE and x["rate"] < n["exact"]["rate"] - 0.1]
        if weak:
            w = min(weak, key=lambda x: x["rate"])
            fix = {"light": "Better lighting at the weighbridge", "angle": "Moving the camera to face the plate", "movement": "Taking the photo after the vehicle has stopped"}[w["group"]]
            out.append(f"The weakest condition was \"{w['name']}\", at {full(w)}. {fix} should help most.")
    if c["checked"]:
        out.append(f"Image comparison wrongly accepted {full(c['far'])} of the different vehicles, and wrongly rejected {full(c['frr'])} of the same ones. It asked the operator about {pct(stats.rate(c['review_same'] + c['review_different'], c['checked']))} of pairs.")
        if c["far"]["right"]:
            out.append("Every wrong acceptance should be looked at before the system is allowed to accept a vehicle on its own.")
    few = [name for name, k in (("numbers", n["exact"]["of"]), ("pairs of photos", c["checked"])) if k < MIN_SAMPLE]
    if few:
        out.append(f"Too few {' and '.join(few)} were checked to rely on these results. At least {MIN_SAMPLE} of each are needed, and more is better.")
    if st["speed"]["look"]["p95"] is not None:
        quick = st["speed"]["look"]["p95"] < 1000
        out.append(f"Reading a photo took {seconds(st['speed']['look']['p50'])}, {'well under' if quick else 'but sometimes more than'} one second.")
    if n["errors"] or c["errors"]:
        out.append("Photos from the site, checked during this test, can be used to train the system further. That is the most reliable way to raise accuracy.")
    return out


HOW = ["Every result is measured against what a person recorded after looking at the photo or the vehicle. Photos nobody has checked are not counted.",
       "A number counts as right only if every character is right.", "When the system is not sure, it asks the operator instead of guessing. Those cases are listed separately."]
CREDITS = ["Number plate training photos: Indian Number Plate Dataset (NPDS), Mendeley Data, DOI 10.17632/sxrnr7hwtk.1, CC BY 4.0.", "Plate and vehicle detection: Ultralytics YOLO11, AGPL-3.0.",
           "Text reading: PaddleOCR, Apache 2.0.", "Vehicle appearance: DINOv2, Apache 2.0, and CLIP, MIT."]


def make(s: Session, store, cfg: Settings, kind: str, day: dt.date | None = None) -> list:
    """Build a report and write it. Returns the files."""
    from src.api.common import midnight, now

    start = stats.test_start(s)
    if start is None:
        raise ReportError("Set the first day of the test first.")
    last = start + dt.timedelta(stats.DAYS - 1)
    slug, title = NAMES[kind]
    one = lambda a, b: stats.collect(s, midnight(a), midnight(b + dt.timedelta(1)))
    if kind == "daily":
        st = one(day, day)
        k = (day - start).days + 1
        period = f"{day_text(day)}, " + (f"day {k} of {stats.DAYS}" if 1 <= k <= stats.DAYS else "outside the test period")
    else:
        st, period = one(start, last), f"{day_text(start)} to {day_text(last)}"
        if now().date() <= last:
            period += f", with results up to {day_text(now().date())}"
    r = Report(title, [("System", "AI-Based Vehicle Recognition System"), *([("Prepared for", cfg.client)] if cfg.client else []), ("Test period" if kind != "daily" else "Day", period), ("Made on", f"{now():%-d %B %Y, %-I:%M %p}")],
               "Demonstration. This report is made from simulated data, not from the weighbridge." if cfg.demo else "")
    if kind == "recognition":
        vehicle_section(r, s, store, st["vehicle"], 6)
    elif kind == "comparison":
        compare_section(r, s, store, st["compare"], 8)
    elif kind == "number":
        number_section(r, s, store, st["number"], 9)
    elif kind == "crud":
        crud_section(r, st["crud"], st["speed"])
        r.heading("Application speed", 2)
        system_section(r, st)
    elif kind == "daily":
        w = st["work"]
        r.heading("Summary")
        r.text(f"{count(w['opened'], 'weighing')} started and {w['completed']:,} completed, for {count(w['vehicles'], 'vehicle')}. {count(w['photos'], 'photo')} taken.")
        r.table(["Result", "Today"], _headline(st), (1,), (2, 1.2))
        r.heading("1. Image recognition")
        vehicle_section(r, s, store, st["vehicle"])
        r.heading("2. Image comparison")
        compare_section(r, s, store, st["compare"])
        r.heading("3. Vehicle number recognition")
        number_section(r, s, store, st["number"], 3)
        r.heading("4. CRUD operations")
        crud_section(r, st["crud"], st["speed"], detail=False)
        r.heading("5. Speed and reliability")
        system_section(r, st)
    else:
        days = [(start + dt.timedelta(i), one(start + dt.timedelta(i), start + dt.timedelta(i))) for i in range(stats.DAYS)]
        r.heading("Summary")
        r.table(["Result", "All seven days"], _headline(st), (1,), (2, 1.2))
        r.bullets(conclusions(st))
        r.heading("How it was measured", 2)
        r.bullets(HOW)
        r.heading("Day by day")
        r.table(["Day", "Weighings", "Photos", "Numbers right", "Pairs right", "Failures"],
                [[f"{i}. {d.day} {d:%b}", x["work"]["opened"], x["work"]["photos"], full(x["number"]["exact"]), full(x["compare"]["accuracy"]), x["speed"]["failed"]] for i, (d, x) in enumerate(days, 1)],
                (1, 2, 5), (1.2, 1, 0.9, 1.8, 1.8, 0.9))
        label = lambda i: f"Day {i + 1}"
        for t, f, p in (("Photos taken each day", lambda x: x["work"]["photos"], False), ("Numbers read exactly right each day", lambda x: x["number"]["exact"]["rate"], True),
                        ("Pairs decided correctly each day", lambda x: x["compare"]["accuracy"]["rate"], True)):
            vals = [(label(i), f(x)) for i, (_, x) in enumerate(days)]
            r.chart(day_chart(vals, t, p), t)
        for i, (head, fn) in enumerate((("Image recognition accuracy", lambda: vehicle_section(r, s, store, st["vehicle"], 3)), ("Image comparison results", lambda: compare_section(r, s, store, st["compare"], 4)),
                                        ("Vehicle number recognition accuracy", lambda: number_section(r, s, store, st["number"], 6)), ("CRUD functionality testing", lambda: crud_section(r, st["crud"], st["speed"])),
                                        ("Speed and reliability", lambda: system_section(r, st))), 1):
            if i < 5:
                r.page()
            r.heading(f"{i}. {head}")
            fn()
        r.heading("Credits")
        r.bullets(CREDITS)
    if kind in ("recognition", "comparison", "number"):
        r.heading("How it was measured", 2)
        r.bullets(HOW)
    stamp = f"{day:%Y-%m-%d}" if kind == "daily" else f"{now():%Y-%m-%d_%H-%M}"
    return r.save(cfg.reports / f"{slug}_{stamp}")
