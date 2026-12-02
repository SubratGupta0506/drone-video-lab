#!/usr/bin/env python3
"""
show_results.py: read output/video_frames.json, print one log line per frame,
and raise two simple rules.

  R1 (HIGH): a person at the gate at night (21:00 to 05:00, start inclusive, end exclusive).
  R2 (LOW):  the same vehicle (color + type) seen 2 or more times.

The same rule is muted if it already fired at the same place within the last 10 minutes.
This is a small stand-alone version of the main project's rule engine.
"""
import argparse
import json
import re
import sys
from pathlib import Path

NIGHT_START = 21 * 60          # 21:00 inclusive
NIGHT_END = 5 * 60             # 05:00 exclusive
DEDUPE_MINUTES = 10

PERSON = re.compile(r"\b(person|man|woman|individual)\b", re.I)
VEHICLE = re.compile(r"\b(pickup truck|truck|van|car|sedan)\b", re.I)
COLOR = re.compile(r"\b(blue|white|red|black|silver|grey|gray|green|yellow|orange|brown)\b", re.I)


def to_minutes(hhmm):
    h, m = map(int, hhmm.split(":"))
    return h * 60 + m


def is_night(minutes):
    """Night crosses midnight: 21:00 to 04:59."""
    return minutes >= NIGHT_START or minutes < NIGHT_END


def find_objects(description):
    """Return (person_found, [(color, vehicle_type), ...])."""
    d = description.lower()
    person = bool(PERSON.search(d))
    vehicles = []
    for m in VEHICLE.finditer(d):
        before = d[max(0, m.start() - 25):m.start()]       # colour is just before the vehicle word
        colors = COLOR.findall(before)
        vehicles.append((colors[-1] if colors else None, m.group(1)))
    return person, vehicles


def log_line(frame, person, vehicles):
    parts = []
    if person:
        parts.append("Person")
    for color, vtype in vehicles:
        parts.append(" ".join(p for p in [color, vtype] if p).capitalize())
    where = f"{frame['location']}, {frame['time']}."
    if not parts:
        return f"Nothing unusual at {where}"
    return f"{', '.join(parts)} at {where}"


def muted(last_alert, rule, location, now):
    """True if this rule already fired here within DEDUPE_MINUTES (10 minutes or less)."""
    last = last_alert.get((rule, location))
    if last is not None and now - last <= DEDUPE_MINUTES:
        return True
    last_alert[(rule, location)] = now
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="Print log lines and alerts for the captioned frames.")
    ap.add_argument("--data", default="output/video_frames.json")
    ap.add_argument("--gate", default="Main Gate",
                    help="location where a person at night raises a HIGH alert")
    args = ap.parse_args(argv)

    path = Path(args.data)
    if not path.exists():
        print(f"File not found: {path}\nRun video_to_frames.py first.")
        return 1

    frames = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        t = item.get("time", "")
        desc = (item.get("description") or "").strip()
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", t) or not desc:
            print(f"WARNING: skipping frame {item.get('frame_id')} (bad time or empty description)")
            continue
        frames.append({**item, "minutes": to_minutes(t), "description": desc})
    frames.sort(key=lambda f: f["minutes"])

    last_alert = {}
    vehicle_times = {}
    alert_count = {"HIGH": 0, "LOW": 0}

    print(f"=== Processing {len(frames)} frames ===\n")
    for fr in frames:
        person, vehicles = find_objects(fr["description"])
        print(log_line(fr, person, vehicles))

        loc, now = fr["location"], fr["minutes"]

        # R1: person at the gate at night
        if person and loc.lower() == args.gate.lower() and is_night(now):
            if not muted(last_alert, "R1", loc, now):
                print(f"ALERT [HIGH]: Person at {loc} at night, {fr['time']}.")
                alert_count["HIGH"] += 1

        # R2: same vehicle seen again (each vehicle counted once per frame)
        keys = {" ".join(p for p in [c, t] if p) for c, t in vehicles}
        for key in sorted(keys):
            vehicle_times.setdefault(key, []).append(fr["time"])
            if len(vehicle_times[key]) >= 2 and not muted(last_alert, "R2:" + key, loc, now):
                times = ", ".join(vehicle_times[key])
                print(f"ALERT [LOW]: Repeat sighting: {key} seen {len(vehicle_times[key])} times ({times}).")
                alert_count["LOW"] += 1

    print("\n=== Summary ===")
    print(f"Frames processed: {len(frames)}")
    print(f"Total alerts: {sum(alert_count.values())}")
    for sev in ("HIGH", "LOW"):
        if alert_count[sev]:
            print(f"  {sev}: {alert_count[sev]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())