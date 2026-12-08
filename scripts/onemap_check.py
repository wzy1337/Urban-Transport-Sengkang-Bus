"""
Check the model's travel times against OneMap (Singapore Land Authority routing API).

Part 1  T_LRT: today's public-transport time from each LRT station to Raffles Place
        (OneMap routeType=pt, mode=TRANSIT, timetable-based), compared with t_lrt.csv.
Part 2  Bus stop travel times: compares road_data/ (prep_road_times.py) with OneMap
        (a) drive times/distances, stop -> stop and stop -> CBD (free-flow car, so expect ours slower)
        (b) scheduled bus run times, stop -> stop, where one existing bus service runs directly between
            the two stops (routeType=pt, mode=BUS): the best check of the bus speeds in c_ij.

Credentials (OneMap account, free at https://www.onemap.gov.sg/apidocs/register), from env vars:
    ONEMAP_EMAIL + ONEMAP_PASSWORD   (a token is fetched, valid 3 days)
or  ONEMAP_TOKEN                     (an access token you already have)
They are never written to disk.

Usage:
    python scripts/onemap_check.py                    # both parts
    python scripts/onemap_check.py --part lrt         # only T_LRT
    python scripts/onemap_check.py --part bus --n-pairs 60
    python scripts/onemap_check.py --date 2026-12-08 --times 07:30 08:00 08:30

Outputs in onemap_data/:
    t_lrt_onemap.csv              per station: model T_LRT vs OneMap (mean / min / max over departure times)
    t_lrt_onemap_itineraries.csv  every itinerary used, with its legs
    t_lrt_from_onemap.csv         same format as t_lrt.csv (code, T_LRT, n_transfers), to use in the model
    bus_pairs_check.csv           stop -> stop: model c_ij, l_ij vs OneMap drive and direct-bus times
    stop_dest_check.csv           stop -> CBD: model c_ot, l_ot vs OneMap drive
    cache/                        raw OneMap responses (delete to re-query)
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

# run from the project folder (the parent of scripts/), so the data paths below work from anywhere
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = "https://www.onemap.gov.sg"
OUT_DIR = "onemap_data"
CACHE_DIR = os.path.join(OUT_DIR, "cache")
DEST = (1.3070, 103.7903)          # Buona Vista MRT, same as DEST in the notebooks / prep_road_times.py
ROAD_DIR = "road_data"
STOP_FILES = ["data/candidate_stops.csv", "data/candidate_stops_voronoi.csv"]
ROUTE_STOPS_FILE = os.path.join("trunk_route_output", "lrt_base_route_stops.csv")
MAX_ARC_KM = 3.0                   # sample stop pairs up to this road distance (= max_arc_km in the notebooks)
MIN_INTERVAL_S = 0.3               # <= ~200 calls/min; OneMap allows 250/min with token auth


# ---------------------------------------------------------------- OneMap client
class OneMap:
    def __init__(self):
        self.token = os.environ.get("ONEMAP_TOKEN")
        self.last_call = 0.0
        self.n_calls = 0
        os.makedirs(CACHE_DIR, exist_ok=True)

    def _auth(self):
        email, pw = os.environ.get("ONEMAP_EMAIL"), os.environ.get("ONEMAP_PASSWORD")
        if not (email and pw):
            sys.exit("Set ONEMAP_EMAIL and ONEMAP_PASSWORD (or ONEMAP_TOKEN) environment variables.")
        r = requests.post(f"{BASE}/api/auth/post/getToken", json={"email": email, "password": pw}, timeout=30)
        r.raise_for_status()
        self.token = r.json()["access_token"]

    def route(self, **params):
        """GET /api/public/routingsvc/route. Returns the JSON dict, or None if no route was found."""
        key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
        path = os.path.join(CACHE_DIR, key + ".json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        if not self.token:
            self._auth()
        for attempt in range(4):
            wait = MIN_INTERVAL_S - (time.time() - self.last_call)
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.time()
            self.n_calls += 1
            r = requests.get(f"{BASE}/api/public/routingsvc/route", params=params,
                             headers={"Authorization": self.token}, timeout=60)
            if r.status_code == 401 and attempt == 0:       # token expired
                self._auth()
                continue
            if r.status_code == 429:                         # rate limit: back off
                print("  rate limited, waiting 60 s")
                time.sleep(60)
                continue
            if r.status_code == 404:                         # no route between the points
                return None
            if r.status_code >= 500 and attempt < 3:
                time.sleep(5)
                continue
            r.raise_for_status()
            data = r.json()
            with open(path, "w") as f:
                json.dump(data, f)
            return data
        raise RuntimeError(f"OneMap request failed: {params}")

    def pt(self, start, end, date, t, mode="TRANSIT", max_walk=1000, n=3):
        return self.route(start=f"{start[0]},{start[1]}", end=f"{end[0]},{end[1]}", routeType="pt",
                          date=date.strftime("%m-%d-%Y"), time=f"{t}:00" if len(t) == 5 else t,
                          mode=mode, maxWalkDistance=str(max_walk), numItineraries=str(n))

    def drive(self, start, end):
        """(minutes, km) by car, or (nan, nan)."""
        d = self.route(start=f"{start[0]},{start[1]}", end=f"{end[0]},{end[1]}", routeType="drive")
        s = (d or {}).get("route_summary") or {}
        if "total_time" not in s:
            return np.nan, np.nan
        return s["total_time"] / 60, s["total_distance"] / 1000


def itineraries(resp):
    return ((resp or {}).get("plan") or {}).get("itineraries") or []


def transit_legs(it):
    return [l for l in it["legs"] if l.get("transitLeg")]


def legs_str(it):
    parts = []
    for l in it["legs"]:
        name = l["mode"] if l["mode"] == "WALK" else l.get("route") or l["mode"]
        parts.append(f"{name} {l['duration'] / 60:.1f}")
    return " > ".join(parts)


def next_weekday(d, weekday=1):    # 1 = Tuesday: a typical weekday, away from Monday / Friday effects
    return d + dt.timedelta(days=(weekday - d.weekday()) % 7 or 7)


# ---------------------------------------------------------------- Part 1: T_LRT
def check_lrt(om, date, times):
    stations = pd.read_csv("data/lrt_stations.csv")
    model = pd.read_csv("data/t_lrt.csv").set_index("code")
    comp_file = "data/t_lrt_components.csv"
    comp = pd.read_csv(comp_file).set_index("code") if os.path.exists(comp_file) else None
    codes = set(stations.code)

    rows = []
    for s in stations.itertuples():
        for t in times:
            its = itineraries(om.pt((s.lat, s.lon), DEST, date, t))
            if not its:
                print(f"  {s.code} {t}: no itinerary")
                continue
            # prefer itineraries that board the LRT at this station; OneMap may otherwise pick a bus
            def boards_lrt(it):
                tl = transit_legs(it)
                return bool(tl) and tl[0]["from"].get("stopCode") == s.code
            lrt_its = [it for it in its if boards_lrt(it)]
            it = min(lrt_its or its, key=lambda x: x["duration"])
            legs = it["legs"]
            walk_first = legs[0]["duration"] if legs[0]["mode"] == "WALK" else 0
            walk_last = legs[-1]["duration"] if legs[-1]["mode"] == "WALK" and len(legs) > 1 else 0
            tl = transit_legs(it)
            rows.append(dict(
                code=s.code, name=s.name, depart=t, uses_lrt=bool(lrt_its),
                duration_min=it["duration"] / 60,
                walk_first_min=walk_first / 60, walk_last_min=walk_last / 60,
                walk_total_min=it["walkTime"] / 60, transit_min=it["transitTime"] / 60,
                transfer_wait_min=it["waitingTime"] / 60, n_transfers=it["transfers"],
                lrt_ride_min=tl[0]["duration"] / 60 if lrt_its else np.nan,
                legs=legs_str(it),
            ))
    det = pd.DataFrame(rows)
    if det.empty:
        print("No OneMap itineraries returned.")
        return

    # OneMap starts the clock when the first vehicle leaves (no initial wait) at the station coordinates,
    # and ends at Raffles Place MRT. To match t_lrt.csv, take OneMap's station-to-station part
    # (duration minus the first and last walk legs) and add the model's own access walk, first wait and egress.
    if comp is not None:
        c = comp.reindex(det.code)
        add = (c.walk_to_lrt + c.lrt_wait + c.egress).to_numpy()
    else:
        add = np.full(len(det), 3.0 + 2.0 + 3.0)
    det["T_LRT_onemap"] = det.duration_min - det.walk_first_min - det.walk_last_min + add
    det.round(2).to_csv(os.path.join(OUT_DIR, "t_lrt_onemap_itineraries.csv"), index=False)

    g = det.groupby("code")
    summ = pd.DataFrame({
        "name": g.name.first(),
        "T_LRT_model": model.T_LRT.reindex(g.size().index),
        "T_LRT_onemap": g.T_LRT_onemap.mean(),
        "onemap_min": g.T_LRT_onemap.min(),
        "onemap_max": g.T_LRT_onemap.max(),
        "lrt_ride_onemap": g.lrt_ride_min.mean(),
        "lrt_ride_model": comp.lrt_ride.reindex(g.size().index) if comp is not None else np.nan,
        "transfer_wait_onemap": g.transfer_wait_min.mean(),
        "n_transfers_onemap": g.n_transfers.agg(lambda x: x.mode().iat[0]),
        "n_transfers_model": model.n_transfers.reindex(g.size().index),
        "share_uses_lrt": g.uses_lrt.mean(),
        "typical_legs": g.legs.first(),
    })
    summ["diff_min"] = summ.T_LRT_onemap - summ.T_LRT_model
    summ = summ.reindex([c for c in stations.code if c in summ.index])
    summ.round(1).to_csv(os.path.join(OUT_DIR, "t_lrt_onemap.csv"))
    (summ[["T_LRT_onemap", "n_transfers_onemap"]].round(1)
         .rename(columns={"T_LRT_onemap": "T_LRT", "n_transfers_onemap": "n_transfers"})
         .rename_axis("code").to_csv(os.path.join(OUT_DIR, "t_lrt_from_onemap.csv")))

    print("\nT_LRT: model vs OneMap (min, door-to-door, mean over departures "
          f"{', '.join(times)} on {date:%a %d %b %Y})")
    print(summ[["name", "T_LRT_model", "T_LRT_onemap", "onemap_min", "onemap_max", "diff_min",
                "n_transfers_model", "n_transfers_onemap", "share_uses_lrt"]].round(1).to_string())
    print(f"Mean difference (OneMap - model): {summ.diff_min.mean():+.1f} min, "
          f"mean abs {summ.diff_min.abs().mean():.1f} min")
    if (summ.share_uses_lrt < 1).any():
        print("Note: at some stations/times OneMap's fastest itinerary does not board the LRT there "
              "(see t_lrt_onemap_itineraries.csv, uses_lrt).")


# ---------------------------------------------------------------- Part 2: bus stop travel times
def load_stops():
    frames = [pd.read_csv(f, dtype={"stop_id": str}) for f in STOP_FILES if os.path.exists(f)]
    stops = pd.concat(frames)[["stop_id", "station_code", "lat", "lon", "description"]]
    return stops.drop_duplicates("stop_id").set_index("stop_id")


def check_bus(om, date, t, n_pairs, seed, dest_all):
    stops = load_stops()
    c = pd.read_csv(os.path.join(ROAD_DIR, "road_c.csv"), dtype={"from_stop": str}).set_index("from_stop")
    l = pd.read_csv(os.path.join(ROAD_DIR, "road_l.csv"), dtype={"from_stop": str}).set_index("from_stop")
    ot = pd.read_csv(os.path.join(ROAD_DIR, "road_ot.csv"), dtype={"stop_id": str}).set_index("stop_id")
    c.columns = c.columns.astype(str)
    l.columns = l.columns.astype(str)
    ids = [s for s in c.index if s in stops.index]

    # pairs: consecutive stops of the base route, plus a random sample of pairs within MAX_ARC_KM
    pairs, route_ids = [], []
    if os.path.exists(ROUTE_STOPS_FILE):
        route_ids = pd.read_csv(ROUTE_STOPS_FILE, dtype={"stop": str}).sort_values("order").stop.tolist()
        pairs += [(i, j, "base route") for i, j in zip(route_ids, route_ids[1:])]
    rng = np.random.default_rng(seed)
    cand = [(i, j) for i in ids for j in ids if i != j and l.at[i, j] <= MAX_ARC_KM]
    for k in rng.choice(len(cand), size=min(n_pairs, len(cand)), replace=False):
        if (cand[k][0], cand[k][1]) not in {(p[0], p[1]) for p in pairs}:
            pairs.append((*cand[k], "sample"))

    print(f"\nBus stop pairs: {len(pairs)} ({len(route_ids) - 1 if route_ids else 0} on the base route), "
          f"OneMap drive + bus at {t} on {date:%a %d %b %Y}")
    rows = []
    for n, (i, j, src) in enumerate(pairs, 1):
        a, b = stops.loc[i], stops.loc[j]
        d_min, d_km = om.drive((a.lat, a.lon), (b.lat, b.lon))
        # direct bus: an itinerary with one bus leg boarding at stop i and alighting at stop j
        its = itineraries(om.pt((a.lat, a.lon), (b.lat, b.lon), date, t, mode="BUS", max_walk=200))
        direct = [it for it in its
                  if len(tl := transit_legs(it)) == 1 and tl[0]["mode"] == "BUS"
                  and tl[0]["from"].get("stopCode") == i and tl[0]["to"].get("stopCode") == j]
        bus_min, svc, n_int = np.nan, "", np.nan
        if direct:
            leg = transit_legs(min(direct, key=lambda x: transit_legs(x)[0]["duration"]))[0]
            bus_min, svc = leg["duration"] / 60, leg.get("route", "")
            n_int = len(leg.get("intermediateStops") or [])
        rows.append(dict(from_stop=i, to_stop=j, source=src,
                         from_desc=a.description, to_desc=b.description,
                         model_c_min=c.at[i, j], model_l_km=l.at[i, j],
                         onemap_drive_min=d_min, onemap_drive_km=d_km,
                         onemap_bus_min=bus_min, bus_service=svc, bus_intermediate_stops=n_int))
        if n % 20 == 0:
            print(f"  {n}/{len(pairs)} pairs")
    bp = pd.DataFrame(rows)
    bp["ratio_c_vs_drive"] = bp.model_c_min / bp.onemap_drive_min
    bp["ratio_l_vs_drive"] = bp.model_l_km / bp.onemap_drive_km
    bp["diff_c_vs_bus_min"] = bp.model_c_min - bp.onemap_bus_min
    bp.round(3).to_csv(os.path.join(OUT_DIR, "bus_pairs_check.csv"), index=False)

    # stop -> CBD
    dest_ids = ids if dest_all else [s for s in route_ids if s in ids]
    rows = []
    for s in dest_ids:
        a = stops.loc[s]
        d_min, d_km = om.drive((a.lat, a.lon), DEST)
        rows.append(dict(stop_id=s, description=a.description, station=a.station_code,
                         model_c_ot_min=ot.at[s, "c_ot_min"], model_l_ot_km=ot.at[s, "l_ot_km"],
                         model_expressway=ot.at[s, "expressway"],
                         onemap_drive_min=d_min, onemap_drive_km=d_km))
    sd = pd.DataFrame(rows)
    sd["ratio_c_vs_drive"] = sd.model_c_ot_min / sd.onemap_drive_min
    sd["ratio_l_vs_drive"] = sd.model_l_ot_km / sd.onemap_drive_km
    sd.round(3).to_csv(os.path.join(OUT_DIR, "stop_dest_check.csv"), index=False)

    def q(x):
        x = x.dropna()
        return f"median {x.median():.2f} (IQR {x.quantile(.25):.2f}-{x.quantile(.75):.2f}, n={len(x)})" if len(x) else "n=0"

    print("\nStop -> stop (model / OneMap drive)")
    print(f"  distance ratio: {q(bp.ratio_l_vs_drive)}   ~1 means the same road path")
    print(f"  time ratio:     {q(bp.ratio_c_vs_drive)}   >1 expected: OneMap drive is a car at free-flow speed")
    dbus = bp.dropna(subset=["onemap_bus_min"])
    print(f"\nStop -> stop with a direct existing bus: {len(dbus)} of {len(bp)} pairs")
    if len(dbus):
        print(f"  model c_ij - scheduled bus time: mean {dbus.diff_c_vs_bus_min.mean():+.1f} min, "
              f"mean abs {dbus.diff_c_vs_bus_min.abs().mean():.1f} min, "
              f"ratio {q(dbus.model_c_min / dbus.onemap_bus_min)}")
        print("  (scheduled times include dwell at intermediate stops, which c_ij leaves out)")
    print(f"\nStop -> CBD, {len(sd)} stops (model / OneMap drive)")
    print(f"  distance ratio: {q(sd.ratio_l_vs_drive)}")
    print(f"  time ratio:     {q(sd.ratio_c_vs_drive)}")
    print(f"  model c_ot {sd.model_c_ot_min.mean():.1f} min vs OneMap drive {sd.onemap_drive_min.mean():.1f} min (mean)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["all", "lrt", "bus"], default="all")
    ap.add_argument("--date", help="YYYY-MM-DD, a weekday (default: next Tuesday)")
    ap.add_argument("--times", nargs="+", default=["07:30", "08:00", "08:30"],
                    help="AM-peak departure times for T_LRT (default 07:30 08:00 08:30)")
    ap.add_argument("--bus-time", default="08:00", help="departure time for the bus checks")
    ap.add_argument("--n-pairs", type=int, default=40, help="random stop pairs to check (plus the base route)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dest-route-only", action="store_true",
                    help="stop -> CBD only for the base-route stops (default: every stop)")
    args = ap.parse_args()

    date = dt.date.fromisoformat(args.date) if args.date else next_weekday(dt.date.today())
    if date.weekday() >= 5:
        print(f"Warning: {date} is a weekend; AM-peak timetables differ.")
    os.makedirs(OUT_DIR, exist_ok=True)
    om = OneMap()
    if args.part in ("all", "lrt"):
        check_lrt(om, date, args.times)
    if args.part in ("all", "bus"):
        check_bus(om, date, args.bus_time, args.n_pairs, args.seed, not args.dest_route_only)
    print(f"\n{om.n_calls} OneMap calls made (others from cache). Results in {OUT_DIR}/")


if __name__ == "__main__":
    main()
