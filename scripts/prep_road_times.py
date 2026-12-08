"""
Real road travel times for the trunk route notebooks, from the OpenStreetMap drive network (osmnx).

Replaces the straight-line model in the notebooks (straight line x ROAD_FACTOR at BUS_SPEED_KMH,
plus a hand-picked ONRAMP and EXPRESS_MIN) with shortest drive paths on the real network, timed at
AM-peak speeds by road type.

Writes to road_data/:
  road_c.csv        c_ij  (min)  stop -> stop drive time, rows = from, columns = to (stop_id)
  road_l.csv        l_ij  (km)   stop -> stop road distance
  road_ot.csv       per stop: c_ot (min) and l_ot (km) to the destination, the expressway on-ramp the
                    path uses, and the time / distance split before and after the on-ramp
  road_paths.json   road geometry (lat/lon lists) for stop -> stop paths up to MAX_PATH_KM, and
                    stop -> destination paths, for drawing routes on the map
  drive_graph.graphml  cached OSM network (delete it to download again)

Usage:
  python scripts/prep_road_times.py              -> stops from candidate_stops.csv and candidate_stops_voronoi.csv
  python scripts/prep_road_times.py my_stops.csv -> stops from the given files (need stop_id, lat, lon)

Method
  * Network: OSM "drive" network in a box covering Sengkang and Buona Vista.
  * Speeds: every edge gets an AM-peak speed from its OSM highway type (PEAK_KPH below), replacing
    OSM speed limits, which are free-flow. Expressway and arterial values are LTA peak-hour averages.
  * Snapping: each bus stop is placed on the nearest carriageway that has the stop on its LEFT
    (Singapore drives on the left, so a bus stop is on the left kerb of its direction of travel).
    The time from a stop includes the remaining part of its own road segment.
  * c_ij is the fastest path; shortest paths obey the triangle inequality, which the notebook's
    valid inequality relies on.
"""
import json
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString, MultiPoint

# run from the project folder (the parent of scripts/), so the data paths below work from anywhere.
# Stop files given on the command line are still read relative to where you ran the command.
sys.argv[1:] = [os.path.abspath(a) for a in sys.argv[1:]]
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT_DIR = "road_data"
GRAPH_FILE = os.path.join(OUT_DIR, "drive_graph.graphml")
DEFAULT_STOP_FILES = ["data/candidate_stops.csv", "data/candidate_stops_voronoi.csv"]

DEST = (1.3070, 103.7903)   # Buona Vista MRT, same as DEST in the notebooks
# (left, bottom, right, top) in lon/lat: Sengkang, the CTE/PIE/AYE corridors and Buona Vista.
# Changing this box needs a new download: delete road_data/drive_graph.graphml first.
BBOX = (103.770, 1.272, 103.925, 1.410)

# AM-peak speeds (km/h) by OSM highway type. Used for EVERY edge (OSM speed limits are free-flow).
#   motorway 60: LTA average expressway speed, weekday peak hours, 2019-2023 (MOT written reply)
#   trunk/primary/secondary 29: LTA average arterial/CBD peak-hour speed (2014 figure, the latest published)
#   everything else 20: in-town bus speed on estate roads, same as BUS_SPEED_KMH in the notebooks
#   motorway_link 40: assumption (slip roads, between expressway and arterial speeds)
PEAK_KPH = {
    "motorway": 60.0, "motorway_link": 40.0,
    "trunk": 29.0, "trunk_link": 29.0,
    "primary": 29.0, "primary_link": 29.0,
    "secondary": 29.0, "secondary_link": 29.0,
}
OTHER_KPH = 20.0
EXPRESSWAY_TYPES = {"motorway", "motorway_link"}

SNAP_RADIUS_M = 40.0   # look for kerbside carriageways within this distance of a stop
MAX_PATH_KM = 3.0      # keep stop -> stop geometry only up to this road distance (= max_arc_km in the notebooks)


def hwy_type(data):
    h = data.get("highway", "")
    return h[0] if isinstance(h, list) else h


def load_graph():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(GRAPH_FILE):
        print(f"Loading cached network {GRAPH_FILE}")
        G = ox.load_graphml(GRAPH_FILE)
    else:
        print("Downloading OSM drive network (one-off, ~1 min)...")
        G = ox.graph_from_bbox(BBOX, network_type="drive")
        ox.save_graphml(G, GRAPH_FILE)
    for _, _, d in G.edges(data=True):
        d["speed_kph"] = PEAK_KPH.get(hwy_type(d), OTHER_KPH)
        d["travel_time"] = d["length"] / (d["speed_kph"] / 3.6)   # seconds
    return G


def edge_line(G, u, v, k):
    d = G.edges[u, v, k]
    if "geometry" in d:
        return d["geometry"]
    return LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])


def snap_stops(G, Gp, stops):
    """For each stop: (u, v, k, fraction along the edge) on the kerbside carriageway."""
    edges = ox.graph_to_gdfs(Gp, nodes=False)
    edges = edges[~edges.highway.map(lambda h: (h[0] if isinstance(h, list) else h) in EXPRESSWAY_TYPES)]
    pts = ox.projection.project_geometry(MultiPoint(list(zip(stops.lon, stops.lat))), to_crs=Gp.graph["crs"])[0]
    snapped = []
    for p in pts.geoms:
        cand = edges.iloc[edges.sindex.query(p.buffer(SNAP_RADIUS_M))]
        best, best_any = None, None
        for (u, v, k), row in cand.iterrows():
            line = row.geometry
            dist = line.distance(p)
            s = line.project(p)
            a, b = line.interpolate(max(s - 1, 0)), line.interpolate(min(s + 1, line.length))
            left = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) > 0
            item = (dist, u, v, k, s / line.length if line.length else 0.0)
            if best_any is None or dist < best_any[0]:
                best_any = item
            if left and (best is None or dist < best[0]):
                best = item
        if best is None and best_any is None:   # nothing within the radius: nearest edge anywhere
            (u, v, k), dist = ox.distance.nearest_edges(Gp, p.x, p.y, return_dist=True)
            line = edge_line(Gp, u, v, k)
            best_any = (dist, u, v, k, line.project(p, normalized=True))
        snapped.append((best or best_any)[1:] + ((best or best_any)[0], best is not None))
    return snapped   # (u, v, k, frac, dist_m, kerbside_found)


def path_edges(G, nodes):
    """Fastest parallel edge for each consecutive node pair."""
    out = []
    for a, b in zip(nodes, nodes[1:]):
        k = min(G[a][b], key=lambda k_: G[a][b][k_]["travel_time"])
        out.append((a, b, k))
    return out


def path_coords(G, edges, start=None, end=None):
    coords = [start] if start else []
    for a, b, k in edges:
        d = G.edges[a, b, k]
        if "geometry" in d:
            seg = [(y, x) for x, y in d["geometry"].coords]
        else:
            seg = [(G.nodes[a]["y"], G.nodes[a]["x"]), (G.nodes[b]["y"], G.nodes[b]["x"])]
        coords.extend(seg if not coords or coords[-1] != seg[0] else seg[1:])
    if end:
        coords.append(end)
    if len(coords) > 2:   # drop points that add < ~3 m of shape, to keep road_paths.json small
        coords = list(LineString(coords).simplify(3e-5).coords)
    return [[round(la, 5), round(lo, 5)] for la, lo in coords]


def main(stop_files):
    stops = pd.concat([pd.read_csv(f, dtype={"stop_id": str})[["stop_id", "lat", "lon"]] for f in stop_files])
    stops = stops.drop_duplicates("stop_id").reset_index(drop=True)
    print(f"{len(stops)} stops from {', '.join(stop_files)}")

    G = load_graph()
    Gp = ox.project_graph(G)
    print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    snaps = snap_stops(G, Gp, stops)
    n_far = sum(s[4] > 25 for s in snaps)
    n_noside = sum(not s[5] for s in snaps)
    print(f"Snapped stops: median {np.median([s[4] for s in snaps]):.1f} m from the road, "
          f"{n_far} more than 25 m, {n_noside} without a kerbside carriageway (used nearest)")

    # Partial-edge times/lengths: from the stop to the end of its edge (leaving) and from the
    # start of its edge to the stop (arriving)
    tail_t, tail_l, head_t, head_l = [], [], [], []
    for u, v, k, f, _, _ in snaps:
        d = G.edges[u, v, k]
        tail_t.append((1 - f) * d["travel_time"]); tail_l.append((1 - f) * d["length"])
        head_t.append(f * d["travel_time"]);       head_l.append(f * d["length"])

    dest_p = ox.projection.project_geometry(MultiPoint([(DEST[1], DEST[0])]), to_crs=Gp.graph["crs"])[0].geoms[0]
    node_ids = np.array(list(Gp.nodes))
    node_xy = np.array([(Gp.nodes[x]["x"], Gp.nodes[x]["y"]) for x in node_ids])
    dest_node = node_ids[np.argmin(((node_xy - (dest_p.x, dest_p.y)) ** 2).sum(axis=1))].item()
    n = len(stops)
    C = np.full((n, n), np.nan)
    L = np.full((n, n), np.nan)
    ot_rows, paths = [], {"stop_to_stop": {}, "stop_to_dest": {}}
    ids = list(stops.stop_id)
    stop_ll = list(zip(stops.lat, stops.lon))

    for i in range(n):
        ui, vi, ki = snaps[i][:3]
        t_from, p_from = nx.single_source_dijkstra(G, vi, weight="travel_time")
        for j in range(n):
            if i == j:
                continue
            uj, vj, kj = snaps[j][:3]
            if (ui, vi, ki) == (uj, vj, kj) and snaps[j][3] >= snaps[i][3]:
                nodes = []   # j is further along the same edge
                t = (snaps[j][3] - snaps[i][3]) * G.edges[ui, vi, ki]["travel_time"]
                le = (snaps[j][3] - snaps[i][3]) * G.edges[ui, vi, ki]["length"]
            elif uj in t_from:
                nodes = p_from[uj]
                e = path_edges(G, nodes)
                t = tail_t[i] + t_from[uj] + head_t[j]
                le = tail_l[i] + sum(G.edges[x]["length"] for x in e) + head_l[j]
            else:
                continue   # unreachable
            C[i, j], L[i, j] = t / 60, le / 1000
            if le / 1000 <= MAX_PATH_KM:
                paths["stop_to_stop"][f"{ids[i]}>{ids[j]}"] = path_coords(
                    G, path_edges(G, nodes) if nodes else [], stop_ll[i], stop_ll[j])

        # Stop -> destination, and where the path joins the expressway
        if dest_node not in t_from:
            ot_rows.append(dict(stop_id=ids[i]))
            continue
        e = path_edges(G, p_from[dest_node])
        t_cum, l_cum = tail_t[i], tail_l[i]
        onramp = None
        for a, b, k in e:
            d = G.edges[a, b, k]
            if onramp is None and hwy_type(d) in EXPRESSWAY_TYPES:
                onramp = dict(onramp_lat=G.nodes[a]["y"], onramp_lon=G.nodes[a]["x"],
                              local_min=t_cum / 60, local_km=l_cum / 1000)
            t_cum += d["travel_time"]; l_cum += d["length"]
        motorway_refs = [G.edges[x].get("ref") or G.edges[x].get("name") for x in e
                         if hwy_type(G.edges[x]) == "motorway"]
        motorway_refs = [r[0] if isinstance(r, list) else r for r in motorway_refs if r]
        row = dict(stop_id=ids[i], c_ot_min=t_cum / 60, l_ot_km=l_cum / 1000,
                   expressway=Counter(motorway_refs).most_common(1)[0][0] if motorway_refs else "")
        if onramp:
            row.update(onramp, express_min=row["c_ot_min"] - onramp["local_min"],
                       express_km=row["l_ot_km"] - onramp["local_km"])
        ot_rows.append(row)
        paths["stop_to_dest"][ids[i]] = path_coords(G, e, stop_ll[i], None)
        print(f"\r  routed {i + 1}/{n} stops", end="")
    print()

    pd.DataFrame(C, index=ids, columns=ids).round(3).rename_axis("from_stop").to_csv(f"{OUT_DIR}/road_c.csv")
    pd.DataFrame(L, index=ids, columns=ids).round(4).rename_axis("from_stop").to_csv(f"{OUT_DIR}/road_l.csv")
    ot = pd.DataFrame(ot_rows).round(4)
    ot.to_csv(f"{OUT_DIR}/road_ot.csv", index=False)
    with open(f"{OUT_DIR}/road_paths.json", "w") as fh:
        json.dump(paths, fh)

    # ---- Summary / sanity checks ----
    sl = np.array([[np.nan if i == j else
                    ox.distance.great_circle(stops.lat[i], stops.lon[i], stops.lat[j], stops.lon[j]) / 1000
                    for j in range(n)] for i in range(n)])
    ratio = L / sl
    print(f"\nUnreachable stop pairs: {int(np.isnan(C).sum() - n)} of {n * (n - 1)}")
    print(f"Road / straight-line distance (stop pairs): median {np.nanmedian(ratio):.2f}, "
          f"90th pct {np.nanpercentile(ratio, 90):.2f}, max {np.nanmax(ratio):.1f}  (notebook assumed 1.3)")
    print(f"Stop -> {DEST}: {ot.c_ot_min.min():.1f}-{ot.c_ot_min.max():.1f} min, "
          f"{ot.l_ot_km.min():.1f}-{ot.l_ot_km.max():.1f} km")
    if "onramp_lat" in ot:
        ramps = ot.dropna(subset=["onramp_lat"]).groupby(["onramp_lat", "onramp_lon", "expressway"]).size()
        print("On-ramps used (lat, lon, expressway: number of stops):")
        print(ramps.sort_values(ascending=False).to_string())
        print(f"Expressway + local-road leg: {ot.express_min.min():.1f}-{ot.express_min.max():.1f} min, "
              f"{ot.express_km.min():.1f}-{ot.express_km.max():.1f} km")
    print(f"\nWrote {OUT_DIR}/road_c.csv, road_l.csv, road_ot.csv, road_paths.json "
          f"({os.path.getsize(f'{OUT_DIR}/road_paths.json') / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_STOP_FILES)
