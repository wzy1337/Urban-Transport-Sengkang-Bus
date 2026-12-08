"""
Builds the real-data inputs the route notebooks read from the project folder:

  t_lrt.csv           code, T_LRT, n_transfers  (min, LRT + rail door-to-door, from t_lrt_components.csv)
  station_demand.csv  code, D                   (pax/h, AM-peak trips from each LRT station to the destination)

Usage:
  python scripts/prep_inputs.py                  -> (re)builds t_lrt.csv from t_lrt_components.csv
  python scripts/prep_inputs.py transport_node_train_202608.csv
                                                 -> also builds station_demand.csv from the DataMall
                                                    "Origin Destination by Train Stations" file

Edit t_lrt_components.csv with journey-planner times (weekday, ~8am) and rerun.
The first run writes it with ESTIMATES (source = "estimate") so the notebooks keep working.
"""
import os
import sys

import pandas as pd

# run from the project folder (the parent of scripts/), so the data paths below work from anywhere.
# An O-D file given on the command line is still read relative to where you ran the command.
if len(sys.argv) > 1:
    sys.argv[1] = os.path.abspath(sys.argv[1])
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEST_NAME = "Buona Vista"
DEST_CODES = {"EW21", "CC22"}     # Buona Vista. Add codes to widen the destination (e.g. "CC23" one-north).
WEEKDAYS = 22                     # Oct 2026: 22 weekdays, no weekday public holiday (Aug 2026 was 20)
AM_HOURS = (7, 8)                 # 07:00-08:59, same window as lrt_am_peak_demand_202608.csv
EGRESS = 3.0                      # walk from the destination station exit (min), same as BASE["egress"]

COMPONENTS = "data/t_lrt_components.csv"

# ---------- LRT + rail times ----------
if not os.path.exists(COMPONENTS):
    # Starting estimates. Hops = fewest LRT stops to Sengkang (STC), using whichever loop direction is shorter.
    #   Sengkang East loop: STC-SE1-SE2-SE3-SE4-SE5-STC   Sengkang West loop: STC-SW1-...-SW8-STC
    hops = {"SE1": 1, "SE2": 2, "SE3": 3, "SE4": 2, "SE5": 1,
            "SW1": 1, "SW2": 2, "SW3": 3, "SW4": 4, "SW5": 4, "SW6": 3, "SW7": 2, "SW8": 1}
    rows = []
    for code, h in hops.items():
        rows.append(dict(
            code=code,
            walk_to_lrt=3.0,          # home -> LRT platform
            lrt_wait=2.0,             # half the AM-peak LRT headway
            lrt_ride=round(2.0 * h, 1),  # ~2 min per hop incl. dwell
            transfer1=4.0,            # LRT -> NEL at Sengkang: walk + half the NEL headway
            nel_ride=8.0,             # Sengkang NE16 -> Serangoon NE12 (4 stops)
            transfer2=5.0,            # NEL -> CCL at Serangoon: walk + half the CCL headway
            rail_ride2=18.0,          # CCL Serangoon CC13 -> Buona Vista CC22 (8 stops)
            egress=EGRESS,
            n_transfers=2,
            source="estimate",
        ))
    pd.DataFrame(rows).to_csv(COMPONENTS, index=False)
    print(f"Wrote {COMPONENTS} with ESTIMATES - replace with journey-planner times and rerun")

comp = pd.read_csv(COMPONENTS)
time_cols = ["walk_to_lrt", "lrt_wait", "lrt_ride", "transfer1", "nel_ride", "transfer2", "rail_ride2", "egress"]
comp["T_LRT"] = comp[time_cols].sum(axis=1).round(1)
comp[["code", "T_LRT", "n_transfers"]].to_csv("data/t_lrt.csv", index=False)
n_est = (comp.source == "estimate").sum()
print(f"Wrote t_lrt.csv ({len(comp)} stations, {n_est} still estimates)")
print(comp[["code", "T_LRT", "n_transfers", "source"]].to_string(index=False))

# ---------- Demand to the destination ----------
if len(sys.argv) > 1:
    od = pd.read_csv(sys.argv[1], dtype={"ORIGIN_PT_CODE": str, "DESTINATION_PT_CODE": str})
    od = od[(od.DAY_TYPE == "WEEKDAY") & od.TIME_PER_HOUR.isin(AM_HOURS)]
    origins = list(comp.code)

    def first_match(code_str, codes):
        # DataMall joins interchange codes, e.g. "NE16/STC" or "EW14/NS26"
        return next((c for c in str(code_str).split("/") if c in codes), None)

    od = od.assign(o=od.ORIGIN_PT_CODE.map(lambda s: first_match(s, set(origins))),
                   d=od.DESTINATION_PT_CODE.map(lambda s: first_match(s, DEST_CODES)))
    od = od.dropna(subset=["o", "d"])
    D = (od.groupby("o").TOTAL_TRIPS.sum() / (len(AM_HOURS) * WEEKDAYS)).reindex(origins, fill_value=0.0)
    out = D.round(1).rename("D").rename_axis("code").reset_index()
    out.to_csv("data/station_demand.csv", index=False)
    print(f"\nWrote station_demand.csv: AM-peak pax/h to {DEST_NAME}, total {out.D.sum():.0f} pax/h")
    print(out.to_string(index=False))
else:
    print("\nNo train O-D file given: station_demand.csv not built "
          "(the penalty notebook falls back to all LRT tap-ins).")
