# Sengkang trunk bus route optimisation

Designs an AM-peak express bus route that collects riders at Sengkang LRT stations and runs to the CBD (Raffles Place). The route is chosen with a mixed-integer program solved in Gurobi.

## Run order

| Step | File | What it does | Output |
|---|---|---|---|
| 1 | `1_candidate_stops_voronoi.ipynb` | Assigns bus stops to LRT stations by Voronoi partition | `data/candidate_stops_voronoi.csv` |
| 2 | `2_od_demand_datamall.ipynb` | AM-peak demand from Sengkang LRT stations to the CBD (LTA DataMall O-D data) | `od_data/` |
| 3 | `scripts/prep_road_times.py` | Stop-to-stop and stop-to-CBD road times on the OpenStreetMap network at AM-peak speeds | `road_data/` |
| 4 | `scripts/prep_inputs.py` | LRT + MRT door-to-door time per station | `data/t_lrt.csv` |
| 5 | `3_trunk_base_model.ipynb` | Base model: minimise passenger detour, plus the logit check of the capture rate | `trunk_route_output/lrt_*` |
| 6 | `4_trunk_penalty_model.ipynb` | Main model: base model plus a penalty for riders at stations the route misses | `trunk_route_output/pen_*` |
| 7 | `5_logit_capture_rate.ipynb` | Bus-vs-rail binary logit from the travel survey (maximum likelihood, bootstrap intervals) and the capture rate on the step-5 route | `logit_output/` |
| 8 | `6_benchmark_city_direct.ipynb` | Benchmark against Sengkang's City Direct services (DataMall bus + rail O-D), calibrates the logit to observed behaviour, final capture rate and NEL relief | `logit_output/benchmark_*`, `logit_output/logit_params_calibrated.json` |
| 9 | `7_destination_clusters.ipynb` | Where Sengkang LRT riders go (Oct 2026): destination clusters and the interchange where each trip leaves the NEL, to compare bus concepts (CBD vs Serangoon hub etc.) | `od_data/clusters_*` |

Supporting scripts:

- `scripts/logit_model.py data/survey_responses.csv` calibrates the bus-vs-MRT logit model from the travel survey.
- `scripts/onemap_check.py` checks the LRT and road travel times against OneMap. It needs a free OneMap account set in the `ONEMAP_EMAIL` and `ONEMAP_PASSWORD` environment variables. Results go to `onemap_data/`.

Run scripts from the project folder, e.g. `python scripts/prep_road_times.py`.

## Folders

| Folder | Contents |
|---|---|
| `data/` | Inputs: LRT stations, candidate stops, demand, LRT times, survey responses, bus stop workbook |
| `scripts/` | Python scripts (above) |
| `od_data/` | O-D demand outputs |
| `road_data/` | Road travel time matrices and route geometry |
| `onemap_data/` | OneMap validation results |
| `trunk_route_output/` | Optimised routes, sweeps, figures and maps |
| `logit_output/` | Logit coefficients, capture-rate scenarios, benchmark results and figures |
| `benchmark_data/` | DataMall bus services, routes, stops and bus O-D (Oct 2026) for the benchmark |
| `archive/` | Earlier drafts, not part of the final analysis |

## Requirements

Python 3 with `pandas`, `numpy`, `gurobipy` (needs a Gurobi licence), `osmnx`, `networkx`, `shapely`, `folium`, `matplotlib`, `openpyxl` and `requests`.
