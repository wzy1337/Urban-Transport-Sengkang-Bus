"""
Sengkang direct-bus vs MRT: binary logit calibration from the travel mode survey.

Usage:  python scripts/logit_model.py data/survey_responses.csv

Approach (follows Lecture 7 aggregate calibration + Lecture 8 random utility):
  Alternatives: B = new direct bus, M = MRT/LRT (current usual mode)
  V_B - V_M = ASC + beta_t * dT + beta_c * dFare
  P(B) = 1 / (1 + exp(-(V_B - V_M)))

Model A  - "willingness curve": each respondent's max extra minutes (dT*) is the point
           where they are indifferent. So P(bus | dT) = share with dT* >= dT.
           Calibrate ln(P/(1-P)) = ASC + beta_t * dT by least squares (Lecture 7 method).
Model B  - fare effect: same "slightly longer" trip asked at express vs trunk fare.
           beta_c * $1 = logit(P_express) - logit(P_trunk)  ->  value of time = beta_c / beta_t.
Model C  - disaggregate binary logit (Lecture 8) by maximum likelihood with
           individual covariates (current journey time) - small n, so keep it to 1-2 betas.
"""
import csv
import math
import sys

path = sys.argv[1]
with open(path, newline="", encoding="utf-8") as f:
    rows = list(csv.reader(f))
hdr, data = rows[0], rows[1:]

COL_RES, COL_JT, COL_BEN, COL_EXP, COL_TRK, COL_EXTRA, COL_WALK, COL_WAIT = 1, 6, 7, 8, 9, 10, 11, 12


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


# ---------- cleaning ----------
clean, dropped = [], []
for r in data:
    jt, extra, wait = num(r[COL_JT]), num(r[COL_EXTRA]), num(r[COL_WAIT])
    exp_yes = r[COL_EXP].strip() == "Yes"
    # Skip logic: trunk question blank when express = Yes -> implied Yes at the cheaper fare
    trk_yes = exp_yes or r[COL_TRK].strip() == "Yes"
    issue = None
    if extra is None or extra < 0:
        issue = f"extra time invalid ({r[COL_EXTRA]})"
    elif jt is None or jt < 5:
        issue = f"journey time implausible ({r[COL_JT]})"
    elif extra > 120:
        issue = f"extra time outlier ({r[COL_EXTRA]})"
    if issue:
        dropped.append((r[0], issue))
        continue
    clean.append(dict(res=r[COL_RES] == "Yes", jt=jt, extra=extra, wait=wait,
                      exp=exp_yes, trk=trk_yes, walk=r[COL_WALK]))

n = len(clean)
print(f"Responses: {len(data)}, used: {n}, dropped: {len(dropped)}")
for d in dropped:
    print("   dropped", d)
print(f"Sengkang residents among used: {sum(c['res'] for c in clean)}")


def logit(p):
    return math.log(p / (1 - p))


# ---------- Model B: fare effect ----------
p_exp = sum(c["exp"] for c in clean) / n
p_trk = sum(c["trk"] for c in clean) / n
print("\n=== Model B: fare effect (same 'slightly longer' trip) ===")
print(f"P(yes | express fare) = {p_exp:.3f}   P(yes | trunk fare) = {p_trk:.3f}")
beta_c = logit(p_exp) - logit(p_trk)  # utility per +$1
print(f"beta_c (per $1 fare increase) = {beta_c:.3f}")

# ---------- Model A: willingness curve -> aggregate logit, least squares ----------
print("\n=== Model A: P(bus) vs extra minutes, ln(P/(1-P)) = a + b*dT ===")
grid = [0, 5, 10, 15, 20, 25, 30]
xs, ys = [], []
print(" dT  P(bus)  ln(P/(1-P))")
for dt in grid:
    # dT* >= dT -> still choose bus; dT=0 includes everyone with threshold 0 (indifferent -> count half)
    k = sum(1 for c in clean if c["extra"] > dt) + 0.5 * sum(1 for c in clean if c["extra"] == dt)
    p = k / n
    if 0 < p < 1:
        xs.append(dt)
        ys.append(logit(p))
        print(f"{dt:3d}  {p:6.3f}  {logit(p):7.3f}")
xb, yb = sum(xs) / len(xs), sum(ys) / len(ys)
sxy = sum((x - xb) * (y - yb) for x, y in zip(xs, ys))
sxx = sum((x - xb) ** 2 for x in xs)
b = sxy / sxx
a = yb - b * xb
ss_tot = sum((y - yb) ** 2 for y in ys)
ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
print(f"ASC (a) = {a:.3f}, beta_t (b) = {b:.4f} per min, R^2 = {1 - ss_res / ss_tot:.3f}")
print(f"Median willingness: P=0.5 at dT = {-a / b:.1f} min")
min_per_dollar = beta_c / b  # $1 of fare is worth this many minutes
vot = 1 / min_per_dollar  # $ per minute = beta_t / beta_c
print(f"$1 fare = {min_per_dollar:.1f} min of extra travel")
print(f"Implied value of time = {vot:.3f} $/min = {vot * 60:.2f} $/h  (beta_t / beta_c)")

# ---------- Model C: disaggregate binary logit by MLE ----------
# y = 1 if would take direct bus at trunk fare; x = current journey time (min)
print("\n=== Model C: disaggregate logit, y = yes at trunk fare, x = current journey time ===")
X = [c["jt"] for c in clean]
Y = [1 if c["trk"] else 0 for c in clean]
b0, b1 = 0.0, 0.0
for _ in range(50):  # Newton-Raphson on the log-likelihood
    g0 = g1 = h00 = h01 = h11 = 0.0
    for x, y in zip(X, Y):
        p = 1 / (1 + math.exp(-(b0 + b1 * x)))
        w = p * (1 - p)
        g0 += y - p
        g1 += (y - p) * x
        h00 += w
        h01 += w * x
        h11 += w * x * x
    det = h00 * h11 - h01 ** 2
    d0 = (h11 * g0 - h01 * g1) / det
    d1 = (-h01 * g0 + h00 * g1) / det
    b0, b1 = b0 + d0, b1 + d1
    if abs(d0) + abs(d1) < 1e-9:
        break
ll = sum(y * math.log(1 / (1 + math.exp(-(b0 + b1 * x)))) +
         (1 - y) * math.log(1 - 1 / (1 + math.exp(-(b0 + b1 * x)))) for x, y in zip(X, Y))
pbar = sum(Y) / n
ll0 = n * (pbar * math.log(pbar) + (1 - pbar) * math.log(1 - pbar))
se1 = math.sqrt(h00 / det)
print(f"b0 = {b0:.3f}, b1 = {b1:.4f} (se {se1:.4f}, z = {b1 / se1:.2f})")
print(f"LL = {ll:.3f}, LL(const) = {ll0:.3f}, rho^2 = {1 - ll / ll0:.3f}")

# ---------- service-design inputs ----------
waits = sorted(c["wait"] for c in clean if c["wait"] is not None)
print("\n=== Service design inputs ===")
print(f"Max tolerated wait: median {waits[len(waits) // 2]:.0f} min "
      f"-> headway <= ~{2 * waits[len(waits) // 2]:.0f} min (avg wait = headway/2)")
from collections import Counter
for k, v in Counter(c["walk"] for c in clean).most_common():
    print(f"   walk: {k}: {v}")
