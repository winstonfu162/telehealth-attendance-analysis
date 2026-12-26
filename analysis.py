#!/usr/bin/env python3
"""Analysis code for the paper

    Telehealth, Missed Visits, and Modeled Clinic Revenue in U.S. Primary Care
    A Meta-Analysis and Decision Model

Reproduce numerical results and check fixed regression targets. No manuscript parsing.
Run python analysis.py results then python figures.py results in the same directory.
Dependencies: Python 3.12+, NumPy, SciPy and Matplotlib (figures only).
Inputs include reported and reconstructed estimates, with assumptions below.
Repository: https://github.com/winstonfu162/telehealth-attendance-analysis
""" 
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

log = math.log
SEED = 20261225
DRAWS = 200_000


# ---------------------------------------------------------------- 1. Effect sizes
def ci_se(low, high):
    """Standard error of a log ratio from its 95% confidence interval."""
    return (log(high) - log(low)) / (2 * 1.959964)


def two_by_two(missed_tele, booked_tele, missed_office, booked_office):
    """Unadjusted log odds ratio and standard error from counts."""
    a, c = missed_tele, missed_office
    b, d = booked_tele - a, booked_office - c
    return log(a * d / (b * c)), math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)


def volume_average(log_ors, ses, volumes, rho=0.):
    """Average of two log odds ratios from one study, weighted by number of visits."""
    w = np.array(volumes, float) / sum(volumes)
    # Working correlation for two estimates sharing a comparator.
    x, y = w * np.asarray(ses)
    return float(w @ np.array(log_ors)), math.sqrt(x*x + y*y + 2*rho*x*y)


def mantel_haenszel(tables):
    """Stratified odds ratio with the Robins-Breslow-Greenland standard error.
    Each table is (missed, kept) by telehealth, then (missed, kept) in person."""
    r = s = pr = psqr = qs = 0
    for a, b, c, d in tables:
        n = a + b + c + d
        ri, si, p, q = a * d / n, b * c / n, (a + d) / n, (b + c) / n
        r += ri
        s += si
        pr += p * ri
        psqr += p * si + q * ri
        qs += q * si
    return log(r / s), math.sqrt(pr / (2 * r * r) + psqr / (2 * r * s) + qs / (2 * s * s))


def rr_to_or(rr, base):
    """Odds ratio that matches a risk ratio at a given in-person rate."""
    p1 = rr * base
    return p1 / (1 - p1) / (base / (1 - base))


# Primary care model estimates. Adjustment for Ojinnaka is unconfirmed in the abstract.
phoenix = [rr_to_or(x, .073) for x in (.68, .65, .71)]
MAIN_INPUTS = {
    # telephone 0.82 (0.81-0.83) and video 2.02 (1.95-2.08), period when telehealth was elective
    "Chen 2023, New York": volume_average([log(.82), log(2.02)], [ci_se(.81, .83), ci_se(1.95, 2.08)], [305197, 26232]),
    "Adepoju 2022, Texas": (log(.87), ci_se(.84, .89)),
    # risk ratio 0.68 (0.65-0.71), converted at the clinics' 7.3% in-person rate
    "Shah 2023, Phoenix": (log(phoenix[0]), ci_se(phoenix[1], phoenix[2])),
    # the paper prints the interval 0.515-0.857 only; its midpoint on the log scale is used
    "Kannenberg 2022, Milwaukee": ((log(.515) + log(.857)) / 2, ci_se(.515, .857)),
    # telephone 0.61 (0.55-0.68) and video 0.66 (0.54-0.80), weighted by share of visits
    "Sohail 2023, Alabama": volume_average([log(.61), log(.66)], [ci_se(.55, .68), ci_se(.54, .80)], [.210, .054]),
    # Sumarsono et al., Figure 2, primary care, all periods (95% CI 0.57–0.59)
    "Sumarsono 2023, Dallas": (log(.58), ci_se(.57, .59)),
    # children in a safety-net system, about 95% of visits in general pediatrics
    "Ojinnaka 2025, pediatrics": (log(.41), ci_se(.39, .44)),
    # behavioral health visits in a pediatric primary care clinic: odds ratio 4.05 (1.75-9.34), B = 1.398, SE = 0.427
    "Chakawa 2021, behavioral health": (1.398, .427),
}

# Count-based results from primary care, worked out from counts
COUNT_CANDIDATES = {
    "Klee 2023, rural Michigan": two_by_two(240, 2772, 307, 3832),
    "Hart 2022, FQHC": two_by_two(27, 143, 28, 123),
    "Bliss 2022, New York": two_by_two(14, 128, 10, 67),
    "Krysov 2025, Sacramento": two_by_two(5 + 5, 31 + 38, 9, 45),
    "Buis 2023, Michigan": two_by_two(1437, 1437 + 50241, 7287, 7287 + 74386),      # video only
    "Anastos-Wallen 2022, Philadelphia": mantel_haenszel([(3527, 69475, 16826, 92005),        # Black patients
                                                          (2192, 153874, 17034, 328451)]),  # all other patients
    # average monthly rates of 9% and 35% applied to all scheduled visits
    "Narwal-Kasmani 2023, Toledo": two_by_two(round(.09 * 6994), 6994, round(.35 * 15837), 15837),
    "Drerup 2021, one clinic": two_by_two(14, 186, 56, 155),
}

# Mixed clinics that include primary care (sensitivity analysis only). Ojinnaka 2024 (odds ratio 0.40) is
# left out, because it covers the same health system and dates as Ojinnaka 2025.
MIXED_CANDIDATES = {
    "Cummins 2024, Southeast": two_by_two(2262, 43688, 2874, 43688),  # groups matched one to one
    "Shao 2025, Southeast": volume_average([log(.50), log(.85)], [ci_se(.49, .51), ci_se(.84, .86)], [.054, .134]),
    "Amagai 2024, Illinois": (log(.37), ci_se(.35, .40)),
    "Li 2024, Galveston": two_by_two(56, 337, 1502, 4048),
}


# Keep the underlying estimates for audit, but omit critical-risk results from every synthesis.
# See Bias domains for S08, S09, S111, S113 and S125. None belongs to MAIN_INPUTS.
CRITICAL = ("Drerup ", "Narwal-Kasmani ", "Buis ", "Anastos-Wallen ", "Li ")
COUNTS = {k: v for k, v in COUNT_CANDIDATES.items() if not k.startswith(CRITICAL)}
MIXED = {k: v for k, v in MIXED_CANDIDATES.items() if not k.startswith(CRITICAL)}
assert (len(MAIN_INPUTS), len(COUNTS), len(MIXED)) == (8, 4, 3)
assert not any(k.startswith(CRITICAL) for k in MAIN_INPUTS)


# ---------------------------------------------------------------- 2. Random-effects model
def reml_tau2(y, v):
    """Between-study variance by restricted maximum likelihood."""
    def nll(t2):
        w = 1 / (v + t2)
        mu = (w * y).sum() / w.sum()
        return .5 * (np.log(v + t2).sum() + np.log(w.sum()) + (w * (y - mu) ** 2).sum())
    t2 = optimize.minimize_scalar(nll, bounds=(0, 10), method="bounded", options=dict(xatol=1e-12)).x
    return 0. if nll(0) <= nll(t2) else t2


def pool(effects):
    """Pooled odds ratio, Hartung-Knapp interval (variance factor not allowed below 1) and
    95% prediction interval with k - 2 degrees of freedom."""
    y = np.array([e[0] for e in effects])
    v = np.array([e[1] ** 2 for e in effects])
    k = len(y)
    t2 = reml_tau2(y, v)
    w = 1 / (v + t2)
    mu = (w * y).sum() / w.sum()
    q = max(1, (w * (y - mu) ** 2).sum() / (k - 1))
    se = math.sqrt(q / w.sum())
    t_ci, t_pi = stats.t.ppf(.975, k - 1), stats.t.ppf(.975, k - 2)
    spread = math.sqrt(t2 + se ** 2)
    w0 = 1 / v
    typical = (k - 1) * w0.sum() / (w0.sum() ** 2 - (w0 ** 2).sum())
    return dict(k=k, OR=math.exp(mu), low=math.exp(mu - t_ci * se), high=math.exp(mu + t_ci * se),
                pi_low=math.exp(mu - t_pi * spread), pi_high=math.exp(mu + t_pi * spread),
                tau2=t2, I2=100 * t2 / (t2 + typical), p=2 * stats.t.sf(abs(mu / se), k - 1), mu=mu, se=se, spread=spread)


def without(*names):
    return [v for k, v in MAIN_INPUTS.items() if not k.startswith(names)]


def replaced(name, value):
    return [value if k.startswith(name) else v for k, v in MAIN_INPUTS.items()]


main = pool(MAIN_INPUTS.values())
POOLED = {
    "Main analysis": main,
    # Fig. 3 prints incompatible bounds. Retain the assumed SE only for this stress test.
    "Dallas, later period only": pool(replaced("Sumarsono", (log(.76), .02))),
    "Dallas, standard error 0.10": pool(replaced("Sumarsono", (log(.58), .10))),
    "New York, telephone only": pool(replaced("Chen", (log(.82), ci_se(.81, .83)))),
    "Count-based results added": pool([*MAIN_INPUTS.values(), *COUNTS.values()]),
    "Mixed clinics added": pool([*MAIN_INPUTS.values(), *MIXED.values()]),
    "All 15 comparisons": pool([*MAIN_INPUTS.values(), *COUNTS.values(), *MIXED.values()]),
    "Count-based results alone": pool(COUNTS.values()),
    "Without the two before-after studies": pool(without("Kannenberg", "Chakawa")),
    "Chakawa, matched sample (6.85)": pool(replaced("Chakawa", (1.92, .67))),
}
LEAVE_ONE_OUT = {f"Without {n}": pool(without(n.split()[0])) for n in MAIN_INPUTS}


def new_rate(base, odds_ratio):
    """No-show rate after an odds ratio is applied to a base rate, equation (3)."""
    odds = base / (1 - base) * odds_ratio
    return odds / (1 + odds)


# ---------------------------------------------------------------- 3. Clinic model
OR = .742                                             # pooled odds ratio, as used in the model
MEDICARE = .385 / (.385 + .409) * 95.19 + .409 / (.385 + .409) * 135.61   # 99213 and 99214 by share of visits
MIX = .55 * 1.47 + .29 + .13 * .69 + .03 * .5        # commercial, Medicare, Medicaid, self-pay
PAY_INDEPENDENT = MIX * MEDICARE * .95                # 95% of the allowed amount is collected
SUPPORT = 68000 / 2080 * 5 / 60                       # five minutes of a support worker per telehealth booking
FIXED = 3 * 35 + 200                                  # three software licenses plus upkeep (upkeep assumed)


def no_parity(commercial, medicaid):
    """Payment ratio over all payers when commercial plans and Medicaid pay telehealth less."""
    return (.55 * 1.47 * commercial + .29 + .13 * .69 * medicaid + .03 * .5) / MIX


def fqhc(full_rate):
    """In-person payment and telehealth payment ratio for a federally qualified health center:
    5% Medicare, 43% Medicaid, 19% private, 33% uninsured (assumed $30 before the 95% collection rate)."""
    medicaid = 207.72 if full_rate else .69 * MEDICARE
    office = (.48 * 207.72 + .19 * MEDICARE + .33 * 30) * .95
    tele = (.05 * 97.53 + .43 * medicaid + .19 * MEDICARE + .33 * 30) * .95
    return office, tele / office


BASE = dict(slots=1000., base=.15, share=.20, video=.60, or_video=OR, or_audio=OR, pay=PAY_INDEPENDENT,
            ratio_video=1., ratio_audio=1., rebooked=.25, variable=14.15, saved=2.92, support=SUPPORT,
            fixed=FIXED, setup=7500., added=0., lost=0., ancillary=0., ancillary_tele=.49)
FQHC_FULL, FQHC_LOW = fqhc(True), fqhc(False)
SETTINGS = {
    "Independent, equal payment": {},
    "Independent, no parity": dict(ratio_video=no_parity(.85, 1), ratio_audio=no_parity(.70, .85)),
    "FQHC, full Medicaid rate": dict(base=.187, video=.35, pay=FQHC_FULL[0], ratio_video=FQHC_FULL[1], ratio_audio=FQHC_FULL[1]),
    "FQHC, below full Medicaid rate": dict(base=.187, video=.35, pay=FQHC_LOW[0], ratio_video=FQHC_LOW[1], ratio_audio=FQHC_LOW[1]),
}
EQUAL, NO_PARITY, FQHC_1, FQHC_2 = SETTINGS


def clinic(**changes):
    """Monthly change against the same clinic with every visit in person, equations (3) to (5)."""
    x = {**BASE, **changes}
    office = x["slots"] * (1 - x["share"])
    tele = x["slots"] * x["share"] * (1 + x["added"] - x["lost"])
    video, audio = tele * x["video"], tele * (1 - x["video"])
    p_video, p_audio = new_rate(x["base"], x["or_video"]), new_rate(x["base"], x["or_audio"])

    def paid(n, p):
        return n * (1 - p * (1 - x["rebooked"]))
    before, v_office = paid(x["slots"], x["base"]), paid(office, x["base"])
    v_video, v_audio = paid(video, p_video), paid(audio, p_audio)
    office_income = x["pay"] + x["ancillary"]
    revenue = (v_office * office_income + v_video * (x["pay"] * x["ratio_video"] + x["ancillary"] * x["ancillary_tele"])
               + v_audio * (x["pay"] * x["ratio_audio"] + x["ancillary"] * x["ancillary_tele"]) - before * office_income)
    variable = (v_office * x["variable"] + (v_video + v_audio) * np.maximum(0, x["variable"] - x["saved"]) - before * x["variable"])
    program = np.where(np.asarray(x["share"]) > 0, x["support"] * tele + x["fixed"], 0)
    net = revenue - variable - program
    missed = office * x["base"] + video * p_video + audio * p_audio
    return dict(no_show=missed / (office + tele), missed=missed, revenue=revenue, net=net,
                year1=12 * net - np.where(np.asarray(x["share"]) > 0, x["setup"], 0.), later=12 * net)


def net(**changes):
    return float(clinic(**changes)["net"])


ONE_WAY = [
    ("Payment ratio 0.71", dict(ratio_video=.71, ratio_audio=.71), {}),
    ("Private + Medicaid cuts", SETTINGS[NO_PARITY], {}),
    ("Program cost high / none", dict(fixed=3 * 300 + 500, support=3 * SUPPORT), dict(fixed=0, support=0)),
    ("Savings $0 / $14.15", dict(saved=0), dict(saved=14.15)),
    ("10% of slots lost to long visits", dict(lost=.10), {}),
    ("10% added visits", {}, dict(added=.10)),
    ("Odds ratio 2.48 / 0.22", dict(or_video=main["pi_high"], or_audio=main["pi_high"]), dict(or_video=main["pi_low"], or_audio=main["pi_low"])),
    ("New York result: video worse", dict(or_video=2.02, or_audio=.82), {}),
    ("Telehealth share 10% / 60%", dict(share=.10), dict(share=.60)),
    ("$10 ancillary income", dict(ancillary=10), {}),
    ("Base no-show 7.8% / 26.5%", dict(base=.078), dict(base=.265)),
    ("Recovered anyway 50% / 0%", dict(rebooked=.5), dict(rebooked=0)),
]


# ---------------------------------------------------------------- 4. Uncertainty
def simulate(name, rng):
    """Draw the uncertain inputs for one payment setting and run the model on each draw."""
    setting, health_center = SETTINGS[name], name.startswith("FQHC")

    def beta(mean, sd):
        c = mean * (1 - mean) / sd ** 2 - 1
        return rng.beta(mean * c, (1 - mean) * c, DRAWS)

    def gamma(mean, cv):
        return rng.gamma(1 / cv ** 2, mean * cv ** 2, DRAWS)
    # odds ratio in a new clinic: t distribution with k - 2 degrees of freedom around the pooled value
    ratio = np.exp(main["mu"] + stats.t.rvs(main["k"] - 2, size=DRAWS, random_state=rng) * main["spread"])
    x = dict(base=beta(.187 if health_center else .15, .045), or_video=ratio, or_audio=ratio, rebooked=beta(.25, .10),
             video=rng.uniform(.30, .40, DRAWS) if health_center else rng.uniform(.40, .70, DRAWS),
             pay=setting.get("pay", PAY_INDEPENDENT) * gamma(1, .10), variable=gamma(14.15, .2), saved=gamma(2.92, .5),
             support=gamma(SUPPORT, .5), fixed=gamma(FIXED, .5), setup=gamma(7500, .5))
    if name == NO_PARITY:
        cv, ca, md = rng.uniform(.70, 1, DRAWS), rng.uniform(.55, .85, DRAWS), rng.uniform(.70, 1, DRAWS)
        x["ratio_video"], x["ratio_audio"] = no_parity(cv, 1), no_parity(ca, md)
    if health_center:
        x["ratio_video"] = x["ratio_audio"] = setting["ratio_video"]
    y = clinic(**x)
    return y["net"], y["year1"]


# ---------------------------------------------------------------- 5. Strategies
def spread_for_auc(mean, auc):
    """Spread of a beta distribution of patient risk whose ranking has the wanted AUC."""
    grid = np.linspace(0, 1, 20001)

    def area(z):
        a, b = mean * math.exp(z), (1 - mean) * math.exp(z)
        shows, misses = stats.beta.cdf(grid, a, b + 1), np.diff(stats.beta.cdf(grid, a + 1, b))
        return float((misses * (shows[1:] + shows[:-1]) / 2).sum())
    return math.exp(optimize.brentq(lambda z: area(z) - auc, -3, 8))


def targeted(name, auc, share=.20, n=2_000_000):
    """Move the riskiest fifth of patients to telehealth; the odds ratio is applied to each patient."""
    s = {**BASE, **SETTINGS[name]}
    c = spread_for_auc(s["base"], auc)
    risk = np.sort(np.random.default_rng(7).beta(s["base"] * c, (1 - s["base"]) * c, n))
    # Expected random assignment integrates over the same empirical distribution.
    if not 0 < share <= 1:
        raise ValueError("share must be in (0,1]")
    def compare(group):
        before = group.mean()
        after = (OR * group / (1 + (OR-1)*group)).mean()
        count = s["slots"]*share
        avoided = count*(before-after)
        paid = count*(1-(1-s["rebooked"])*after)
        ratio = s["video"]*s["ratio_video"]+(1-s["video"])*s["ratio_audio"]
        gain = (avoided*(1-s["rebooked"])*(s["pay"]-s["variable"])
                + paid*(s["pay"]*(ratio-1)+min(s["saved"],s["variable"]))
                - count*s["support"]-s["fixed"])
        return dict(risk=float(before), averted=float(avoided), net=float(gain))
    moved = compare(risk[-max(1,round(n*share)):])
    moved["random"] = compare(risk)
    return moved


def thresholds(name):
    x = {**BASE, **SETTINGS[name]}
    n = x["slots"]*x["share"]
    r = x["video"]*x["ratio_video"]+(1-x["video"])*x["ratio_audio"]
    unit = x["pay"]*r-max(0,x["variable"]-x["saved"])
    z = 1-x["rebooked"]
    due = n*(1-x["base"]*z)*(x["pay"]-x["variable"])+x["fixed"]+n*x["support"]
    def cut(extra):
        return 100*((due+extra)/(n*unit)-(1-x["base"]*z))/z
    return cut(0),cut(x["setup"]/12)


def sensitivity():
    def both(x,y):
        return pool([x if key.startswith("Chen") else y if key.startswith("Sohail") else e for key,e in MAIN_INPUTS.items()])
    phone = [(log(.82),ci_se(.81,.83)),(log(.61),ci_se(.55,.68))]
    video = [(log(2.02),ci_se(1.95,2.08)),(log(.66),ci_se(.54,.80))]
    tests = {"Telephone substitutions":both(*phone), "Video substitutions":both(*video),
             "Omit two blends":pool(without("Chen","Sohail")),
             "Omit Phoenix, Milwaukee and Dallas":pool(without("Shah","Kannenberg","Sumarsono")),
             "Omit Texas and behavioral health":pool(without("Adepoju","Chakawa"))}
    for rho in (.5,.9):
        def blend(i,w):
            return volume_average(*zip(phone[i],video[i]),w,rho)
        base = [blend(0,[305197,26232]) if k.startswith("Chen") else blend(1,[.210,.054]) if k.startswith("Sohail") else e for k,e in MAIN_INPUTS.items()]
        tests[f"Shared comparator correlation {rho}"] = pool(base)
        mix = [volume_average([log(.50),log(.85)],[ci_se(.49,.51),ci_se(.84,.86)],[.054,.134],rho) if k.startswith("Shao") else e for k,e in MIXED.items()]
        tests[f"Mixed extension correlation {rho}"] = pool(base+mix)
    return tests


def standby(name, points=.06, displaced=.25):
    """Completed standby visits by telehealth: 75.2% to 81.2% of slots used, a quarter of which would have come anyway."""
    s = {**BASE, **SETTINGS[name]}
    n, r = s["slots"] * points, s["video"] * s["ratio_video"] + (1 - s["video"]) * s["ratio_audio"]
    return n * (1-displaced) * (s["pay"] * r - max(0, s["variable"] - s["saved"])) - n * s["support"] - s["fixed"]


def arrival_sensitivity(name, difference=.024):
    """Shah et al. Table 2. Arrival difference per booking, with no second recovery discount."""
    s = {**BASE, **SETTINGS[name]}
    return .20 * s["slots"] * (difference * (s["pay"] - s["variable"]) - s["support"])


def reminder_calls(name, cut, share=.20):
    """Staff call the riskiest fifth of patients (200 of 1,000) and cut their no-show rate by `cut`."""
    s = {**BASE, **SETTINGS[name]}
    calls = share * s["slots"]
    return calls * (cut * (1-s["rebooked"]) * (s["pay"] - s["variable"]) - s["support"])


# ---------------------------------------------------------------- 6. Run everything
def money(x):
    return f"{'+' if x >= 0 else '-'}${abs(x):,.0f}"


def check_identifiers(log, audit):
    """Check the follow-up against the screening log without changing eligibility."""
    records = {v:k[1:] for k,v in log.items() if k.startswith("A") and v.isdigit()}
    reviewed = {v:k[1:] for k,v in audit.items() if k.startswith("A") and v.isdigit()}
    counts = [0, 0, 0]
    for number, row in reviewed.items():
        original = records[number]
        for src, dest in zip("BCD", "DEF"):
            if audit.get(src+row, "") != log.get(dest+original, ""):
                raise ValueError(f"Identifier audit mismatch for record {number}, column {dest}")
        category = 0 if audit.get("C"+row) else 1 if audit.get("F"+row) else 2
        counts[category] += 1
    if counts != [22, 32, 1]:
        raise ValueError(f"Check manuscript DOI, alternate link and unresolved counts: {counts}")
    if not log["G"+records["1146"]].startswith("Awaiting"):
        raise ValueError("Reconcile Kizza eligibility with the manuscript before regenerating Fig. 1.")


def main_run(folder):
    folder.mkdir(parents=True, exist_ok=True)

    def save(name, header, rows):
        with open(folder / name, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([header, *rows])
    check = []

    def expect(what, value, printed):
        check.append((what, value, printed, "match" if value == printed else "DIFFERENT"))

    print("POOLED ODDS RATIOS")
    rows = [(n, r["k"], *(round(r[c], 4) for c in ("OR", "low", "high", "pi_low", "pi_high", "tau2", "I2", "p")))
            for n, r in {**POOLED, **LEAVE_ONE_OUT, **sensitivity()}.items()]
    save("pooled.csv", ["analysis", "studies", "odds_ratio", "ci_low", "ci_high", "pi_low", "pi_high", "tau2", "I2_percent", "p"], rows)
    for r in rows:
        print(f"  {r[0]:44s} k={r[1]:2d}  {r[2]:.3f} ({r[3]:.3f} to {r[4]:.3f})  prediction {r[5]:.3f} to {r[6]:.3f}")
    def shown(r):
        return f"{r['OR']:.2f} ({r['low']:.2f} to {r['high']:.2f}); {r['pi_low']:.2f} to {r['pi_high']:.2f}"
    for n, text in (("Main analysis", "0.74 (0.46 to 1.18); 0.22 to 2.48"), ("Without the two before-after studies", "0.65 (0.48 to 0.88); 0.28 to 1.52"),
                    ("Dallas, later period only", "0.77 (0.49 to 1.21); 0.24 to 2.46"), ("New York, telephone only", "0.73 (0.46 to 1.16); 0.23 to 2.38"),
                    ("Count-based results added", "0.76 (0.56 to 1.02); 0.31 to 1.81"), ("Mixed clinics added", "0.69 (0.49 to 0.96); 0.26 to 1.82"),
                    ("All 15 comparisons", "0.71 (0.56 to 0.92); 0.31 to 1.66")):
        expect(n + ", interval and prediction interval", shown(POOLED[n]), text)
    for n, text in (("Without Chakawa 2021, behavioral health", "0.65 (0.51 to 0.83); 0.32 to 1.34"), ("Without Ojinnaka 2025, pediatrics", "0.79 (0.50 to 1.25); 0.28 to 2.23")):
        expect(n + ", interval and prediction interval", shown(LEAVE_ONE_OUT[n]), text)
    rest, (y, se) = LEAVE_ONE_OUT["Without Chakawa 2021, behavioral health"], MAIN_INPUTS["Chakawa 2021, behavioral health"]
    expect("Studentized residual of the outlier", f"{(y - rest['mu']) / math.sqrt(se ** 2 + rest['tau2'] + rest['se'] ** 2):.1f}", "3.6")
    others = [r for n, r in LEAVE_ONE_OUT.items() if "Chakawa" not in n]
    expect("Leaving out any other study, range", f"{min(r['OR'] for r in others):.2f} to {max(r['OR'] for r in others):.2f}", "0.74 to 0.79")
    expect("Those intervals all cross 1", str(all(r["low"] < 1 < r["high"] for r in others)), "True")
    favor = [math.exp(y) for y, _ in MAIN_INPUTS.values() if y < 0]
    expect("Main estimates below 1, count and range", f"{len(favor)} of {len(MAIN_INPUTS)}, {min(favor):.2f} to {max(favor):.2f}", "7 of 8, 0.41 to 0.88")
    expect("Dallas stress test, standard error of 0.10", f"{POOLED['Dallas, standard error 0.10']['OR']:.2f}", "0.74")
    expect("I squared", f"{main['I2']:.1f}%", "99.9%")
    expect("Telehealth rate at a 15% baseline", f"{100 * new_rate(.15, main['OR']):.1f}%", "11.6%")
    for what, o, printed in (("Cut at a 15% baseline", main["OR"], "3.4"), ("Cut, best end of the interval", main["low"], "7.4"), ("Rise, worst end of the interval", main["high"], "-2.3")):
        expect(what, f"{100 * (.15 - new_rate(.15, o)):.1f}", printed)

    print("\nCLINIC MODEL: change per month in a clinic with 1,000 appointments")
    expect("Payment per visit, independent", f"${PAY_INDEPENDENT:.2f}", "$132.61")
    expect("Payment per visit, FQHC", f"${FQHC_FULL[0]:.2f}", "$125.07")
    expect("Support per telehealth booking", f"${SUPPORT:.2f}", "$2.72")
    expect("Fixed program cost", f"${FIXED}", "$305")
    printed = {EQUAL: ("+$681", "+$291", "-$4,003", "+$2,677"), NO_PARITY: ("-$2,845", "-$3,234", "-$46,312", "-$14,952"),
               FQHC_1: ("-$159", "-$576", "-$14,417", "-$1,662"), FQHC_2: ("-$9,450", "-$9,867", "-$125,901", "-$48,114")}
    rows = []
    for name, s in SETTINGS.items():
        for label, share in (("Hybrid, 20% telehealth", .20), ("All telehealth", 1.)):
            r = {k: float(v) for k, v in clinic(**s, share=share).items()}
            rows.append((name, label, round(r["no_show"], 5), *(round(r[c], 2) for c in ("revenue", "net", "year1", "later"))))
            print(f"  {name:28s} {label:23s} no-show {100 * r['no_show']:.2f}%  revenue {money(r['revenue']):>9s}  contribution {money(r['net']):>9s}  year 1 {money(r['year1']):>10s}")
            if share < 1:
                for what, c, p in zip(("revenue", "contribution", "year 1 net"), ("revenue", "net", "year1"), printed[name]):
                    expect(f"{name}, hybrid {what}", money(r[c]), p)
            else:
                expect(f"{name}, all telehealth contribution", money(r["net"]), printed[name][3])
    save("scenarios.csv", ["setting", "scenario", "clinic_no_show", "revenue_change", "contribution_change", "year1_net", "later_year_net"], rows)
    hybrid = clinic()
    expect("Hybrid no-show rate", f"{100 * float(hybrid['no_show']):.1f}%", "14.3%")
    expect("Clinic-wide cut in the hybrid", f"{100 * (.15 - float(hybrid['no_show'])):.1f}", "0.7")
    expect("Months to recover set-up cost", f"{7500 / net():.0f}", "26")
    expect("Break-even odds ratio", f"{optimize.brentq(lambda o: net(or_video=o, or_audio=o), .1, 2):.2f}", "0.86")
    expect("Break-even payment ratio", f"{optimize.brentq(lambda r: net(ratio_video=r, ratio_audio=r), .5, 1.2):.3f}", "0.988")
    expect("No parity, telehealth never missed", money(net(**SETTINGS[NO_PARITY], or_video=1e-9, or_audio=1e-9)), "-$1,462")
    for cut, p in ((.02, "$1,989"), (.05, "$4,973"), (.10, "$9,945"), (.15, "$14,918")):
        expect(f"Clinic-wide cut of {100 * cut:.0f} points, revenue", f"${BASE["slots"] * cut * (1-BASE["rebooked"]) * PAY_INDEPENDENT:,.0f}", p)

    print("\nONE-WAY TESTS: hybrid, independent practice, equal payment")
    rows = [(n, round(net(**a), 2), round(net(**b), 2)) for n, a, b in ONE_WAY]
    save("one_way.csv", ["input", "worse_value", "better_value"], rows)
    for n, a, b in rows:
        print(f"  {n:34s} {money(a):>8s} to {money(b):>8s}")
    expect("Every telehealth visit paid at 0.71", money(rows[0][1]), "-$6,732")
    expect("Two strongest inputs in one-way tests", "; ".join(r[0] for r in sorted(rows, key=lambda r: r[1] - r[2])[:2]), "Payment ratio 0.71; Odds ratio 2.48 / 0.22")

    print(f"\nUNCERTAINTY: {DRAWS:,} draws in each setting, seed {SEED}")
    rng, rows = np.random.default_rng(SEED), []
    share_gain = {EQUAL: ("58%", "34%"), NO_PARITY: ("1%", "<1%"), FQHC_1: ("26%", "12%"), FQHC_2: ("0%", "0%")}
    for name in SETTINGS:
        n, y1 = simulate(name, rng)
        q = np.percentile(n, [2.5, 25, 50, 75, 97.5])
        rows.append((name, *(round(float(v), 1) for v in q), round(float((n > 0).mean()), 4), round(float((y1 > 0).mean()), 4)))
        print(f"  {name:28s} median {money(q[2]):>8s} (95% {money(q[0])} to {money(q[4])})  gain in {100 * (n > 0).mean():.1f}% of draws, first year {100 * (y1 > 0).mean():.1f}%")
        expect(f"{name}, share of draws with a gain", f"{100 * (n > 0).mean():.0f}%", share_gain[name][0])
        expect(f"{name}, share with a first-year gain", ("<1%" if 0 < (y1 > 0).mean() < .005 else f"{100 * (y1 > 0).mean():.0f}%"), share_gain[name][1])
    save("uncertainty.csv", ["setting", "p2_5", "p25", "median", "p75", "p97_5", "share_with_gain", "share_with_year1_gain"], rows)

    print("\nSTRATEGIES: contribution per month")
    rows = []
    additional = []
    assert clinic(share=0)["year1"] == 0 and net(saved=23.85)==net(saved=14.15)
    for name in SETTINGS:
        t85, t80, s, lo, hi = targeted(name, .85), targeted(name, .80), standby(name), reminder_calls(name, .03), reminder_calls(name, .064)
        rows.append((name, round(t85["random"]["net"], 1), round(t85["net"], 1), round(t85["averted"], 1), round(t80["net"], 1), round(t80["averted"], 1), round(s, 1), round(lo, 1), round(hi, 1)))
        print(f"  {name:28s} any patient {money(rows[-1][1]):>8s}  riskiest fifth {money(t85['net']):>8s}  standby pool {money(s):>8s}  calls {money(lo)} to {money(hi)}")
        cuts = thresholds(name)
        for cut,target in zip(cuts,(0,625)):
            base = SETTINGS[name].get("base",BASE["base"])
            p = base-cut/100
            if 0<=p<1:
                o=p*(1-base)/(base*(1-p))
                assert abs(net(**SETTINGS[name],or_video=o,or_audio=o)-target)<1e-6
        assert t85["averted"]>t85["random"]["averted"]
        additional.append([name,*cuts,t85["random"]["averted"],t80["random"]["averted"],t80["random"]["net"],*[standby(name,z) for z in (0,.01,.03,.06)],arrival_sensitivity(name)])
        if name == EQUAL:
            expect("Average risk of the riskiest fifth, AUC 0.85", f"{100 * t85['risk']:.0f}%", "45%")
            expect("Missed visits averted, riskiest fifth", f"{t85['averted']:.1f}", "13.3")
            expect("Missed visits averted, any patient", f"{t85['random']['averted']:.1f}", "5.4")
            expect("Contribution, AUC 0.85", money(t85["net"]), "+$745")
            expect("Contribution, AUC 0.80", money(t80["net"]), "+$743")
            expect("Missed visits averted, AUC 0.80", f"{t80['averted']:.1f}", "13.0")
        if name == NO_PARITY:
            expect("Riskiest fifth without parity", money(t85["net"]), "-$2,008")
    assert round(arrival_sensitivity(EQUAL), 2) == 23.71
    save("strategy_checks.csv",["setting","monthly_cut_pp","year1_cut_pp","random85_averted","random80_averted","random80_net","standby0","standby1","standby3","standby6","calls_arrival_gain_2_4pp"],additional)
    save("strategies.csv", ["setting", "hybrid_any_patient", "hybrid_riskiest_fifth_auc85", "averted_auc85", "hybrid_riskiest_fifth_auc80", "averted_auc80", "standby_pool", "calls_3_points", "calls_6_4_points"], rows)
    pools, calls = [r[6] for r in rows], [c for r in rows for c in r[7:]]
    expect("Standby pool, lowest and highest", f"{money(min(pools))} to {money(max(pools))}", "+$2,072 to +$4,993")
    expect("Standby pool as a share of a support position", f"{12 * min(pools) / 68000:.1f} to {12 * max(pools) / 68000:.1f}", "0.4 to 0.9")
    expect("Reminder calls, lowest and highest", f"{money(min(calls))} to {money(max(calls))}", "-$46 to +$592")
    save("paper_check.csv", ["result", "computed", "regression_target", "status"], check)
    bad = [c for c in check if c[3] != "match"]
    print(f"\n{len(check) - len(bad)} of {len(check)} results match fixed targets.")
    for c in bad:
        print("  differs:", c)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main_run(Path(sys.argv[1] if len(sys.argv) > 1 else "analysis_output")) else 0)
