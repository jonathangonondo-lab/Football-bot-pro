"""Modèles statistiques : Elo, Poisson (buts) et xG."""
import math
from collections import defaultdict

MAX_GOALS = 8
DEFAULT_HOME_AVG = 1.45
DEFAULT_AWAY_AVG = 1.15


# ---------- Poisson ----------
def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam**k / math.factorial(k)


def score_matrix(lh: float, la: float):
    return [[poisson_pmf(i, lh) * poisson_pmf(j, la) for j in range(MAX_GOALS + 1)]
            for i in range(MAX_GOALS + 1)]


def summarize(matrix) -> dict:
    home = draw = away = over25 = btts = total = 0.0
    scores = []
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            total += p
            if i > j:
                home += p
            elif i == j:
                draw += p
            else:
                away += p
            if i + j > 2:
                over25 += p
            if i > 0 and j > 0:
                btts += p
            scores.append((f"{i}-{j}", p))
    scores.sort(key=lambda x: x[1], reverse=True)
    return {
        "home": home / total, "draw": draw / total, "away": away / total,
        "over25": over25 / total, "btts": btts / total,
        "top_scores": [(s, p / total) for s, p in scores[:3]],
    }


def poisson_lambdas(matches, home_id, away_id):
    """Forces d'attaque/défense (modèle de Maher) calculées sur les matchs de la ligue.
    matches : liste de dicts {home, away, gh, ga}"""
    if len(matches) < 10:
        return DEFAULT_HOME_AVG, DEFAULT_AWAY_AVG
    n = len(matches)
    avg_h = sum(m["gh"] for m in matches) / n
    avg_a = sum(m["ga"] for m in matches) / n

    def team_stats(team_id, side):
        gf = ga = c = 0
        for m in matches:
            if side == "home" and m["home"] == team_id:
                gf += m["gh"]; ga += m["ga"]; c += 1
            elif side == "away" and m["away"] == team_id:
                gf += m["ga"]; ga += m["gh"]; c += 1
        return gf, ga, c

    def strength(value, ref, c, k=5):
        # régression vers 1 quand l'échantillon est petit
        raw = value / ref if ref else 1
        w = c / (c + k)
        return w * raw + (1 - w)

    gf_h, ga_h, c_h = team_stats(home_id, "home")
    gf_a, ga_a, c_a = team_stats(away_id, "away")
    att_h = strength(gf_h / c_h, avg_h, c_h) if c_h else 1
    def_h = strength(ga_h / c_h, avg_a, c_h) if c_h else 1
    att_a = strength(gf_a / c_a, avg_a, c_a) if c_a else 1
    def_a = strength(ga_a / c_a, avg_h, c_a) if c_a else 1
    return att_h * def_a * avg_h, att_a * def_h * avg_a


# ---------- xG ----------
def xg_lambdas(home_hist, away_hist):
    """home_hist / away_hist : liste de (xg_pour, xg_contre, est_xg_reel).
    Retourne (lambda_dom, lambda_ext, ratio_xg_reel) ou None."""
    if not home_hist or not away_hist:
        return None
    avg = lambda vals: sum(vals) / len(vals)
    h_for, h_ag = avg([x[0] for x in home_hist]), avg([x[1] for x in home_hist])
    a_for, a_ag = avg([x[0] for x in away_hist]), avg([x[1] for x in away_hist])
    lh = (h_for + a_ag) / 2
    la = (a_for + h_ag) / 2
    allh = home_hist + away_hist
    real_ratio = sum(1 for x in allh if x[2]) / len(allh)
    return max(lh, 0.2), max(la, 0.2), real_ratio


# ---------- Elo ----------
def compute_elo(matches, k=20, home_adv=65, base=1500):
    """matches triés par date."""
    r = defaultdict(lambda: float(base))
    for m in matches:
        h, a = m["home"], m["away"]
        dr = r[h] + home_adv - r[a]
        e = 1 / (1 + 10 ** (-dr / 400))
        s = 1.0 if m["gh"] > m["ga"] else 0.5 if m["gh"] == m["ga"] else 0.0
        gd = abs(m["gh"] - m["ga"])
        mult = 1 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        delta = k * mult * (s - e)
        r[h] += delta
        r[a] -= delta
    return r


def elo_probs(r_home, r_away, home_adv=65):
    dr = r_home + home_adv - r_away
    e = 1 / (1 + 10 ** (-dr / 400))
    draw = 0.28 * math.exp(-((dr / 450) ** 2))
    home = max(e - draw / 2, 0.01)
    away = max(1 - e - draw / 2, 0.01)
    s = home + draw + away
    return {"home": home / s, "draw": draw / s, "away": away / s}


def blend_probs(a: dict, b: dict, w_a: float) -> dict:
    return {k: w_a * a[k] + (1 - w_a) * b[k] for k in ("home", "draw", "away")}
