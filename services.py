"""Accès API-Football, Groq, et construction du pronostic."""
import asyncio
import logging
import time

import httpx

from models import (blend_probs, compute_elo, elo_probs, poisson_lambdas,
                    score_matrix, summarize, xg_lambdas)

log = logging.getLogger(__name__)
FINISHED = {"FT", "AET", "PEN"}


class ApiFootball:
    BASE = "https://v3.football.api-sports.io"

    def __init__(self, key: str):
        self.client = httpx.AsyncClient(headers={"x-apisports-key": key}, timeout=25)
        self._cache = {}
        self._sem = asyncio.Semaphore(3)

    async def _get(self, path, params, ttl):
        ck = (path, tuple(sorted(params.items())))
        hit = self._cache.get(ck)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        async with self._sem:
            r = await self.client.get(self.BASE + path, params=params)
        r.raise_for_status()
        data = r.json()
        if data.get("errors"):
            raise RuntimeError(f"API-Football : {data['errors']}")
        self._cache[ck] = (time.time(), data["response"])
        return data["response"]

    async def fixtures_by_date(self, date_str: str, tz: str):
        return await self._get("/fixtures", {"date": date_str, "timezone": tz}, 900)

    async def league_results(self, league: int, season: int):
        resp = await self._get("/fixtures", {"league": league, "season": season, "status": "FT"}, 6 * 3600)
        out = []
        for f in resp:
            gh, ga = f["goals"]["home"], f["goals"]["away"]
            if gh is None or ga is None:
                continue
            out.append({"date": f["fixture"]["date"], "home": f["teams"]["home"]["id"],
                        "away": f["teams"]["away"]["id"], "gh": gh, "ga": ga})
        out.sort(key=lambda m: m["date"])
        return out

    async def team_xg(self, team_id: int, n: int):
        """xG pour/contre des n derniers matchs. Repli sur les buts si xG indisponible."""
        last = await self._get("/fixtures", {"team": team_id, "last": n}, 6 * 3600)
        last = [f for f in last if f["fixture"]["status"]["short"] in FINISHED]

        async def one(f):
            home_id, away_id = f["teams"]["home"]["id"], f["teams"]["away"]["id"]
            opp = away_id if home_id == team_id else home_id
            try:
                stats = await self._get("/fixtures/statistics", {"fixture": f["fixture"]["id"]}, 7 * 86400)
            except Exception as e:  # quota, plan, etc.
                log.warning("stats indisponibles: %s", e)
                stats = []
            xg = {}
            for s in stats:
                for it in s.get("statistics", []):
                    if it["type"] == "expected_goals" and it["value"] is not None:
                        xg[s["team"]["id"]] = float(it["value"])
            if team_id in xg and opp in xg:
                return xg[team_id], xg[opp], True
            gh, ga = f["goals"]["home"] or 0, f["goals"]["away"] or 0
            return (gh, ga, False) if home_id == team_id else (ga, gh, False)

        return await asyncio.gather(*[one(f) for f in last])


class Groq:
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, key: str, model: str):
        self.key, self.model = key, model
        self.client = httpx.AsyncClient(timeout=30)

    async def comment(self, prompt: str) -> str:
        system = ("Tu es un analyste football. Réponds en français, en 80 mots maximum. "
                  "Base-toi UNIQUEMENT sur les chiffres fournis, n'invente aucun fait. "
                  "Termine par un pronostic clair (1/N/2 et, si pertinent, Over/Under 2.5 ou BTTS) "
                  "avec un niveau de confiance (faible/moyen/élevé).")
        try:
            r = await self.client.post(
                self.URL, headers={"Authorization": f"Bearer {self.key}"},
                json={"model": self.model, "temperature": 0.3, "max_tokens": 300,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": prompt}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            log.warning("Groq erreur: %s", e)
            return ""


async def build_prediction(api: ApiFootball, fx: dict, xg_n: int = 5) -> dict:
    league, season = fx["league_id"], fx["season"]
    hid, aid = fx["home_id"], fx["away_id"]

    matches = await api.league_results(league, season)
    xg_h, xg_a = await asyncio.gather(api.team_xg(hid, xg_n), api.team_xg(aid, xg_n))

    # 1) Elo
    elo = compute_elo(matches)
    r_h, r_a = elo[hid], elo[aid]
    p_elo = elo_probs(r_h, r_a)

    # 2) Poisson sur les buts
    lh_p, la_p = poisson_lambdas(matches, hid, aid)
    p_poisson = summarize(score_matrix(lh_p, la_p))

    # 3) xG
    xg = xg_lambdas(list(xg_h), list(xg_a))
    p_xg = None
    lh, la = lh_p, la_p
    if xg:
        lh_x, la_x, real_ratio = xg
        p_xg = summarize(score_matrix(lh_x, la_x))
        w_xg = 0.5 * real_ratio  # moins de poids si xG remplacé par les buts
        lh = (1 - w_xg) * lh_p + w_xg * lh_x
        la = (1 - w_xg) * la_p + w_xg * la_x

    # 4) Synthèse : Poisson combiné (buts + xG) 70 % / Elo 30 %
    combined = summarize(score_matrix(lh, la))
    final = blend_probs(combined, p_elo, 0.7)

    return {"elo": {"r_home": r_h, "r_away": r_a, **p_elo},
            "poisson": {"lh": lh_p, "la": la_p, **p_poisson},
            "xg": ({"lh": xg[0], "la": xg[1], "real": xg[2], **p_xg} if xg else None),
            "final": {**final, "lh": lh, "la": la, "over25": combined["over25"],
                      "btts": combined["btts"], "top_scores": combined["top_scores"]},
            "n_matches": len(matches)}
