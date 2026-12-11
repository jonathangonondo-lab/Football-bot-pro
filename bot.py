import html
import logging
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler,
                          ContextTypes)

from services import ApiFootball, Groq, build_prediction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("bot")

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
API_FOOTBALL_KEY = os.environ["API_FOOTBALL_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
TZ = os.environ.get("TZ_NAME", "Europe/Paris")
XG_LAST_N = int(os.environ.get("XG_LAST_N", "5"))

# id API-Football -> nom (modifiable)
LEAGUES = {
    39: "Premier League", 61: "Ligue 1", 62: "Ligue 2", 140: "La Liga",
    135: "Serie A", 78: "Bundesliga", 2: "Ligue des Champions", 3: "Europa League",
}

api = ApiFootball(API_FOOTBALL_KEY)
groq = Groq(GROQ_API_KEY, GROQ_MODEL)
pct = lambda x: f"{x * 100:.0f}%"


async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 Bot de pronostics foot (Elo + Poisson + xG).\n\n"
        "/matchs – matchs du jour\n"
        "/demain – matchs de demain\n\n"
        "Choisis un match pour obtenir l'analyse.")


async def _list_matches(update: Update, ctx: ContextTypes.DEFAULT_TYPE, day_offset: int):
    from datetime import timedelta
    day = (datetime.now(ZoneInfo(TZ)) + timedelta(days=day_offset)).strftime("%Y-%m-%d")
    msg = await update.message.reply_text("🔎 Recherche des matchs…")
    try:
        fixtures = await api.fixtures_by_date(day, TZ)
    except Exception as e:
        await msg.edit_text(f"❌ Erreur API-Football : {e}")
        return
    store = ctx.bot_data.setdefault("fx", {})
    rows = []
    for f in sorted(fixtures, key=lambda f: f["fixture"]["timestamp"]):
        lid = f["league"]["id"]
        if lid not in LEAGUES or f["fixture"]["status"]["short"] not in ("NS", "TBD"):
            continue
        fid = f["fixture"]["id"]
        store[fid] = {"league_id": lid, "season": f["league"]["season"],
                      "league": LEAGUES[lid], "home_id": f["teams"]["home"]["id"],
                      "away_id": f["teams"]["away"]["id"],
                      "home": f["teams"]["home"]["name"], "away": f["teams"]["away"]["name"]}
        t = datetime.fromtimestamp(f["fixture"]["timestamp"], ZoneInfo(TZ)).strftime("%H:%M")
        rows.append([InlineKeyboardButton(f"{t} {store[fid]['home']} - {store[fid]['away']}",
                                          callback_data=f"p:{fid}")])
    if not rows:
        await msg.edit_text("Aucun match à venir pour les championnats suivis ce jour-là.")
        return
    await msg.edit_text(f"📅 Matchs du {day} :", reply_markup=InlineKeyboardMarkup(rows[:40]))


async def matchs(update, ctx):
    await _list_matches(update, ctx, 0)


async def demain(update, ctx):
    await _list_matches(update, ctx, 1)


async def on_pick(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    fid = int(q.data.split(":")[1])
    fx = ctx.bot_data.get("fx", {}).get(fid)
    if not fx:
        await q.message.reply_text("Liste expirée (redémarrage). Relance /matchs.")
        return
    wait = await q.message.reply_text(f"⏳ Analyse de {fx['home']} - {fx['away']}…")
    try:
        p = await build_prediction(api, fx, XG_LAST_N)
    except Exception as e:
        log.exception("prediction")
        await wait.edit_text(f"❌ Impossible de calculer : {html.escape(str(e))}")
        return

    e, po, xg, fin = p["elo"], p["poisson"], p["xg"], p["final"]
    lines = [
        f"⚽ <b>{html.escape(fx['home'])} vs {html.escape(fx['away'])}</b>",
        f"🏆 {fx['league']}", "",
        f"📊 <b>Elo</b> : {e['r_home']:.0f} vs {e['r_away']:.0f}",
        f"   1 {pct(e['home'])} | N {pct(e['draw'])} | 2 {pct(e['away'])}",
        f"📈 <b>Poisson (buts)</b> : λ {po['lh']:.2f} - {po['la']:.2f}",
        f"   1 {pct(po['home'])} | N {pct(po['draw'])} | 2 {pct(po['away'])}",
    ]
    if xg:
        tag = "" if xg["real"] > 0.5 else " (xG partiel → buts)"
        lines += [f"🎯 <b>xG</b>{tag} : λ {xg['lh']:.2f} - {xg['la']:.2f}",
                  f"   1 {pct(xg['home'])} | N {pct(xg['draw'])} | 2 {pct(xg['away'])}"]
    else:
        lines.append("🎯 <b>xG</b> : indisponible")
    top = ", ".join(f"{s} ({pct(pr)})" for s, pr in fin["top_scores"])
    lines += ["", f"🧮 <b>Synthèse</b> : 1 {pct(fin['home'])} | N {pct(fin['draw'])} | 2 {pct(fin['away'])}",
              f"Over 2.5 : {pct(fin['over25'])} | BTTS : {pct(fin['btts'])}",
              f"Scores probables : {top}"]

    prompt = (f"Match : {fx['home']} vs {fx['away']} ({fx['league']}).\n"
              f"Elo : {e['r_home']:.0f} vs {e['r_away']:.0f}, probas 1/N/2 = "
              f"{pct(e['home'])}/{pct(e['draw'])}/{pct(e['away'])}.\n"
              f"Poisson buts : lambdas {po['lh']:.2f}-{po['la']:.2f}, 1/N/2 = "
              f"{pct(po['home'])}/{pct(po['draw'])}/{pct(po['away'])}.\n"
              + (f"xG : lambdas {xg['lh']:.2f}-{xg['la']:.2f}, 1/N/2 = "
                 f"{pct(xg['home'])}/{pct(xg['draw'])}/{pct(xg['away'])}.\n" if xg else "")
              + f"Synthèse : 1/N/2 = {pct(fin['home'])}/{pct(fin['draw'])}/{pct(fin['away'])}, "
                f"Over2.5 {pct(fin['over25'])}, BTTS {pct(fin['btts'])}, scores {top}.")
    comment = await groq.comment(prompt)
    if comment:
        lines += ["", f"🤖 <b>Analyse</b>\n{html.escape(comment)}"]
    lines += ["", "<i>⚠️ Estimation statistique, aucune garantie. Jouez responsablement.</i>"]
    await wait.edit_text("\n".join(lines), parse_mode=ParseMode.HTML)


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("matchs", matchs))
    app.add_handler(CommandHandler("demain", demain))
    app.add_handler(CallbackQueryHandler(on_pick, pattern=r"^p:\d+$"))

    base_url = os.environ.get("RENDER_EXTERNAL_URL")
    if base_url:  # production (Render) : webhook
        app.run_webhook(listen="0.0.0.0", port=int(os.environ.get("PORT", 10000)),
                        url_path=TELEGRAM_TOKEN, webhook_url=f"{base_url}/{TELEGRAM_TOKEN}",
                        drop_pending_updates=True)
    else:  # local : polling
        app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
