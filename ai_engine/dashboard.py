"""Authenticated Web Admin Dashboard served from the bot's aiohttp server."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import logging
from typing import Any

from aiogram import Bot
from aiohttp import web

from ai_engine.engine import JishukaEngine
from config import Config

logger = logging.getLogger("jishuka-dashboard")

_COOKIE_NAME = "jishuka_dash"


def get_dashboard_token(cfg: Config) -> str:
    """Return configured DASHBOARD_TOKEN or deterministic HMAC-SHA256 derived from BOT_TOKEN."""
    if cfg.dashboard_token.strip():
        return cfg.dashboard_token.strip()
    secret_src = (cfg.bot_token or "jishuka-fallback-secret").encode("utf-8")
    return hmac.new(secret_src, b"jishuka-dashboard-v1", hashlib.sha256).hexdigest()[:32]


def _is_token_match(candidate: str, expected: str) -> bool:
    if not candidate or not expected:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def _is_authorized(request: web.Request, expected_token: str) -> bool:
    cookie_val = request.cookies.get(_COOKIE_NAME, "").strip()
    if _is_token_match(cookie_val, expected_token):
        return True
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        bearer = auth_header[7:].strip()
        if _is_token_match(bearer, expected_token):
            return True
    query_token = request.query.get("token", "").strip()
    if _is_token_match(query_token, expected_token):
        return True
    return False


_LOGIN_HTML = """<!doctype html>
<html lang="uz">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Jishuka Admin — Kirish</title>
  <style>
    body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:#0b0f17; color:#e5e7eb; display:flex; align-items:center; justify-content:center; min-height:100vh; }
    .card { background:#131a27; border:1px solid #263147; border-radius:14px; padding:28px; width:100%; max-width:360px; box-shadow:0 20px 50px rgba(0,0,0,.45); }
    h1 { margin:0 0 8px; font-size:20px; color:#f9fafb; }
    p { margin:0 0 18px; font-size:13px; color:#9ca3af; }
    input { width:100%; box-sizing:border-box; padding:11px 12px; border-radius:9px; border:1px solid #334155; background:#0b111c; color:#f9fafb; margin-bottom:12px; font-size:14px; }
    button { width:100%; padding:11px; border:0; border-radius:9px; background:#e11d48; color:#fff; font-weight:600; cursor:pointer; font-size:14px; }
    button:hover { background:#be123c; }
    .err { color:#fca5a5; font-size:12px; margin-bottom:10px; }
  </style>
</head>
<body>
  <form class="card" method="get" action="/dashboard">
    <h1>🏹 Jishuka Control Panel</h1>
    <p>Botdagi <code>/dashboard</code> buyrug'idan olingan tokenni kiriting.</p>
    {error_html}
    <input type="password" name="token" placeholder="Dashboard token..." required autofocus />
    <button type="submit">Kirish</button>
  </form>
</body>
</html>"""


_DASHBOARD_HTML = """<!doctype html>
<html lang="uz">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Jishuka AI — Web Admin Dashboard</title>
  <style>
    :root { --bg:#0b0f17; --card:#131a27; --border:#233044; --text:#e5e7eb; --muted:#94a3b8; --accent:#f43f5e; --ok:#10b981; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; background:#0f1522; position:sticky; top:0; z-index:10; }
    header h1 { margin:0; font-size:18px; display:flex; align-items:center; gap:8px; }
    .badge { font-size:12px; padding:4px 10px; border-radius:999px; background:#1e293b; color:#cbd5e1; border:1px solid var(--border); }
    main { max-width:1200px; margin:0 auto; padding:20px; display:grid; gap:18px; }
    .grid-4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; }
    .grid-2 { display:grid; grid-template-columns:1fr 1.35fr; gap:18px; }
    @media (max-width:860px) { .grid-2 { grid-template-columns:1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    .card h2 { margin:0 0 12px; font-size:15px; color:#f8fafc; }
    .stat-val { font-size:24px; font-weight:700; margin-top:4px; color:#fff; }
    .stat-lbl { font-size:12px; color:var(--muted); }
    .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-bottom:10px; }
    label { font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px; flex:1; min-width:130px; }
    select, input, textarea { background:#0b111c; color:var(--text); border:1px solid #334155; border-radius:8px; padding:8px 10px; font-size:13px; }
    button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:9px 14px; font-weight:600; cursor:pointer; font-size:13px; }
    button.sec { background:#1e293b; border:1px solid #334155; }
    button:hover { opacity:.92; }
    .user-item { padding:10px 12px; border:1px solid var(--border); border-radius:9px; margin-bottom:8px; cursor:pointer; background:#0f1623; }
    .user-item.active, .user-item:hover { border-color:var(--accent); background:#171d2e; }
    .msgs { max-height:340px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; padding-right:4px; }
    .msg { padding:9px 12px; border-radius:10px; font-size:13px; line-height:1.4; }
    .msg.user { background:#1e293b; align-self:flex-start; max-width:85%; }
    .msg.bot { background:#311626; border:1px solid #57233f; align-self:flex-end; max-width:85%; }
    .meta { font-size:11px; color:var(--muted); margin-bottom:3px; }
    .pill { display:inline-block; font-size:11px; padding:2px 8px; border-radius:999px; background:#1e293b; margin:2px; }
  </style>
</head>
<body>
  <header>
    <h1>🌸 Jishuka AI Control Plane</h1>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="badge" id="hdr-model">Yuklanmoqda...</span>
      <button class="sec" onclick="loadOverview()">🔄 Yangilash</button>
    </div>
  </header>
  <main>
    <section class="grid-4" id="stats-grid"></section>

    <section class="card">
      <h2>⚙️ Tezkor Sozlamalar</h2>
      <div class="row">
        <label>AI Rejimi
          <select id="set-ai-provider">
            <option value="auto">Auto (Gemini → Zanslab)</option>
            <option value="gemini">Gemini</option>
            <option value="zanslab">Zanslab (DeepSeek)</option>
            <option value="local">Lokal NLP</option>
          </select>
        </label>
        <label>Ovozli javob
          <select id="set-voice-enabled"><option value="on">Yoqilgan (ON)</option><option value="off">O'chirilgan (OFF)</option></select>
        </label>
        <label>Ovoz rejimi
          <select id="set-voice-mode"><option value="auto">Auto</option><option value="on">Doim (ON)</option><option value="off">Faqat matn (OFF)</option></select>
        </label>
        <label>TTS Provayder
          <select id="set-tts-provider">
            <option value="elevenlabs">ElevenLabs</option>
            <option value="gemini">Gemini TTS</option>
            <option value="kotib">Kotib AI (Laylo)</option>
            <option value="fish">Fish Audio S1</option>
          </select>
        </label>
        <label>Gemini Ovoz
          <select id="set-gemini-voice">
            <option value="Despina">Despina</option>
            <option value="Aoede">Aoede</option>
            <option value="Leda">Leda</option>
            <option value="Kore">Kore</option>
            <option value="Zephyr">Zephyr</option>
          </select>
        </label>
        <label>Proactive AI
          <select id="set-proactive"><option value="on">Yoqilgan (ON)</option><option value="off">O'chirilgan (OFF)</option></select>
        </label>
      </div>
      <div class="row">
        <button onclick="saveSettings()">💾 Sozlamalarni saqlash</button>
        <span id="save-status" class="stat-lbl"></span>
      </div>
    </section>

    <section class="card">
      <h2>🔍 Xotira Qidiruvi (FTS)</h2>
      <div class="row">
        <input id="fts-query" type="text" placeholder="Eski gaplardan qidirish (masalan: kofe, imtihon, loyiha)..." style="flex:1;" onkeydown="if(event.key==='Enter')runSearch()" />
        <button onclick="runSearch()">Qidirish</button>
      </div>
      <div id="fts-results" style="font-size:13px;color:var(--muted);"></div>
    </section>

    <section class="grid-2">
      <div class="card">
        <h2>👥 Foydalanuvchilar</h2>
        <div id="users-list"></div>
      </div>
      <div class="card">
        <h2 id="detail-title">💬 Suhbat & Xotira</h2>
        <div id="detail-meta" style="margin-bottom:10px;"></div>
        <div class="msgs" id="detail-msgs"></div>
        <div class="row" style="margin-top:12px;">
          <input id="direct-msg" type="text" placeholder="Jishuka nomidan xabar yozish..." style="flex:1;" />
          <button onclick="sendDirect()">Yuborish</button>
        </div>
      </div>
    </section>
  </main>

<script>
let activeUserId = null;

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error('HTTP ' + res.status);
  return await res.json();
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function loadOverview() {
  const data = await api('/api/dashboard/overview');
  document.getElementById('hdr-model').textContent = `${data.ai_model} · Keys ${data.key_pool.healthy}/${data.key_pool.total}`;
  const st = data.stats;
  document.getElementById('stats-grid').innerHTML = `
    <div class="card"><div class="stat-lbl">Foydalanuvchilar</div><div class="stat-val">${st.total_users}</div></div>
    <div class="card"><div class="stat-lbl">Jami Xabarlar</div><div class="stat-val">${st.total_messages}</div></div>
    <div class="card"><div class="stat-lbl">24 soat xabarlar</div><div class="stat-val">${st.messages_24h}</div></div>
    <div class="card"><div class="stat-lbl">Baza & Teach</div><div class="stat-val">${esc(st.db_backend)} · ${st.total_learned}</div></div>
  `;
  const cfg = data.settings;
  document.getElementById('set-ai-provider').value = cfg.ai_provider || 'auto';
  document.getElementById('set-voice-enabled').value = cfg.voice_enabled;
  document.getElementById('set-voice-mode').value = cfg.voice_mode;
  document.getElementById('set-tts-provider').value = cfg.tts_provider;
  document.getElementById('set-gemini-voice').value = cfg.gemini_voice;
  document.getElementById('set-proactive').value = cfg.proactive_enabled;

  const ul = document.getElementById('users-list');
  ul.innerHTML = data.users.map(u => {
    const name = u.custom_name || u.tg_name || u.user_id;
    const cls = u.user_id === activeUserId ? 'user-item active' : 'user-item';
    return `<div class="${cls}" onclick="selectUser(${u.user_id})">
      <div><strong>${esc(name)}</strong> <span class="stat-lbl">(${u.user_id})</span></div>
      <div class="stat-lbl">Kayfiyat: ${esc(u.mood)} · Affinity: ${u.affinity} · Xabarlar: ${u.message_count}</div>
    </div>`;
  }).join('') || '<div class="stat-lbl">Foydalanuvchilar yo\'q</div>';

  if (!activeUserId && data.users.length) {
    selectUser(data.users[0].user_id);
  }
}

async function selectUser(uid) {
  activeUserId = uid;
  const d = await api('/api/dashboard/user/' + uid);
  const u = d.user || {};
  const name = u.custom_name || u.tg_name || uid;
  document.getElementById('detail-title').textContent = `💬 ${name} (${uid})`;
  const factsHtml = Object.entries(d.facts || {}).map(([k,v]) => `<span class="pill">${esc(k)}: ${esc(v)}</span>`).join('');
  const epiHtml = (d.episodic || []).map(e => `<span class="pill">📅 ${esc(e.event_text)}</span>`).join('');
  document.getElementById('detail-meta').innerHTML = `
    <div class="stat-lbl" style="margin-bottom:6px;">Xulosa: ${esc(u.summary || '(hali yo\'q)')}</div>
    <div>${factsHtml}${epiHtml}</div>
  `;
  document.getElementById('detail-msgs').innerHTML = (d.messages || []).map(m => `
    <div class="msg ${m.role === 'user' ? 'user' : 'bot'}">
      <div class="meta">${m.role === 'user' ? 'Foydalanuvchi' : 'Jishuka'} · ${esc((m.created_at || '').slice(0, 19))}</div>
      <div>${esc(m.text)}</div>
    </div>
  `).join('') || '<div class="stat-lbl">Tarix bo\'sh</div>';
}

async function saveSettings() {
  const payload = {
    ai_provider: document.getElementById('set-ai-provider').value,
    voice_enabled: document.getElementById('set-voice-enabled').value,
    voice_mode: document.getElementById('set-voice-mode').value,
    tts_provider: document.getElementById('set-tts-provider').value,
    gemini_voice: document.getElementById('set-gemini-voice').value,
    proactive_enabled: document.getElementById('set-proactive').value,
  };
  await api('/api/dashboard/settings', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
  document.getElementById('save-status').textContent = '✅ Saqlandi!';
  setTimeout(() => document.getElementById('save-status').textContent = '', 2500);
}

async function runSearch() {
  const q = document.getElementById('fts-query').value.trim();
  if (!q) return;
  const data = await api('/api/dashboard/search?q=' + encodeURIComponent(q));
  document.getElementById('fts-results').innerHTML = (data.results || []).map(r => `
    <div style="padding:6px 0;border-bottom:1px solid #1e293b;">
      <span class="pill">${esc(r.user_id)}</span> <span class="stat-lbl">${esc((r.created_at||'').slice(0,19))} · ${esc(r.role)}</span><br/>
      ${esc(r.text)}
    </div>
  `).join('') || 'Hech narsa topilmadi.';
}

async function sendDirect() {
  if (!activeUserId) return;
  const inp = document.getElementById('direct-msg');
  const txt = inp.value.trim();
  if (!txt) return;
  await api('/api/dashboard/send', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({user_id: activeUserId, text: txt}) });
  inp.value = '';
  selectUser(activeUserId);
}

loadOverview();
</script>
</body>
</html>"""


def register_dashboard_routes(
    app: web.Application,
    engine: JishukaEngine,
    bot: Bot,
    cfg: Config,
    has_tts: bool,
) -> None:
    """Register /dashboard and /api/dashboard/* routes on the aiohttp application."""
    expected_token = get_dashboard_token(cfg)

    async def handle_dashboard(request: web.Request) -> web.Response:
        query_token = request.query.get("token", "").strip()
        if query_token and _is_token_match(query_token, expected_token):
            resp = web.HTTPFound("/dashboard")
            resp.set_cookie(
                _COOKIE_NAME,
                expected_token,
                httponly=True,
                samesite="Lax",
                max_age=7 * 24 * 3600,
            )
            return resp

        if not _is_authorized(request, expected_token):
            err = '<div class="err">Noto\'g\'ri token, qayta urinib ko\'ring.</div>' if query_token else ""
            return web.Response(text=_LOGIN_HTML.replace("{error_html}", err), content_type="text/html")

        return web.Response(text=_DASHBOARD_HTML, content_type="text/html")

    async def handle_overview(request: web.Request) -> web.Response:
        if not _is_authorized(request, expected_token):
            return web.json_response({"error": "unauthorized"}, status=401)
        overview = await asyncio.to_thread(engine.get_dashboard_overview)
        overview["has_tts"] = has_tts
        overview["settings"] = {
            "ai_provider": engine.get_ai_provider(),
            "voice_enabled": engine.get_setting("voice_enabled", "on"),
            "voice_mode": engine.get_setting("voice_mode", cfg.voice_mode),
            "tts_provider": engine.get_setting("tts_provider", cfg.tts_provider),
            "gemini_voice": engine.get_setting("gemini_voice", cfg.gemini_tts_voice) or cfg.gemini_tts_voice,
            "proactive_enabled": engine.get_setting(
                "proactive_enabled", "on" if cfg.proactive_enabled else "off"
            ),
        }
        return web.json_response(overview)

    async def handle_user_detail(request: web.Request) -> web.Response:
        if not _is_authorized(request, expected_token):
            return web.json_response({"error": "unauthorized"}, status=401)
        raw_id = request.match_info.get("user_id", "")
        if not raw_id.lstrip("-").isdigit():
            return web.json_response({"error": "invalid user_id"}, status=400)
        detail = await asyncio.to_thread(engine.get_dashboard_user, int(raw_id))
        return web.json_response(detail)

    async def handle_search(request: web.Request) -> web.Response:
        if not _is_authorized(request, expected_token):
            return web.json_response({"error": "unauthorized"}, status=401)
        query = request.query.get("q", "").strip()
        raw_uid = request.query.get("user_id", "").strip()
        uid = int(raw_uid) if raw_uid.lstrip("-").isdigit() else None
        results = await asyncio.to_thread(engine.search_memory, query, uid, 15)
        return web.json_response({"results": results})

    async def handle_settings(request: web.Request) -> web.Response:
        if not _is_authorized(request, expected_token):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            body: dict[str, Any] = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)

        allowed: dict[str, set[str]] = {
            "ai_provider": {"auto", "gemini", "zanslab", "local"},
            "voice_enabled": {"on", "off"},
            "voice_mode": {"auto", "on", "off"},
            "tts_provider": {"elevenlabs", "gemini", "kotib", "fish"},
            "proactive_enabled": {"on", "off"},
        }
        for key, valid_vals in allowed.items():
            val = str(body.get(key, "")).strip().lower()
            if val in valid_vals:
                await asyncio.to_thread(engine.set_setting, key, val)

        g_voice = str(body.get("gemini_voice", "")).strip()
        if g_voice in {"Despina", "Aoede", "Leda", "Kore", "Zephyr"}:
            await asyncio.to_thread(engine.set_setting, "gemini_voice", g_voice)

        return web.json_response({"ok": True})

    async def handle_send(request: web.Request) -> web.Response:
        if not _is_authorized(request, expected_token):
            return web.json_response({"error": "unauthorized"}, status=401)
        try:
            body: dict[str, Any] = await request.json()
        except Exception:
            return web.json_response({"error": "invalid json"}, status=400)
        uid_raw = body.get("user_id")
        text = str(body.get("text", "")).strip()
        if not isinstance(uid_raw, int) or not text:
            return web.json_response({"error": "user_id and text required"}, status=400)
        await bot.send_message(chat_id=uid_raw, text=text)
        await asyncio.to_thread(engine.memory.add_message, uid_raw, "bot", text, "dashboard_manual", uid_raw)
        return web.json_response({"ok": True})

    app.router.add_get("/dashboard", handle_dashboard)
    app.router.add_get("/api/dashboard/overview", handle_overview)
    app.router.add_get("/api/dashboard/user/{user_id}", handle_user_detail)
    app.router.add_get("/api/dashboard/search", handle_search)
    app.router.add_post("/api/dashboard/settings", handle_settings)
    app.router.add_post("/api/dashboard/send", handle_send)
