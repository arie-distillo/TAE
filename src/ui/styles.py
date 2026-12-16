"""
core/styles.py — CSS stylesheet and JavaScript for the TAE web UI.

Pure string constants — no FastHTML, no business logic.
Imported by main.py and passed directly into the fast_app() headers.
"""

from fasthtml.common import Style, Script

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
_CSS = Style("""
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Rajdhani:wght@500;700&display=swap');
 
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
 
:root {
  --bg0:        #080910;
  --bg1:        #0f1020;
  --bg2:        #14162a;
  --bg3:        #1b1d30;
  --bg4:        #22253a;
  --border:     #2b2e48;
  --border-hi:  #3d4270;
  --accent:     #4ade80;
  --accent-dim: rgba(74,222,128,.12);
  --blue:       #7aa2f7;
  --blue-dim:   rgba(122,162,247,.12);
  --cyan:       #22d3ee;
  --text:       #c0caf5;
  --muted:      #525880;
  --danger:     #f7768e;
  --amber:      #e0af68;
  --font-mono:  'JetBrains Mono', monospace;
  --font-head:  'Rajdhani', sans-serif;
  --panel-r:    12px;
}
 
html, body {
  height: 100%;
  background: var(--bg0);
  color: var(--text);
  font-family: var(--font-mono);
  overflow: hidden;
}
 
/* ── Navbar ──────────────────────────────────────────────────────────────── */
.tae-nav {
  position: fixed; top: 0; left: 0; right: 0; z-index: 900;
  height: 52px;
  background: rgba(15, 16, 32, 0.97);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  padding: 0 18px;
  gap: 14px;
  backdrop-filter: blur(12px);
}
 
.brand {
  font-family: var(--font-head);
  font-size: 20px;
  font-weight: 700;
  color: var(--accent);
  letter-spacing: .12em;
  text-transform: uppercase;
}
.brand-sub {
  font-size: 9px;
  font-weight: 600;
  color: var(--muted);
  letter-spacing: .15em;
  text-transform: uppercase;
  align-self: flex-end;
  margin-bottom: 3px;
}
.sep { width: 1px; height: 28px; background: var(--border); margin: 0 4px; }
 
.upload-btn {
  display: flex;
  align-items: center;
  gap: 7px;
  background: var(--bg4);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 13px;
  cursor: pointer;
  font-size: 11px;
  font-family: var(--font-mono);
  color: var(--text);
  transition: border-color .18s, background .18s;
}
.upload-btn:hover { border-color: var(--blue); background: var(--blue-dim); }
.upload-btn input[type="file"] { display: none; }
.upload-btn-stop { border-color: #f87171; color: #fca5a5; background: #7f1d1d; }
.upload-btn-stop:hover { border-color: #fca5a5; background: #991b1b; }
 
.status-badge {
  display: flex;
  align-items: center;
  gap: 7px;
  margin-left: auto;
  font-size: 11px;
  color: var(--muted);
}
.sdot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: var(--danger);
  flex-shrink: 0;
}
.sdot.active {
  background: var(--accent);
  box-shadow: 0 0 6px var(--accent);
}
 
/* nav toolbar pills on the right */
.nav-pill {
  display: flex;
  align-items: center;
  gap: 5px;
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 4px 6px;
}
.nav-pill-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 14px;
  cursor: pointer;
  font-size: 10px;
  font-family: var(--font-mono);
  font-weight: 600;
  letter-spacing: .05em;
  color: var(--muted);
  border: none;
  background: transparent;
  transition: background .15s, color .15s;
  white-space: nowrap;
}
.nav-pill-btn:hover { background: var(--bg4); color: var(--text); }
.nav-pill-btn.active { background: var(--bg0); color: var(--blue); }
 
/* ── Workspace ────────────────────────────────────────────────────────────── */
.tae-workspace {
  position: fixed;
  top: 52px; left: 0; right: 0; bottom: 0;
  overflow: hidden;
}
 
#bg-canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
 
/* ── Panel system ─────────────────────────────────────────────────────────── */
.tae-panel {
  position: absolute;
  min-width: 260px;
  min-height: 44px;
  background: rgba(14, 15, 26, 0.94);
  border: 1px solid var(--border);
  border-radius: var(--panel-r);
  box-shadow:
    0 0 0 0.5px rgba(255,255,255,.04) inset,
    0 12px 48px rgba(0,0,0,.75);
  backdrop-filter: blur(18px);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  z-index: 100;
  transition: box-shadow .18s, border-color .18s;
}
 
.tae-panel.is-focused {
  z-index: 300;
  border-color: var(--border-hi);
  box-shadow:
    0 0 0 0.5px rgba(255,255,255,.06) inset,
    0 16px 60px rgba(0,0,0,.9);
}
 
.tae-panel.is-collapsed .panel-body  { display: none !important; }
.tae-panel.is-collapsed .panel-foot  { display: none !important; }
.tae-panel.is-collapsed .panel-resize { display: none !important; }
 
/* ── Panel header ─────────────────────────────────────────────────────────── */
.panel-header {
  height: 44px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 0 10px 0 12px;
  background: var(--bg2);
  border-bottom: 1px solid var(--border);
  cursor: grab;
  user-select: none;
}
.panel-header:active { cursor: grabbing; }
 
.panel-icon {
  width: 26px; height: 26px;
  border-radius: 6px;
  display: flex; align-items: center; justify-content: center;
  font-size: 12px;
  flex-shrink: 0;
  opacity: .9;
}
.pi-map   { background: rgba(122,162,247,.18); color: var(--blue); }
.pi-chat  { background: rgba(74,222,128,.16);  color: var(--accent); }
.pi-video { background: rgba(34,211,238,.16);  color: var(--cyan); }
.pi-frame { background: rgba(224,175,104,.16); color: var(--amber); }
 
.panel-title {
  font-family: var(--font-head);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: .1em;
  text-transform: uppercase;
  color: var(--text);
  flex: 1;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  line-height: 1;
}
 
.panel-controls {
  display: flex;
  align-items: center;
  gap: 2px;
  margin-left: auto;
  flex-shrink: 0;
}
 
.panel-btn {
  width: 26px; height: 26px;
  border-radius: 6px;
  background: transparent;
  border: none;
  cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  color: var(--muted);
  font-size: 10px;
  transition: background .12s, color .12s;
}
.panel-btn:hover  { background: var(--bg4); color: var(--text); }
 
/* ── Panel body ───────────────────────────────────────────────────────────── */
.panel-body {
  flex: 1;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  position: relative;
  min-height: 0;
}
 
/* ── Resize handle ────────────────────────────────────────────────────────── */
.panel-resize {
  position: absolute;
  right: 0; bottom: 0;
  width: 18px; height: 18px;
  cursor: nwse-resize;
  z-index: 10;
}
.panel-resize::before {
  content: '';
  position: absolute;
  right: 3px; bottom: 3px;
  width: 9px; height: 9px;
  border-right: 2px solid var(--border-hi);
  border-bottom: 2px solid var(--border-hi);
  border-radius: 0 0 3px 0;
  opacity: .6;
}
 
/* ── Map panel ────────────────────────────────────────────────────────────── */
#tae-map-panel { top: 20px; left: 20px; width: 640px; height: 480px; }
 
.map-panel-body iframe {
  width: 100%; height: 100%;
  border: none; display: block;
}
 
/* ── Chat panel ───────────────────────────────────────────────────────────── */
#tae-chat-panel { bottom: 20px; left: 20px; width: 370px; height: 420px; top: auto; }
 
.chat-msgs {
  flex: 1;
  overflow-y: auto;
  padding: 12px 14px;
  min-height: 0;
}
.chat-msgs::-webkit-scrollbar { width: 3px; }
.chat-msgs::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
 
.panel-foot { flex-shrink: 0; }
.chat-divider { height: 1px; background: var(--border); }
.chat-input-row {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 12px;
}
.chat-input-row input {
  flex: 1;
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 7px 11px;
  font-size: 12px;
  font-family: var(--font-mono);
  color: var(--text);
  outline: none;
  transition: border-color .15s;
}
.chat-input-row input::placeholder { color: var(--muted); }
.chat-input-row input:focus { border-color: var(--blue); }
 
.send-btn {
  background: var(--blue);
  color: var(--bg0);
  border: none;
  border-radius: 7px;
  padding: 7px 14px;
  cursor: pointer;
  font-weight: 700;
  font-size: 13px;
  font-family: var(--font-mono);
  transition: background .15s;
}
.send-btn:hover { background: #89b4fa; }
 
/* ── Video panel ──────────────────────────────────────────────────────────── */
# AFTER
#tae-video-panel   { top: 20px; right: 20px; width: 480px; height: 300px; }
#tae-monitor-panel { top: 340px; left: 700px; width: 480px; height: 320px; display: none; }
.pi-monitor { background: linear-gradient(135deg, #7c3aed, #a855f7); }
              
.video-placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: 100%;
  gap: 14px;
  color: var(--muted);
}
.video-placeholder i { font-size: 40px; opacity: .4; }
.video-placeholder p { font-size: 11px; letter-spacing: .04em; opacity: .6; }
 
/* ── Frame / detection panel ──────────────────────────────────────────────── */
#tae-frame-panel { bottom: 20px; right: 20px; width: 400px; height: 480px; top: auto; }
 
.frame-panel-body {
  overflow-y: auto;
  min-height: 0;
}
.frame-panel-body::-webkit-scrollbar { width: 4px; }
.frame-panel-body::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
 
/* ── Message styles ───────────────────────────────────────────────────────── */
.msg { margin-bottom: 10px; }
.msg-time { font-size: 9px; color: var(--muted); margin-bottom: 3px; }
.msg-bubble {
  display: inline-block;
  padding: 7px 11px;
  border-radius: 8px;
  font-size: 12px;
  line-height: 1.6;
  max-width: 94%;
}
.msg.user { text-align: right; }
.msg.user .msg-time { text-align: right; }
.msg.user .msg-bubble { background: var(--bg4); color: var(--text); text-align: left; }
.msg.sys  .msg-bubble { background: var(--bg3); color: #a9b1d6; }
 
/* ── Detection cards ──────────────────────────────────────────────────────── */
.det-card {
  margin: 12px;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--border);
}
.det-img { width: 100%; display: block; }
.det-meta {
  padding: 8px 12px;
  font-size: 10px;
  color: var(--muted);
  background: var(--bg3);
  line-height: 1.7;
}
.det-meta .label {
  color: var(--accent);
  font-weight: 600;
  font-size: 11px;
  margin-bottom: 3px;
  text-transform: uppercase;
  letter-spacing: .05em;
}
 
/* ── Empty state ──────────────────────────────────────────────────────────── */
.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 40px 20px;
  gap: 12px;
  color: var(--muted);
  text-align: center;
  height: 100%;
}
.empty-state i  { font-size: 32px; opacity: .3; }
.empty-txt { font-size: 11px; line-height: 1.7; opacity: .6; }
 
/* ── Upload indicator ─────────────────────────────────────────────────────── */
.htmx-indicator { display: none; }
.htmx-request ~ .htmx-indicator,
.htmx-request.htmx-indicator { display: inline-flex; align-items: center; gap: 6px; }
 
@keyframes spin  { to { transform: rotate(360deg); } }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.35} }
 
.spinner {
  width: 12px; height: 12px;
  border: 2px solid var(--accent);
  border-top-color: transparent;
  border-radius: 50%;
  animation: spin .7s linear infinite;
}
.pulse-txt { font-size: 11px; color: var(--accent); animation: pulse 1.4s ease infinite; }
/* ── Mission selector ────────────────────────────────────────────────────── */
.mission-selector {
  position: relative;
  display: flex;
  align-items: center;
  gap: 4px;
}

.mission-btn {
  display: flex;
  align-items: center;
  gap: 7px;
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 10px;
  cursor: pointer;
  font-size: 11px;
  font-family: var(--font-mono);
  color: var(--text);
  transition: border-color .15s, background .15s;
  max-width: 200px;
}
.mission-btn:hover { border-color: var(--blue); background: var(--blue-dim); }

.m-active-name {
  flex: 1;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  max-width: 140px;
}

.mission-cog {
  width: 28px; height: 28px;
  border-radius: 6px;
  background: transparent;
  border: 1px solid var(--border);
  cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  color: var(--muted);
  font-size: 11px;
  transition: background .12s, color .12s, border-color .15s;
}
.mission-cog:hover { background: var(--bg4); color: var(--text); border-color: var(--border-hi); }

/* Mission dropdown */
.mission-drop {
  display: none;
  position: absolute;
  top: calc(100% + 6px);
  left: 0;
  min-width: 240px;
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 8px;
  box-shadow: 0 8px 32px rgba(0,0,0,.7);
  z-index: 800;
  padding: 4px 0;
  overflow: hidden;
}
.mission-drop.open { display: block; }

.m-item {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 14px;
  cursor: pointer;
  transition: background .12s;
  font-size: 11px;
}
.m-item:hover { background: var(--bg3); }
.m-item-active { background: var(--bg4); }

.m-item-name {
  color: var(--text);
  font-family: var(--font-mono);
  font-size: 11px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.m-item-date {
  color: var(--muted);
  font-size: 9px;
  margin-top: 1px;
}

/* ── Settings drawer ─────────────────────────────────────────────────────── */
.drawer-overlay {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(0,0,0,.45);
  z-index: 800;
  backdrop-filter: blur(2px);
}
.drawer-overlay.open { display: block; }

.drawer-panel {
  display: none;
  position: fixed;
  top: 0; right: 0; bottom: 0;
  width: 340px;
  background: var(--bg1);
  border-left: 1px solid var(--border);
  z-index: 801;
  flex-direction: column;
  overflow-y: auto;
  box-shadow: -8px 0 40px rgba(0,0,0,.6);
}
.drawer-panel.open { display: flex; }

.drawer-header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 14px 18px;
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}
.drawer-title {
  font-family: var(--font-head);
  font-size: 15px;
  font-weight: 700;
  color: var(--text);
  flex: 1;
}
.drawer-close {
  background: transparent;
  border: none;
  cursor: pointer;
  color: var(--muted);
  font-size: 16px;
  padding: 2px 6px;
  border-radius: 4px;
  transition: color .12s, background .12s;
}
.drawer-close:hover { color: var(--text); background: var(--bg4); }

.drawer-section {
  padding: 14px 18px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.drawer-sep { height: 1px; background: var(--border); flex-shrink: 0; }
.drawer-label {
  font-size: 9px;
  color: var(--muted);
  letter-spacing: .1em;
  text-transform: uppercase;
  font-family: var(--font-mono);
}
.drawer-input, .drawer-textarea {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 11px;
  font-size: 12px;
  font-family: var(--font-mono);
  color: var(--text);
  outline: none;
  transition: border-color .15s;
  width: 100%;
}
.drawer-input:focus, .drawer-textarea:focus { border-color: var(--blue); }
.drawer-textarea { resize: vertical; min-height: 80px; }
.drawer-hint { font-size: 10px; color: var(--muted); line-height: 1.6; }
#source-info { overflow-wrap: anywhere; }
#source-info:empty { display: none; }
#mission-busy {
  position: fixed; inset: 0; z-index: 10000;
  background: rgba(5, 8, 15, .55);
  display: flex; align-items: center; justify-content: center;
}
.mission-busy-box {
  display: flex; align-items: center; gap: 10px;
  background: var(--bg2); border: 1px solid var(--border); border-radius: 8px;
  padding: 14px 20px; font-family: var(--font-mono); font-size: 12px; color: var(--text);
}

.drawer-save-btn {
  background: var(--blue);
  color: var(--bg0);
  border: none;
  border-radius: 6px;
  padding: 8px 18px;
  cursor: pointer;
  font-weight: 700;
  font-size: 12px;
  font-family: var(--font-mono);
  transition: background .15s;
  align-self: flex-start;
  margin-top: 4px;
}
.drawer-save-btn:hover { background: #89b4fa; }

.intent-row {
  display: flex;
  align-items: center;
  gap: 10px;
  cursor: pointer;
  padding: 6px 0;
  user-select: none;
}
/* Hard-reset checkbox — overrides MonsterUI/Theme.slate global input styles */
.intent-row input[type="checkbox"] {
  width: 15px !important;
  height: 15px !important;
  min-width: 15px !important;
  max-width: 15px !important;
  flex-shrink: 0 !important;
  accent-color: var(--blue);
  cursor: pointer;
  appearance: auto !important;
  -webkit-appearance: checkbox !important;
  background: transparent !important;
  border: 1px solid var(--border) !important;
  border-radius: 3px !important;
  padding: 0 !important;
  margin: 0 !important;
  box-shadow: none !important;
}
.intent-row span { font-size: 12px; color: var(--text); line-height: 1; }

.arch-btn, .del-btn {
  background: var(--bg4);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 7px 14px;
  cursor: pointer;
  font-size: 11px;
  font-family: var(--font-mono);
  color: var(--muted);
  transition: background .12s, color .12s;
}
.arch-btn:hover { color: var(--text); background: var(--bg3); }
.del-btn:hover  { color: var(--danger); border-color: var(--danger); background: rgba(247,118,142,.08); }

.del-confirm { display: none; flex-direction: column; gap: 6px; margin-top: 6px; }
.del-confirm.open { display: flex; }
.del-hint { font-size: 10px; color: var(--muted); }
.del-confirm-input {
  background: var(--bg3);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 6px 10px;
  font-size: 12px;
  font-family: var(--font-mono);
  color: var(--text);
  outline: none;
}
.del-go {
  background: rgba(247,118,142,.15);
  border: 1px solid var(--danger);
  border-radius: 5px;
  padding: 7px 14px;
  cursor: pointer;
  font-size: 11px;
  font-family: var(--font-mono);
  color: var(--danger);
  transition: background .12s;
}
.del-go:hover { background: rgba(247,118,142,.25); }

/* ── Detection panel ─────────────────────────────────────────────────────── */
#tae-det-panel { top: 340px; right: 20px; width: 480px; height: 280px; }

.pi-det { background: rgba(247,118,142,.16); color: var(--danger); }

.det-panel-body {
  overflow-y: auto;
  min-height: 0;
  flex: 1;
}
.det-panel-body::-webkit-scrollbar { width: 4px; }
.det-panel-body::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

.det-rows-wrap { padding: 6px 0; }

.det-row {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px 14px;
  cursor: pointer;
  transition: background .12s;
  border-bottom: 1px solid rgba(43,46,72,.5);
}
.det-row:hover       { background: var(--bg3); }
.det-row-active      { background: var(--bg4); border-left: 2px solid var(--blue); padding-left: 12px; }
.det-row-label       { font-size: 11px; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.det-row-meta        { font-size: 9px;  color: var(--muted); margin-top: 2px; }

/* Timeline tooltip */
#timeline-tooltip {
  position: fixed;
  background: rgba(14,15,26,.97);
  border: 1px solid var(--border-hi);
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 10px;
  font-family: var(--font-mono);
  color: var(--text);
  pointer-events: none;
  display: none;
  z-index: 9999;
  white-space: nowrap;
  box-shadow: 0 4px 20px rgba(0,0,0,.7);
  line-height: 1.7;
}

/* ── Video panel content (output of /video_panel route) ─────────────────── */
.video-panel-inner {
  flex: 1; overflow-y: auto; display: flex; flex-direction: column; min-height: 0;
}
.video-panel-inner::-webkit-scrollbar { width: 4px; }
.video-panel-inner::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

.video-panel-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 8px 14px; border-bottom: 1px solid var(--border);
  background: var(--bg3); flex-shrink: 0;
  font-size: 11px; color: var(--muted);
}
.video-panel-close {
  cursor: pointer; color: var(--muted); font-size: 16px;
  line-height: 1; transition: color .15s;
}
.video-panel-close:hover { color: var(--text); }

.video-wrap { position: relative; flex: 1; min-height: 0; background: #000; }
.video-wrap video { max-height: none !important; width: 100%; height: 100%; display: block; object-fit: contain; }
.bbox-overlay {
  position: absolute; top: 0; left: 0;
  width: 100%; height: 100%; pointer-events: none;
}
.video-empty { padding: 24px; font-size: 12px; color: var(--muted); text-align: center; line-height: 1.7; }
.timeline-wrap { padding: 6px 14px 8px; flex-shrink: 0; }
.timeline-canvas { cursor: pointer; display: block; }
.stream-status { flex-shrink: 0; }
.video-detlist { padding: 0 14px 10px; flex-shrink: 0; font-size: 10px; color: var(--muted); }

/* Detection images — below video in video panel */
.tae-imgpanel-inner { border-top: 1px solid var(--border); overflow-y: auto; max-height: 340px; }
.tae-imgpanel-inner::-webkit-scrollbar { width: 4px; }
.tae-imgpanel-inner::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

/* panel-close used by /images/ route output */
.panel-close { cursor: pointer; color: var(--muted); font-size: 16px; transition: color .15s; }
.panel-close:hover { color: var(--text); }

""")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# JS
# ─────────────────────────────────────────────────────────────────────────────
_JS = Script("""
// ══ Background dot-grid canvas ════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', function() {

(function initBg() {
  const canvas = document.getElementById('bg-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
 
  // Perfectly regular grid — no jitter, no random placement
  const SPACING = 38;   // px between dots
  const BASE_R  = 1.4;  // dim dot radius
  const HI_R    = 2.4;  // bright node radius
  const CONN    = 120;  // max connection distance between bright nodes
 
  let W, H, dots = [], t = 0;
 
  function buildDots() {
    dots = [];
    const cols = Math.ceil(W / SPACING) + 2;
    const rows = Math.ceil(H / SPACING) + 2;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        // Deterministic bright pattern — every ~11th dot (spread evenly)
        const bright = ((r * 7 + c * 3) % 11 === 0);
        dots.push({
          x:     c * SPACING,
          y:     r * SPACING,
          bright,
          phase: (r * 0.7 + c * 1.3) % (Math.PI * 2),  // spread phases
        });
      }
    }
  }
 
  function resize() {
    W = canvas.width  = canvas.parentElement.offsetWidth;
    H = canvas.height = canvas.parentElement.offsetHeight;
    buildDots();
  }
 
  function draw() {
    ctx.clearRect(0, 0, W, H);
    t += 0.012;
 
    // Connections between bright nodes
    ctx.lineWidth = 0.6;
    for (let i = 0; i < dots.length; i++) {
      const a = dots[i];
      if (!a.bright) continue;
      for (let j = i + 1; j < dots.length; j++) {
        const b = dots[j];
        if (!b.bright) continue;
        const dx = a.x - b.x, dy = a.y - b.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < CONN) {
          const alpha = (1 - dist / CONN) * 0.13;
          ctx.strokeStyle = `rgba(122,162,247,${alpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }
    }
 
    // Dots
    for (const d of dots) {
      if (d.bright) {
        const pulse = 0.55 + 0.45 * Math.sin(t + d.phase);
        ctx.fillStyle = `rgba(122,162,247,${(0.55 * pulse).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(d.x, d.y, HI_R * (0.8 + 0.25 * pulse), 0, Math.PI * 2);
        ctx.fill();
      } else {
        const breathe = 0.85 + 0.15 * Math.sin(t * 0.4 + d.phase);
        ctx.fillStyle = `rgba(72,82,138,${(0.32 * breathe).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(d.x, d.y, BASE_R, 0, Math.PI * 2);
        ctx.fill();
      }
    }
 
    requestAnimationFrame(draw);
  }
 
  const ro = new ResizeObserver(resize);
  ro.observe(canvas.parentElement);
  resize();
  draw();
})();
 
 
// ══ Panel system ══════════════════════════════════════════════════════════
(function initPanels() {
  let topZ = 200;
 
  function focusPanel(panel) {
    document.querySelectorAll('.tae-panel').forEach(p => p.classList.remove('is-focused'));
    panel.classList.add('is-focused');
    panel.style.zIndex = ++topZ;
  }
 
  function initPanel(panel) {
    const header      = panel.querySelector('.panel-header');
    const collapseBtn = panel.querySelector('[data-collapse]');
    const resizeEl    = panel.querySelector('.panel-resize');
 
    /* Focus */
    panel.addEventListener('mousedown', () => focusPanel(panel), true);
 
    /* Drag ---------------------------------------------------------------- */
    let dragging = false, dragSX = 0, dragSY = 0, origX = 0, origY = 0;
 
    header.addEventListener('mousedown', (e) => {
      if (e.target.closest('.panel-controls')) return;
      dragging = true;
      dragSX   = e.clientX;
      dragSY   = e.clientY;
      origX    = panel.offsetLeft;
      origY    = panel.offsetTop;
      header.style.cursor = 'grabbing';
      e.preventDefault();
    });
 
    /* Collapse ------------------------------------------------------------ */
    if (collapseBtn) {
      collapseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const isCollapsed = panel.classList.toggle('is-collapsed');
 
        if (isCollapsed) {
          // Pin height to header only; stash the previous height for restore
          panel.dataset.prevH = panel.offsetHeight + 'px';
          panel.style.height  = '44px';
        } else {
          // Restore — fall back to empty string if nothing was stored
          panel.style.height = panel.dataset.prevH || '';
        }
 
        const icon = collapseBtn.querySelector('i');
        if (icon) icon.className = isCollapsed ? 'fas fa-chevron-down' : 'fas fa-chevron-up';
      });
    }
 
    /* Resize -------------------------------------------------------------- */
    let resizing = false, rSX = 0, rSY = 0, rW = 0, rH = 0;
    if (resizeEl) {
      resizeEl.addEventListener('mousedown', (e) => {
        resizing = true;
        rSX = e.clientX; rSY = e.clientY;
        rW  = panel.offsetWidth; rH = panel.offsetHeight;
        e.preventDefault(); e.stopPropagation();
      });
    }
 
    /* Global move/up ―― registered once per panel ----------------------- */
    document.addEventListener('mousemove', (e) => {
      if (dragging) {
        let nx = origX + e.clientX - dragSX;
        let ny = origY + e.clientY - dragSY;
        nx = Math.max(0, Math.min(window.innerWidth  - panel.offsetWidth,  nx));
        ny = Math.max(0, Math.min(window.innerHeight - 44,                 ny));
        panel.style.left = nx + 'px';
        panel.style.top  = ny + 'px';
        panel.style.bottom = 'auto';  /* clear bottom/right anchors */
        panel.style.right  = 'auto';
      }
      if (resizing) {
        panel.style.width  = Math.max(260, rW + e.clientX - rSX) + 'px';
        panel.style.height = Math.max(100, rH + e.clientY - rSY) + 'px';
      }
    });
    document.addEventListener('mouseup', () => {
      if (dragging) { dragging = false; header.style.cursor = 'grab'; }
      resizing = false;
    });
  }
 
  document.querySelectorAll('.tae-panel').forEach(initPanel);
 
  /* Expose for panels injected later (e.g. frame panel after HTMX swap) */
  window.taeInitPanel = initPanel;
})();

  // Page loaded while a source is running (reload, mission saved): show it live again
  fetch('/stream/status')
    .then(function(r){ return r.json(); })
    .then(function(d){
      if (d.running) _attachStreamView(d.motion); else _setNavStreamBtn(false);
    })
    .catch(function(){ window._streamRunning = false; });

  _pollReadiness();
  // A saved or switched mission may need its request parsed again
  document.body.addEventListener('htmx:afterRequest', function(e) {
    var path = (e.detail && e.detail.pathInfo && e.detail.pathInfo.requestPath) || '';
    if (path.indexOf('/missions') === 0 && (e.detail.requestConfig || {}).verb !== 'get') _pollReadiness();
  });

}); // DOMContentLoaded


// ══ Map iframe → detection images ═════════════════════════════════════════
// The map popup button does: window.parent.postMessage({type:'show_images', id:det_id})
// We intercept it here and load the detection images into #tae-imgpanel (inside frame panel)
window.addEventListener('message', function(e) {
  if (!e.data || e.data.type !== 'show_images') return;
  htmx.ajax('GET', '/images/' + e.data.id, {target: '#tae-imgpanel', swap: 'innerHTML'});
  // Only reveal panel if currently hidden — never resize an already-visible panel
  var fp = document.getElementById('tae-frame-panel');
  if (fp && (fp.style.display === 'none' || fp.classList.contains('collapsed'))) {
    showPanel('tae-frame-panel');
  }
});
             
// Ctrl+P = toggle coverage polygon
document.addEventListener('keydown', function(e) {
  if (e.ctrlKey && e.key === 'p') {
    e.preventDefault();
    htmx.ajax('GET', '/toggle_coverage', {target: '#tae-msgs', swap: 'beforeend'});
    setTimeout(function() { scrollChat(); refreshMap(); }, 400);
  }
});
 
 
// ══ Helpers ═══════════════════════════════════════════════════════════════
function scrollChat() {
  const el = document.getElementById('tae-msgs');
  if (el) el.scrollTop = el.scrollHeight;
}
 
// Map refresh without flicker: the new map loads in a hidden iframe on top of the
// old one, takes over the user's view, waits for its tiles, and only then replaces it.
// {ifChanged: true} skips the reload when the server's map version is unchanged.
var _mapRefreshBusy = false;
window._mapLoadedVersion = null;

function _leafletMap(win) {
  try {
    return Object.values(win).find(function(v) {
      return v && v._leaflet_id !== undefined && typeof v.getCenter === 'function'; });
  } catch (e) { return null; }
}

function refreshMap(opts) {
  opts = opts || {};
  if (_mapRefreshBusy) return;
  var old = document.getElementById('tae-map-frame');
  if (!old) return;
  _mapRefreshBusy = true;
  fetch('/map/version').then(function(r) { return r.json(); })
    .catch(function() { return {version: null}; })
    .then(function(d) {
      if (opts.ifChanged && d.version != null && d.version === window._mapLoadedVersion) {
        _mapRefreshBusy = false;
        return;
      }
      _swapMap(old, d.version);
    });
}

function _swapMap(old, version) {
  var savedView = null;
  var lm = _leafletMap(old.contentWindow);
  if (lm) {
    try {
      var c = lm.getCenter(), b = lm.getBounds();
      savedView = {lat: c.lat, lng: c.lng, zoom: lm.getZoom(),
                   s: b.getSouth(), w: b.getWest(), n: b.getNorth(), e: b.getEast()};
    } catch (e) {}
  }
  var f = document.createElement('iframe');
  f.style.cssText = 'position:absolute;top:0;left:0;width:100%;height:100%;border:none;visibility:hidden';
  var finished = false;
  function show() {
    if (finished) return;
    finished = true;
    f.style.visibility = 'visible';
    if (old.parentNode) old.remove();
    f.id = 'tae-map-frame';
    window._mapLoadedVersion = version;
    _mapRefreshBusy = false;
  }
  f.onload = function() {
    var lm2 = _leafletMap(f.contentWindow);
    // Keep the user's pan/zoom while the map shows the same area; when the server moved
    // the map elsewhere (new stream, new mission area) or zoomed further in, show that.
    var sameArea = false;
    if (lm2 && savedView) {
      try {
        var c2 = lm2.getCenter();
        sameArea = c2.lat >= savedView.s && c2.lat <= savedView.n &&
                   c2.lng >= savedView.w && c2.lng <= savedView.e;
      } catch (e) {}
    }
    if (sameArea && savedView.zoom >= lm2.getZoom()) {
      try { lm2.setView([savedView.lat, savedView.lng], savedView.zoom, {animate: false}); } catch (e) {}
    }
    // Show once the base tiles are drawn (or after 1.5 s at most)
    var tiles = null;
    if (lm2) lm2.eachLayer(function(l) { if (!tiles && l.getTileUrl) tiles = l; });
    if (tiles && tiles.isLoading && tiles.isLoading()) tiles.once('load', show);
    setTimeout(show, tiles ? 1500 : 100);
  };
  old.parentNode.style.position = 'relative';
  old.parentNode.appendChild(f);
  f.src = '/map?_ts=' + Date.now();
  setTimeout(function() {            // never stay busy: drop a map that did not load
    if (!finished) { finished = true; f.remove(); _mapRefreshBusy = false; }
  }, 10000);
}

// Only refresh during active streaming — map is static when stopped
window._bgMapRefreshId = setInterval(function() {
  if (window._streamRunning && document.getElementById('tae-map-frame')) refreshMap({ifChanged: true});
}, 20000);

function showPanel(id) {
  const p = document.getElementById(id);
  if (!p) return;
  p.style.display = 'flex';
  p.classList.remove('is-collapsed');
  p.style.height = p.dataset.prevH || '';
  // bring to front
  document.querySelectorAll('.tae-panel').forEach(function(x){x.classList.remove('is-focused');});
  p.classList.add('is-focused');
}
 
function closeImages() {
  const p = document.getElementById('tae-frame-panel');
  if (p) p.style.display = 'none';
}
 
/* Called by map marker click */
function openImages(detId) {
  showPanel('tae-frame-panel');
}
 
/* Timestamp used by map-refresh query param to bust cache */

// ══ Video panel helpers ═════════════════════════════════════════════════════════════════════════════════════════════════════

function closeVideoPanel() {
  var p = document.getElementById('tae-video-panel');
  if (p) p.style.display = 'none';
}

// ── Navbar stream button state ────────────────────────────────────────────────
function _setNavStreamBtn(running) {
  window._streamRunning = running;
  var btn = document.getElementById('navbar-stream-btn');
  if (!btn) return;
  if (running) {
    btn.lastChild.textContent = ' Stop';
    btn.classList.add('upload-btn-stop');
  } else {
    btn.lastChild.textContent = ' Start';
    btn.classList.remove('upload-btn-stop');
  }
}

// ── Readiness: Start stays "Preparing…" until models are loaded and the ──────
// mission request is parsed; the reason is shown next to the button.
function _pollReadiness() {
  if (window._readyPollId) return;
  var tick = function() {
    fetch('/readiness').then(function(r){ return r.json(); }).then(function(d) {
      var btn = document.getElementById('navbar-stream-btn');
      var ind = document.getElementById('ready-ind');
      window._taeReady = !!d.ready;
      if (btn && !window._streamRunning) {
        btn.disabled = !d.ready;
        btn.style.opacity = d.ready ? '' : '0.55';
        btn.title = d.ready ? '' : d.text;
        btn.lastChild.textContent = d.ready ? ' Start' : (' ' + (d.label || 'Preparing…'));
      }
      if (ind) { ind.textContent = d.text || ''; ind.style.display = d.ready ? 'none' : ''; }
      if (d.ready) { clearInterval(window._readyPollId); window._readyPollId = null; }
    }).catch(function(){});
  };
  tick();
  window._readyPollId = setInterval(tick, 1500);
}

// ── Navbar Start/Stop click ───────────────────────────────────────────────────
// Starts a run on the mission Source; opens Mission settings when it has none.
// Falls back to opening Mission settings if no URL is stored.
function navStreamToggle() {
  if (window._streamRunning) { stopStream(); return; }
  if (window._taeReady === false) { _pollReadiness(); return; }
  startStream(null);
}

// Trim spaces and one pair of surrounding quotes (Windows "Copy as path" adds them)
function stripQuotes(s) {
  s = (s || '').trim();
  if (s.length >= 2 && s[0] === s[s.length - 1] && (s[0] === '"' || s[0] === "'"))
    s = s.slice(1, -1).trim();
  return s;
}

// Start a run on the active mission's Source (set in Mission settings).
function startStream(event) {
  fetch('/stream/start', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: '{}'
  }).then(function(r){return r.json();}).then(function(d){
    if (d.ok) {
      _attachStreamView(d.motion);
    } else if (d.no_source) {
      var cogBtn = document.querySelector('.mission-cog');   // set the Source first
      if (cogBtn) cogBtn.click();
    } else if (/loading|Reading the mission/.test(d.error || '')) {
      _pollReadiness();          // not ready after all: show why on the button, no alert
    } else {
      alert('Stream error: ' + d.error);
    }
  });
}

// Live view of a running source: Video (and Monitor) panels plus the 2 s poll.
// Used when a run starts and when the page is loaded while one is running.
function _attachStreamView(motion) {
      _setNavStreamBtn(true);
      showPanel('tae-video-panel');
      if (motion) showPanel('tae-monitor-panel');   // motion markup lives in Monitor
      htmx.ajax('GET', '/stream/panel', {target: '#video-panel', swap: 'innerHTML'});
      if (window._streamPollId) clearInterval(window._streamPollId);
      window._streamPollId = setInterval(function() {
        fetch('/stream/updates')
          .then(function(r){ return r.json(); })
          .then(function(data) {
            if (!data.running) {
              clearInterval(window._streamPollId);
              window._streamPollId = null;
              _setNavStreamBtn(false);
              _markStreamEnded();
              var lbl0 = document.getElementById('stream-live-label');
              if (lbl0 && data.status_text) { lbl0.textContent = data.status_text; lbl0.style.color = 'var(--muted)'; }
              refreshMap({ifChanged: true});
              htmx.ajax('GET', '/detections_panel_content', {target: '#det-panel-list', swap: 'innerHTML'});
              var msgs = document.getElementById('tae-msgs');
              if (msgs && data.chat_html) msgs.insertAdjacentHTML('beforeend', data.chat_html);
              if (msgs && data.frame_count > 0) {
                var ts = new Date().toTimeString().slice(0,5);
                msgs.insertAdjacentHTML('beforeend',
                  '<div class="msg sys"><span class="msg-time">' + ts + '</span>' +
                  '<div class="msg-bubble">\u2713 Stream complete \u2014 ' + data.frame_count + ' frames processed</div></div>');
                if (typeof scrollChat === 'function') scrollChat();
              }
              return;
            }
            var lbl = document.getElementById('stream-live-label');
            if (lbl && data.status_text) {
              lbl.textContent = data.status_text;
              lbl.style.color = data.source_ended ? 'var(--muted)' : '#f87171';
            }
            if (data.source_ended) _markStreamEnded();
            if (data.frame_seq !== window._streamFrameSeq) {   // a new frame was indexed
              window._streamFrameSeq = data.frame_seq;
              var fimg = document.getElementById('stream-frame-img');
              if (fimg) fimg.src = '/serve_stream_frame?ts=' + Date.now();
              var ffc = document.getElementById('stream-frame-count');
              if (ffc) ffc.textContent = data.frame_count + ' frames';
            }
            if (data.pending) {
              refreshMap({ifChanged: true});
              htmx.ajax('GET', '/detections_panel_content',
                {target: '#det-panel-list', swap: 'innerHTML'});
              var img = document.getElementById('stream-frame-img');
              if (img) img.src = '/serve_stream_frame?ts=' + Date.now();
              var fc = document.getElementById('stream-frame-count');
              if (fc) fc.textContent = data.frame_count + ' frames';
            }
            if (data.chat_html) {
              var msgs = document.getElementById('tae-msgs');
              if (msgs) {
                msgs.insertAdjacentHTML('beforeend', data.chat_html);
                if (typeof scrollChat === 'function') scrollChat();
              }
            }
            if (data.frame_count > 0) _setStatusBadge(data.frame_count);
          })
          .catch(function(){});
      }, 2000);
}

// Navbar status badge (top right).  Only this badge: the mission dropdown has
// status dots of its own.
function _setStatusBadge(frames) {
  var badge = document.getElementById('tae-status');
  if (!badge) return;
  var dot = badge.querySelector('.sdot');
  if (dot) dot.classList.add('active');
  badge.lastChild.textContent = 'Index ready \u00b7 ' + frames + ' frames';
}

// The source has ended (analysis may still be finishing): the header and the
// navbar button stop saying "live" / "Stop".
function _markStreamEnded() {
  var hdr = document.getElementById('stream-header-label');
  if (hdr) { hdr.textContent = '\u23F9 Stream ended'; hdr.style.color = 'var(--muted)'; }
  if (window._streamRunning) _setNavStreamBtn(false);
  // Detection / VLM checks may still be running: the button shows "Analysing…"
  // (disabled) until /readiness reports them done, like model loading at startup.
  _pollReadiness();
}

function stopStream() {
  fetch('/stream/stop', {method:'POST'})
    .then(function(){
      _setNavStreamBtn(false);
      htmx.ajax('GET', '/video_panel', {target: '#video-panel', swap: 'innerHTML'});
      if (window._streamPollId) {
        clearInterval(window._streamPollId);
        window._streamPollId = null;
      }
    });
}

// ── Video playback ────────────────────────────────────────────────────────────
var _videoDets = [];

function onVideoMeta() {
  fetch('/video_detections').then(function(r){return r.json();}).then(function(data){
    _videoDets = data;
    _drawTimeline();
    _initTimelineTooltip();
    refreshDetPanel();
    // If no detections yet (server still restoring state), retry once after 3s
    if (!data.length) {
      setTimeout(function() {
        fetch('/video_detections').then(function(r){return r.json();}).then(function(d){
          if (d.length) { _videoDets = d; _drawTimeline(); refreshDetPanel(); }
        });
      }, 3000);
    }
  });
}

function onVideoTime() {
  var v = document.getElementById('tae-video');
  var el = document.getElementById('vtime');
  if (v && el) {
    var s = Math.floor(v.currentTime);
    el.textContent = Math.floor(s/60) + ':' + String(s%60).padStart(2,'0');
  }
  _drawBbox();
}

function seekVideo(event) {
  var canvas = document.getElementById('timeline-canvas');
  var v = document.getElementById('tae-video');
  if (!canvas || !v || !v.duration) return;
  var rect = canvas.getBoundingClientRect();
  v.currentTime = ((event.clientX - rect.left) / rect.width) * v.duration;
}

function _drawTimeline() {
  var canvas = document.getElementById('timeline-canvas');
  if (!canvas) return;
  var ctx = canvas.getContext('2d');
  var v = document.getElementById('tae-video');
  if (!v || !v.duration) return;
  var W = canvas.offsetWidth, H = 36;
  canvas.width = W; canvas.height = H;
  ctx.fillStyle = '#1b1d30';
  ctx.fillRect(0,0,W,H);
  _videoDets.forEach(function(d) {
    if (d.timestamp_ms == null) return;
    var x = (d.timestamp_ms / (v.duration * 1000)) * W;
    ctx.fillStyle = d.color || '#4ade80';
    ctx.fillRect(Math.max(0, x-2), 4, 4, H-8);
  });
}

function _drawBbox() {
  var canvas = document.getElementById('bbox-canvas');
  var v = document.getElementById('tae-video');
  if (!canvas || !v) return;
  var ctx = canvas.getContext('2d');
  canvas.width  = canvas.offsetWidth;
  canvas.height = canvas.offsetHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  var nowMs = v.currentTime * 1000, tol = 2000;
  var frameW = v.videoWidth  || 1920;
  var frameH = v.videoHeight || 1080;

  // Compute the actual video-content rect inside the canvas
  // (object-fit:contain adds letterbox / pillarbox bars)
  var cW = canvas.width, cH = canvas.height;
  var vAspect = frameW / frameH;
  var cAspect = cW / cH;
  var vx, vy, vw, vh;
  if (vAspect > cAspect) {
    // wider than canvas — bars top & bottom
    vw = cW; vh = cW / vAspect;
    vx = 0;  vy = (cH - vh) / 2;
  } else {
    // taller than canvas — bars left & right
    vh = cH; vw = cH * vAspect;
    vy = 0;  vx = (cW - vw) / 2;
  }
  var sx = vw / frameW;
  var sy = vh / frameH;

  _videoDets.forEach(function(d) {
    if (d.timestamp_ms == null) return;
    if (Math.abs(d.timestamp_ms - nowMs) > tol) return;
    var b = d.bbox;
    if (!b || b.length !== 4) return;

    // bbox is relative to the tile; tile is positioned in the full frame
    var tx = d.tile_x || 0, ty = d.tile_y || 0;
    var x1 = vx + (tx + b[0]) * sx;
    var y1 = vy + (ty + b[1]) * sy;
    var x2 = vx + (tx + b[2]) * sx;
    var y2 = vy + (ty + b[3]) * sy;

    ctx.strokeStyle = d.color || '#4ade80';
    ctx.lineWidth = Math.max(1.5, 2 * sx);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  });
}


// ══ Detection selection — syncs Frame, Video, Map ═════════════════════════
function selectDetection(detId, lat, lon, tsMs) {
  // Frame panel: load detection image
  htmx.ajax('GET', '/images/' + detId, {target: '#tae-imgpanel', swap: 'innerHTML'});
  showPanel('tae-frame-panel');

  // Video: seek to timestamp; only reveal panel if hidden (don't reset its size)
  var v = document.getElementById('tae-video');
  if (v && tsMs != null) {
    v.currentTime = tsMs / 1000;
    var _vp = document.getElementById('tae-video-panel');
    if (_vp && (_vp.style.display === 'none' || _vp.classList.contains('is-collapsed'))) {
      showPanel('tae-video-panel');
    }
  }

  // Map: recentre (rebuilds map server-side, then refreshes iframe)
  fetch('/set_map_focus?det_id=' + encodeURIComponent(detId))
    .then(function(r) { return r.json(); })
    .then(function(d) { if (d.ok) refreshMap(); });

  // Highlight selected row
  document.querySelectorAll('.det-row').forEach(function(r) {
    r.classList.remove('det-row-active');
  });
  var row = document.getElementById('det-row-' + detId);
  if (row) {
    row.classList.add('det-row-active');
    row.scrollIntoView({behavior: 'smooth', block: 'nearest'});
  }
}

// ══ Detection panel refresh (called after a query completes) ══════════════
function refreshDetPanel() {
  var el = document.getElementById('det-panel-list');
  if (el) htmx.ajax('GET', '/detections_panel_content', {target: '#det-panel-list', swap: 'innerHTML'});
}

// ══ Timeline tooltip ═══════════════════════════════════════════════════════
var _ttEl = null;

function _initTimelineTooltip() {
  var canvas = document.getElementById('timeline-canvas');
  if (!canvas || canvas._ttInit) return;
  canvas._ttInit = true;

  if (!_ttEl) {
    _ttEl = document.createElement('div');
    _ttEl.id = 'timeline-tooltip';
    document.body.appendChild(_ttEl);
  }

  canvas.addEventListener('mousemove', function(e) {
    var v = document.getElementById('tae-video');
    if (!v || !v.duration || !_videoDets.length) {
      _ttEl.style.display = 'none'; return;
    }
    var rect   = canvas.getBoundingClientRect();
    var pct    = (e.clientX - rect.left) / rect.width;
    var hoverMs = pct * v.duration * 1000;
    var tol    = v.duration * 1000 * 0.025;  // 2.5% of total duration

    var near = _videoDets.filter(function(d) {
      return d.timestamp_ms != null && Math.abs(d.timestamp_ms - hoverMs) < tol;
    });

    if (!near.length) { _ttEl.style.display = 'none'; return; }

    _ttEl.innerHTML = near.map(function(d) {
      var ts = '';
      if (d.timestamp_ms != null) {
        var s = Math.floor(d.timestamp_ms / 1000);
        ts = ' <span style="color:var(--muted)">'+Math.floor(s/60)+':'+(''+(s%60)).padStart(2,'0')+'</span>';
      }
      var sym = d.confirmed ? '●' : '○';
      return '<span style="color:' + (d.color||'#4ade80') + '">' + sym + '</span> ' + d.label + ts;
    }).join('<br>');

    _ttEl.style.display = 'block';
    _ttEl.style.left    = (e.clientX + 14) + 'px';
    _ttEl.style.top     = (e.clientY - _ttEl.offsetHeight - 8) + 'px';
  });

  canvas.addEventListener('mouseleave', function() {
    if (_ttEl) _ttEl.style.display = 'none';
  });

  // Also make timeline clickable to both seek AND open nearest detection
  canvas.addEventListener('click', function(e) {
    var v = document.getElementById('tae-video');
    if (!v || !v.duration) return;
    var rect   = canvas.getBoundingClientRect();
    var pct    = (e.clientX - rect.left) / rect.width;
    var hoverMs = pct * v.duration * 1000;
    var tol    = v.duration * 1000 * 0.025;

    var near = _videoDets.filter(function(d) {
      return d.timestamp_ms != null && Math.abs(d.timestamp_ms - hoverMs) < tol;
    });
    if (near.length) {
      var d = near[0];
      selectDetection(d.id, d.lat, d.lon, d.timestamp_ms);
    }
  }, true);  // capture so it fires before the existing onclick seekVideo
}


// ══ Mission selector ══════════════════════════════════════════════════════
function toggleMissionDrop(e) {
  e.stopPropagation();
  var drop = document.getElementById('mission-drop');
  if (!drop) return;
  drop.classList.toggle('open');
}

// Close mission drop when clicking elsewhere
document.addEventListener('click', function(e) {
  var drop = document.getElementById('mission-drop');
  if (drop && !drop.closest('.mission-selector').contains(e.target)) {
    drop.classList.remove('open');
  }
});

// ══ Settings drawer ════════════════════════════════════════════════════════
function openDrawer(missionId) {
  document.getElementById('mission-drop').classList.remove('open');
  var overlay = document.getElementById('drawer-overlay');
  var panel   = document.getElementById('drawer-panel');
  var content = document.getElementById('drawer-content');
  if (!overlay || !panel || !content) return;
  overlay.classList.add('open');
  panel.classList.add('open');
  htmx.ajax('GET', '/missions/' + missionId + '/drawer',
    {target: '#drawer-content', swap: 'innerHTML'}).then(sourceInfo);
}

// ── Mission Source (drawer) ───────────────────────────────────────────────────
// What the Source field points at, checked on the server: refreshed on open and
// whenever the field changes.
function sourceInfo() {
  var el = document.getElementById('drawer-source');
  var out = document.getElementById('source-info');
  if (!el || !out) return;
  el.value = stripQuotes(el.value);
  fetch('/source_info?source=' + encodeURIComponent(el.value))
    .then(function(r){ return r.json(); })
    .then(function(d){
      out.textContent = d.text || '';
      out.style.color = d.ok ? 'var(--muted)' : '#f87171';
    }).catch(function(){});
}


function closeDrawer() {
  var overlay = document.getElementById('drawer-overlay');
  var panel   = document.getElementById('drawer-panel');
  if (overlay) overlay.classList.remove('open');
  if (panel)   panel.classList.remove('open');
}

// ── Mission actions: switch, create, save, archive, delete ───────────────────
// The overlay stays until the page reloads, so a slow switch (a run being stopped)
// never looks like nothing happened.  When the server answers 409 {needs_stop},
// the mission has a run going: ask, and send again with stop_run=1 if confirmed.
function _missionBusy(text) {
  var o = document.getElementById('mission-busy');
  if (!text) { if (o) o.remove(); return; }
  if (!o) {
    o = document.createElement('div');
    o.id = 'mission-busy';
    o.innerHTML = '<div class="mission-busy-box"><span class="spinner"></span><span></span></div>';
    document.body.appendChild(o);
  }
  o.querySelector('.mission-busy-box span:last-child').textContent = text;
}

function _missionFields(selector) {
  var fd = new FormData();
  if (!selector) return fd;
  document.querySelectorAll(selector).forEach(function(el) {
    if (!el.name) return;
    if ((el.type === 'checkbox' || el.type === 'radio') && !el.checked) return;
    fd.append(el.name, el.name === 'source' ? stripQuotes(el.value) : el.value);
  });
  return fd;
}

function missionRequest(method, url, fields, busyText, keepDrawer) {
  var drop = document.getElementById('mission-drop');
  if (drop) drop.classList.remove('open');
  if (!keepDrawer) closeDrawer();
  var send = function(stopRun) {
    var fd = _missionFields(fields);
    if (stopRun) fd.append('stop_run', '1');
    _missionBusy(stopRun ? 'Stopping the run… then ' + busyText.charAt(0).toLowerCase()
                           + busyText.slice(1) : busyText);
    return fetch(url, {method: method, body: fd})
      .then(function(r){ return r.text().then(function(t){ return {status: r.status, ok: r.ok, text: t}; }); });
  };
  var handle = function(res) {
    if (res.ok) { location.reload(); return; }
    _missionBusy(null);
    var d = null;
    try { d = JSON.parse(res.text); } catch (e) {}
    if (res.status === 409 && d && d.needs_stop) {
      if (confirm(d.text)) return send(true).then(handle);
      return;
    }
    alert((res.text || ('HTTP ' + res.status)).slice(0, 400));
  };
  send(false).then(handle).catch(function(e) {
    _missionBusy(null);
    alert('No answer from TAE: ' + e);
  });
}

function toggleDeleteConfirm() {
  var box = document.getElementById('del-confirm-box');
  if (box) box.classList.toggle('open');
}

""" + "window._mapTs = () => Date.now();" + """
""")