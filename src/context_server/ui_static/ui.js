// Polygentic control center, watch-only. Every value from the server is shown as text
// (textContent or the canvas pixel font), never parsed as markup.
{
const WD = ['#0c0b1d', '#262447', '#4b4880', '#a3a0d4'];
const PAL = {
  claude: ['#1c0f0a', '#7a3a1f', '#d9824b', '#ffe0b5'],
  codex: ['#0b1719', '#2c5b5f', '#79b8ae', '#e4fff5'],
  copilot: ['#1a0d22', '#57286a', '#ae72c6', '#f5dbff'],
  other: ['#121212', '#4a4a4a', '#9a9a9a', '#f0f0f0']
};
const SHAPE = {claude: 'claude', codex: 'codex', copilot: 'copilot'};
const GOLD = '#ffcc33', RED = '#ff5a5f', GREEN = '#6ee7a8', FIRE = '#ff9b3d', PAPER = '#f4f1ff';
const BOOK = {finding: '#4cc9f0', handoff: GREEN, decision: GOLD, constraint: RED, lesson: '#f78cff', unresolved: FIRE};
const HATS = ['#ff6b6b', '#ffd166', '#4cc9f0', '#80ed99', '#f78cff', '#ff9f1c'];
const BODY = {
  claude: ['.....000000.....', '...0033333300...', '..033333333330..', '..033033330330..', '..033033330330..', '..023333333320..', '..022333333220..', '...0222222220...', '....00222200....', '.....012210.....', '....01222210....'],
  codex: ['...0000000000...', '...0222222220...', '...0233333320...', '...0230330320...', '...0233333320...', '...0231111320...', '...0222222220...', '...0000000000...', '....01222210....', '...0122222210...', '...0012222100...'],
  copilot: ['....00000000....', '...0222222220...', '..002222222200..', '..011100001110..', '..013310013310..', '..011102201110..', '...0233333320...', '....02333320....', '.....000000.....', '....01222210....', '...0122222210...']
};
const LEGS = [['....010..010....', '....000..000....'], ['.....010.010....', '.....000.000....']];
const ICON = {
  '!': ['..1..', '..1..', '..1..', '.....', '..1..'], eyes: ['.....', '11.11', '11.11', '.....', '.....'],
  x: ['1...1', '.1.1.', '..1..', '.1.1.', '1...1'], ok: ['.....', '....1', '...1.', '1.1..', '.1...'],
  book: ['111..', '1.11.', '1..11', '1..11', '11111'], env: ['11111', '11.11', '1.1.1', '1...1', '11111'],
  dots: ['.....', '.....', '1.1.1', '.....', '.....'], scroll: ['.111.', '1.1.1', '.111.', '..1..', '.111.'],
  shrug: ['1...1', '.1.1.', '.....', '.111.', '1...1']
};
// A 3x5 pixel font, so the canvas needs no web font.
const FONT = {
  A: '010101111101101', B: '110101110101110', C: '011100100100011', D: '110101101101110', E: '111100110100111',
  F: '111100110100100', G: '011100101101011', H: '101101111101101', I: '111010010010111', J: '001001001101010',
  K: '101101110101101', L: '100100100100111', M: '101111111101101', N: '110101101101101', O: '010101101101010',
  P: '110101110100100', Q: '010101101110011', R: '110101110101101', S: '011100010001110', T: '111010010010010',
  U: '101101101101111', V: '101101101101010', W: '101101101111101', X: '101101010101101', Y: '101101010010010',
  Z: '111001010100111', 0: '111101101101111', 1: '010110010010111', 2: '110001010100111', 3: '110001010001110',
  4: '101101111001001', 5: '111100110001110', 6: '011100110101010', 7: '111001010010010', 8: '010101010101010',
  9: '010101011001110', '-': '000000111000000', '_': '000000000000111', '.': '000000000000010', ':': '000010000010000',
  '+': '000010111010000', '/': '001001010100100', ' ': '000000000000000', '?': '110001010000010', '(': '010100100100010',
  ')': '010001001001010', '!': '010010010000010', "'": '010010000000000', ',': '000000000010100', '#': '101111101111101',
  '&': '010101010101011', '=': '000111000111000', '@': '010101111100011'
};
const COLS = 3, ROOM_W = 96, ROOM_H = 84, ROW_STEP = 112, LEFT = 16, LW = LEFT + COLS * (ROOM_W + 8);
const IDLE_MS = 15 * 60 * 1000;

const $ = id => document.getElementById(id);
const cv = $('cv'), ctx = cv.getContext('2d');
let k = 3, LH = 120;

// ---------- data ----------
let world = null, history = [], cursor = -1, live = true, paused = false, unseen = 0, csrf = '';
let S = null, layout = {rooms: {}, rows: 1, order: []}, sel = null, tab = 'inspect', openBody = null;
const bodies = {};
const time = row => Date.parse(row.at);
const sharedType = t => t === 'project' || t === 'shared';

function baseState() {
  const st = {sessions: {}, spaces: {}, invites: {}};
  for (const s of world.sessions) st.sessions[s.id] = {id: s.id, provider: s.provider, label: s.label, created: Date.parse(s.created_at), snapSeen: Date.parse(s.last_seen_at)};
  for (const sp of world.spaces) st.spaces[sp.id] = {id: sp.id, name: sp.name, type: sp.type, created: Date.parse(sp.created_at), archived: !!sp.archived_at, owner: sp.owner_session_id, members: new Set(sp.members), records: sp.record_count, snapCheckpoint: sp.checkpoint, recent: sp.recent_records};
  return st;
}
function ensureSession(st, who) { if (who && !st.sessions[who.id]) st.sessions[who.id] = {id: who.id, provider: who.provider, label: who.label, created: 0, snapSeen: 0}; }
// A record_put row is written for every revision; only the first one adds a record.
const isNewRecord = r => !r.record || r.record.revision == null || r.record.revision === 1;
// Checkpoints are written to a session's private space, so they show in the room where
// that session is at the time.
function firstRoom(st, id) {
  const first = Object.values(st.spaces).filter(sp => !sp.archived && sp.members.has(id)).sort((a, b) => a.created - b.created)[0];
  return first ? first.id : null;
}
function forward(st, r) {
  ensureSession(st, r.actor); ensureSession(st, r.subject);
  const sp = r.space && st.spaces[r.space.id], subj = r.subject && r.subject.id;
  switch (r.verb) {
    case 'space_created': if (r.space && sharedType(r.space.type) && !sp) st.spaces[r.space.id] = {id: r.space.id, name: r.space.name, type: r.space.type, created: time(r), archived: false, owner: subj, members: new Set([subj]), records: 0, snapCheckpoint: null, recent: []}; break;
    case 'space_invited': if (sp) st.invites[sp.id + ' ' + subj] = true; break;
    case 'space_accepted': if (sp) { sp.members.add(subj); delete st.invites[sp.id + ' ' + subj]; } break;
    case 'space_revoked': case 'space_left': if (sp) sp.members.delete(subj); break;
    case 'space_archived': if (sp) sp.archived = true; break;
    case 'record_put': if (sp && isNewRecord(r)) sp.records++; break;
    case 'record_superseded': case 'record_deleted': if (sp) sp.records = Math.max(0, sp.records - 1); break;
  }
}
function backward(st, r) {
  const sp = r.space && st.spaces[r.space.id], subj = r.subject && r.subject.id;
  switch (r.verb) {
    case 'session_registered': if (r.actor) delete st.sessions[r.actor.id]; break;
    case 'space_created': if (sp) delete st.spaces[sp.id]; break;
    case 'space_invited': if (sp) delete st.invites[sp.id + ' ' + subj]; break;
    case 'space_accepted': if (sp) { sp.members.delete(subj); st.invites[sp.id + ' ' + subj] = true; } break;
    case 'space_revoked': case 'space_left': if (sp) sp.members.add(subj); break;
    case 'space_archived': if (sp) sp.archived = false; break;
    case 'record_put': if (sp && isNewRecord(r)) sp.records = Math.max(0, sp.records - 1); break;
    case 'record_superseded': case 'record_deleted': if (sp) sp.records++; break;
  }
}
const STATUS = {request_created: 'pending', request_claimed: 'claimed', request_released: 'pending', request_completed: 'completed', request_declined: 'declined', request_cancelled: 'cancelled', request_expired: 'expired'};
function derive(idx) {
  const st = baseState(), asOf = world.as_of;
  let base = -1;
  for (let i = 0; i < history.length && history[i].id <= asOf; i++) base = i;
  if (idx >= base) for (let i = base + 1; i <= idx; i++) forward(st, history[i]);
  else for (let i = base; i > idx; i--) backward(st, history[i]);
  const now = idx >= 0 && idx < history.length ? time(history[idx]) : Date.now();
  st.now = live && idx === history.length - 1 ? Date.now() : now;
  // Requests: the snapshot gives each request's state at as_of. Status rows set a status
  // outright, so folding a request's rows up to the cursor over a starting state gives its
  // state at the cursor. A request with rows after the cursor but none before it was still
  // open then, as far as the loaded history can tell.
  const reqs = {};
  for (const q of world.requests) reqs[q.id] = {id: q.id, space: q.space_id, from: q.from, to: q.to, kind: q.kind, title: q.title, status: q.status, seen: q.seen, expires: Date.parse(q.expires_at), created: Date.parse(q.created_at)};
  const byReq = new Map();
  history.forEach((r, i) => {
    if (!r.request) return;
    const e = byReq.get(r.request.id) || {before: [], after: false, createdAfter: false};
    if (i <= idx) e.before.push(r); else { e.after = true; if (r.verb === 'request_created') e.createdAfter = true; }
    byReq.set(r.request.id, e);
  });
  for (const [id, e] of byReq) {
    if (e.createdAfter) { delete reqs[id]; continue; }
    if (!e.before.length) { if (e.after && reqs[id]) Object.assign(reqs[id], {status: 'pending', seen: false}); continue; }
    const first = e.before[0], q = first.request;
    let cur = reqs[id];
    if (!cur || first.verb === 'request_created' || e.after) cur = reqs[id] = Object.assign(cur || {id, space: first.space && first.space.id, from: q.from, to: q.to, kind: q.kind, title: q.title, expires: Date.parse(q.expires_at), created: time(first)}, {status: 'pending', seen: false});
    for (const r of e.before) { if (STATUS[r.verb]) cur.status = STATUS[r.verb]; if (r.verb === 'request_seen') cur.seen = true; }
  }
  for (const q of Object.values(reqs)) if ((q.status === 'pending' || q.status === 'claimed') && q.expires <= st.now) q.status = 'expired';
  st.requests = reqs;
  // Where each session is, when it was last seen, and each room's latest checkpoint.
  st.lastSeen = {}; st.room = {}; st.checkpoint = {};
  for (let i = 0; i <= idx && i < history.length; i++) {
    const r = history[i], a = r.actor && r.actor.id;
    if (a) st.lastSeen[a] = time(r);
    if (a && r.space && st.spaces[r.space.id] && st.spaces[r.space.id].members.has(a) && !st.spaces[r.space.id].archived) st.room[a] = r.space.id;
    if (r.verb === 'checkpoint_put' && a) { const rm = st.room[a] || firstRoom(st, a); if (rm) st.checkpoint[rm] = {title: r.record && r.record.title, by: a, at: time(r)}; }
  }
  for (const s of Object.values(st.sessions)) {
    st.lastSeen[s.id] = Math.max(st.lastSeen[s.id] || 0, s.snapSeen <= st.now ? s.snapSeen : 0, s.created <= st.now ? s.created : 0);
    const rm = st.room[s.id];
    if (!rm || !st.spaces[rm] || st.spaces[rm].archived || !st.spaces[rm].members.has(s.id)) {
      st.room[s.id] = firstRoom(st, s.id);
    }
  }
  for (const sp of Object.values(st.spaces)) if (!st.checkpoint[sp.id] && sp.snapCheckpoint && Date.parse(sp.snapCheckpoint.created_at) <= st.now) st.checkpoint[sp.id] = {title: sp.snapCheckpoint.title, by: sp.snapCheckpoint.author_session_id, at: Date.parse(sp.snapCheckpoint.created_at)};
  return st;
}

// ---------- layout ----------
function relayout() {
  const spaces = Object.values(S.spaces).sort((a, b) => (a.archived - b.archived) || (a.created - b.created));
  const rooms = {};
  spaces.forEach((sp, i) => { const c = i % COLS, r = Math.floor(i / COLS); rooms[sp.id] = {x: LEFT + c * (ROOM_W + 8), y: 8 + r * ROW_STEP, w: ROOM_W, h: ROOM_H, row: r}; });
  const rows = Math.max(1, Math.ceil(spaces.length / COLS));
  layout = {rooms, rows, order: spaces.map(sp => sp.id)};
  const h = 8 + rows * ROW_STEP;
  if (h !== LH) { LH = h; resize(); }
}
const hallY = row => 8 + row * ROW_STEP + ROOM_H + 14;
const lobbyRow = () => layout.rows - 1;
function door(id) { const R = layout.rooms[id]; return {x: R.x + R.w / 2, y: R.y + R.h - 2}; }
function regionOf(p) {
  for (const [id, R] of Object.entries(layout.rooms)) if (p.x >= R.x && p.x <= R.x + R.w && p.y >= R.y && p.y <= R.y + R.h + 1) return {room: id, row: R.row};
  return {room: null, row: Math.max(0, Math.min(layout.rows - 1, Math.round((p.y - 8 - ROOM_H - 14) / ROW_STEP)))};
}
function route(from, to) {
  const a = regionOf(from), b = regionOf(to);
  if (a.room && a.room === b.room) return [to];
  const pts = [];
  if (a.room) { const d = door(a.room); pts.push(d, {x: d.x, y: hallY(a.row)}); }
  else pts.push({x: from.x, y: hallY(a.row)});
  if (a.row !== b.row) pts.push({x: 8, y: hallY(a.row)}, {x: 8, y: hallY(b.row)});
  if (b.room) { const d = door(b.room); pts.push({x: d.x, y: hallY(b.row)}, d); }
  else pts.push({x: to.x, y: hallY(b.row)});
  pts.push(to);
  return pts;
}
function slotPos(sid) {
  const claimed = Object.values(S.requests).find(q => q.to === sid && q.status === 'claimed' && layout.rooms[q.space]);
  if (claimed) { const R = layout.rooms[claimed.space]; return {x: R.x + R.w - 17, y: R.y + 29}; }
  const room = S.room[sid];
  if (room && layout.rooms[room]) {
    const same = Object.keys(S.sessions).filter(id => S.room[id] === room), i = same.indexOf(sid), R = layout.rooms[room];
    const col = i % 3, row = Math.floor(i / 3) % 2;
    // Stagger the middle column so neighbouring name tags never touch.
    return {x: R.x + 18 + col * 30, y: R.y + 44 + (col === 1 ? 8 : 0) + row * 22};
  }
  const bench = Object.keys(S.sessions).filter(id => !S.room[id]), i = bench.indexOf(sid);
  return {x: LEFT + 12 + (i % 12) * 26, y: hallY(lobbyRow()) + 7};
}

// ---------- sprites and drawing ----------
const spriteCache = {};
function sprite(provider, frame) {
  const shape = SHAPE[provider] || 'codex', pal = PAL[provider] || PAL.other, key = provider + frame;
  if (spriteCache[key]) return spriteCache[key];
  const c = document.createElement('canvas'); c.width = 16; c.height = 16;
  const g = c.getContext('2d');
  ['', '', '', ...BODY[shape], ...LEGS[frame]].forEach((r, y) => [...r].forEach((ch, x) => { if (ch !== '.') { g.fillStyle = pal[+ch]; g.fillRect(x, y, 1, 1); } }));
  return (spriteCache[key] = c);
}
function hatOf(label) { let h = 0; for (const ch of label) h = (h * 31 + ch.charCodeAt(0)) >>> 0; return HATS[h % HATS.length]; }
const rect = (x, y, w, h, c) => { ctx.fillStyle = c; ctx.fillRect(Math.round(x), Math.round(y), w, h); };
function textWidth(s) { return Math.max(0, String(s).length * 4 - 1); }
function text(s, x, y, c, align) {
  const str = String(s).toUpperCase();
  let x0 = Math.round(align === 'center' ? x - textWidth(str) / 2 : align === 'right' ? x - textWidth(str) : x);
  ctx.fillStyle = c;
  for (const ch of str) {
    const g = FONT[ch] || FONT['?'];
    for (let j = 0; j < 15; j++) if (g[j] === '1') ctx.fillRect(x0 + (j % 3), Math.round(y) + Math.floor(j / 3), 1, 1);
    x0 += 4;
  }
}
function clip(s, n) { s = String(s || ''); return s.length > n ? s.slice(0, n - 1) + '.' : s; }
function icon(kind, x, y, c) { (ICON[kind] || []).forEach((r, j) => [...r].forEach((ch, i) => { if (ch === '1') rect(x + i, y + j, 1, 1, c); })); }
function envelope(x, y, isEnv) { rect(x - 4, y - 3, 8, 6, WD[0]); rect(x - 3, y - 2, 6, 4, isEnv ? '#ffe9b0' : PAPER); rect(x - 1, y - 1, 2, 1, WD[2]); }

const A = {}, FX = [];
const now = () => Date.now();
function anim(id) { return A[id] || (A[id] = {pos: slotPos(id), path: [], hold: 0, bubble: null}); }
function goTo(id, p, holdMs, bub) { const a = anim(id); a.path = route(a.pos, p); a.holdFor = holdMs || 0; a.pendingBubble = bub || null; }
function bubble(id, kind, ms, color) { if (S.sessions[id]) anim(id).bubble = {kind, until: now() + ms, color}; }
function head(id) { const p = anim(id).pos; return {x: p.x, y: p.y - 14}; }
function animate(r) {
  const a = r.actor && r.actor.id, R = r.space && layout.rooms[r.space.id], subj = r.subject && r.subject.id, q = r.request;
  if (a && !S.sessions[a]) return;
  switch (r.verb) {
    case 'record_put': if (R) { goTo(a, {x: R.x + 20, y: R.y + 30}, 900, 'book'); FX.push({type: 'flash', room: r.space.id, t0: now() + 600}); } else bubble(a, 'book', 1400); break;
    case 'checkpoint_put': { const H = S.room[a] && layout.rooms[S.room[a]]; if (H) { goTo(a, {x: H.x + H.w - 28, y: H.y + H.h - 6}, 1200); FX.push({type: 'flare', room: S.room[a], t0: now() + 700}); } else bubble(a, 'book', 1400); break; }
    case 'context_read': case 'context_searched': case 'context_assembled': {
      const home = S.room[a] && layout.rooms[S.room[a]];
      if (home) goTo(a, {x: home.x + 20, y: home.y + 30}, 1300, 'eyes'); else bubble(a, 'eyes', 1400);
      break;
    }
    case 'request_created': if (subj && S.sessions[subj]) FX.push({type: 'letter', from: head(a), to: head(subj), t0: now(), dur: 1100}); break;
    case 'request_seen': bubble(a, 'eyes', 1600); break;
    case 'request_claimed': bubble(a, 'dots', 1600); break;
    case 'request_completed': if (q && S.sessions[q.from]) { const p = anim(q.from).pos; goTo(a, {x: p.x + 10, y: p.y}, 1100, 'scroll'); } if (R) FX.push({type: 'flash', room: r.space.id, t0: now() + 1400}); break;
    case 'request_declined': bubble(a, 'shrug', 1800, RED); break;
    case 'request_cancelled': case 'request_expired': if (subj) bubble(subj, 'x', 1500, RED); break;
    case 'space_invited': if (subj && S.sessions[subj] && a) { const p = anim(subj).pos; goTo(a, {x: p.x - 12, y: p.y}, 1000, 'env'); } break;
    case 'space_accepted': bubble(subj || a, 'ok', 1500, GREEN); break;
    case 'space_left': case 'space_revoked': bubble(subj || a, 'x', 1500, RED); break;
    case 'session_registered': case 'session_resumed': bubble(a, 'ok', 1400, GREEN); break;
  }
}
function snap() { for (const id of Object.keys(A)) if (!S.sessions[id]) delete A[id]; for (const id of Object.keys(S.sessions)) { const a = anim(id); a.pos = slotPos(id); a.path = []; a.bubble = null; a.hold = 0; } FX.length = 0; }

function drawRoom(id, R, t) {
  const sp = S.spaces[id], dark = sp.archived, floor = dark ? '#16152c' : WD[2];
  rect(R.x, R.y, R.w, R.h, WD[1]);
  rect(R.x + 2, R.y + 8, R.w - 4, R.h - 10, floor);
  for (let yy = R.y + 12; yy < R.y + R.h - 4; yy += 8) for (let xx = R.x + 6 + ((yy / 8) % 2) * 4; xx < R.x + R.w - 4; xx += 8) rect(xx, yy, 1, 1, dark ? WD[1] : '#5a5791');
  rect(R.x + 2, R.y + 7, R.w - 4, 1, dark ? WD[2] : WD[3]);
  const d = door(id); rect(d.x - 6, R.y + R.h - 2, 12, 2, floor);
  text(clip(sp.name, 22), R.x + 4, R.y + 1, dark ? WD[2] : WD[3]);
  rect(R.x + 5, R.y + 10, 30, 13, WD[0]); rect(R.x + 6, R.y + 16, 28, 1, WD[1]);
  const books = Math.min(sp.records, 26), types = (sp.recent || []).map(r => r.record_type);
  for (let i = 0; i < books; i++) rect(R.x + 7 + (i % 13) * 2, R.y + 11 + (i < 13 ? 0 : 6), 1, 5, BOOK[types[i % Math.max(1, types.length)]] || WD[3]);
  if (FX.some(f => f.type === 'flash' && f.room === id && t > f.t0 && t < f.t0 + 900)) { ctx.globalAlpha = .6; rect(R.x + 5, R.y + 10, 30, 13, GOLD); ctx.globalAlpha = 1; }
  rect(R.x + R.w - 28, R.y + 12, 22, 5, WD[0]); rect(R.x + R.w - 27, R.y + 13, 20, 3, '#6b4a2e'); rect(R.x + R.w - 26, R.y + 17, 1, 4, WD[0]); rect(R.x + R.w - 9, R.y + 17, 1, 4, WD[0]);
  const fx = R.x + R.w - 14, fy = R.y + R.h - 10;
  rect(fx - 4, fy + 3, 9, 2, '#6b4a2e'); rect(fx - 3, fy + 2, 7, 1, WD[0]);
  if (S.checkpoint[id] && !dark) {
    const flare = FX.some(f => f.type === 'flare' && f.room === id && t > f.t0 && t < f.t0 + 2200), fr = Math.floor(t / 180) % 2, hgt = flare ? 9 : 5;
    rect(fx - 2, fy + 3 - hgt, 5, hgt - 1, FIRE); rect(fx - 1 + fr, fy + 2 - hgt, 2, 3, flare ? GOLD : '#ffd59a'); rect(fx, fy - 1, 1, 2, PAPER);
    if (flare) { ctx.globalAlpha = .25; rect(fx - 10, fy - 10, 21, 16, GOLD); ctx.globalAlpha = 1; }
  }
  if (dark) { ctx.globalAlpha = .55; rect(R.x, R.y + 8, R.w, R.h - 8, '#000'); ctx.globalAlpha = 1; text('archived', R.x + R.w / 2, R.y + R.h / 2 - 2, WD[2], 'center'); }
  if (sel && sel.type === 'room' && sel.id === id) { ctx.strokeStyle = GOLD; ctx.lineWidth = 1; ctx.strokeRect(R.x + .5, R.y + .5, R.w - 1, R.h - 1); }
}
function isIdle(id, t) { return t - (S.lastSeen[id] || 0) > IDLE_MS && !Object.values(S.requests).some(q => q.to === id && q.status === 'claimed'); }
function drawAgent(id, t) {
  const s = S.sessions[id], a = anim(id), moving = a.path.length > 0, tv = live ? t : S.now;
  const idle = !moving && isIdle(id, tv);
  const x = Math.round(a.pos.x - 8), y = Math.round(a.pos.y - 16) + (idle ? 1 : 0);
  ctx.globalAlpha = .35; rect(x + 3, y + 15, 10, 2, '#000'); ctx.globalAlpha = 1;
  ctx.drawImage(sprite(s.provider, moving ? Math.floor(t / 160) % 2 : 0), x, y);
  const hat = hatOf(s.label), capY = (SHAPE[s.provider] || 'codex') === 'copilot' ? 1 : 2;
  rect(x + 5, y + capY, 6, 2, hat); rect(x + 6, y + capY - 1, 4, 1, hat); rect(x + 10, y + capY + 1, 2, 1, hat);
  if (idle) { const z = Math.floor(t / 500) % 3; text('z', x + 13, y - 2 - z * 2, WD[3]); }
  const label = clip(s.label, 8), w = textWidth(label) + 4;
  ctx.globalAlpha = .75; rect(a.pos.x - w / 2, y + 17, w, 7, WD[0]); ctx.globalAlpha = 1;
  text(label, a.pos.x, y + 18, PAPER, 'center');
  if (sel && sel.type === 'agent' && sel.id === id) { for (const [dx, dy] of [[-1, -2], [15, -2], [-1, 15], [15, 15]]) { rect(x + dx, y + dy, 3, 1, GOLD); rect(x + dx + (dx < 0 ? 0 : 2), y + dy, 1, 3, GOLD); } }
  let b = a.bubble && a.bubble.until > t ? a.bubble : null;
  if (!b && Object.values(S.requests).some(q => q.to === id && q.status === 'pending' && !q.seen)) b = {kind: '!', color: RED};
  if (!b && Object.keys(S.invites).some(key => key.endsWith(' ' + id))) b = {kind: 'env', color: WD[1]};
  if (!b && !moving && Object.values(S.requests).some(q => q.to === id && q.status === 'claimed')) b = {kind: 'dots', color: WD[1]};
  if (b) { const bx = x + 4, by = y - 10; rect(bx - 1, by - 1, 9, 9, WD[0]); rect(bx, by, 7, 7, PAPER); rect(bx + 2, by + 7, 2, 2, WD[0]); icon(b.kind, bx + 1, by + 1, b.color || WD[0]); }
}
let last = now();
function frame() {
  const t = now(), dt = Math.min(.05, (t - last) / 1000); last = t;
  if (S) {
    for (const id of Object.keys(S.sessions)) {
      const a = anim(id);
      if (a.path.length) {
        const p = a.path[0], dx = p.x - a.pos.x, dy = p.y - a.pos.y, dist = Math.hypot(dx, dy), step = 70 * dt;
        if (dist <= step) { a.pos = {x: p.x, y: p.y}; a.path.shift(); if (!a.path.length && a.holdFor) { a.hold = t + a.holdFor; if (a.pendingBubble) bubble(id, a.pendingBubble, a.holdFor + 300); a.holdFor = 0; } }
        else a.pos = {x: a.pos.x + dx / dist * step, y: a.pos.y + dy / dist * step};
      } else if (t > a.hold) {
        const home = slotPos(id);
        if (Math.hypot(home.x - a.pos.x, home.y - a.pos.y) > .5) a.path = route(a.pos, home);
      }
    }
    ctx.setTransform(k, 0, 0, k, 0, 0); ctx.imageSmoothingEnabled = false;
    rect(0, 0, LW, LH, WD[0]);
    rect(6, 8, 5, LH - 16, WD[1]);
    for (let r = 0; r < layout.rows; r++) { rect(6, hallY(r) - 12, LW - 10, 24, WD[1]); rect(6, hallY(r) - 1, LW - 10, 2, '#33305c'); }
    text(layout.order.length ? 'hallway' : 'no shared spaces yet', LW - 6, hallY(lobbyRow()) - 10, WD[2], 'right');
    for (const id of layout.order) drawRoom(id, layout.rooms[id], t);
    Object.keys(S.sessions).sort((p, q) => anim(p).pos.y - anim(q).pos.y).forEach(id => drawAgent(id, t));
    for (let i = FX.length - 1; i >= 0; i--) {
      const f = FX[i];
      if (f.type === 'letter') {
        const u = (t - f.t0) / f.dur;
        if (u >= 1) { FX.splice(i, 1); continue; }
        envelope(f.from.x + (f.to.x - f.from.x) * u, f.from.y + (f.to.y - f.from.y) * u - Math.sin(u * Math.PI) * 18, false);
      } else if (t > f.t0 + 2500) FX.splice(i, 1);
    }
  }
  requestAnimationFrame(frame);
}
function resize() { const cw = cv.clientWidth || 640, dpr = window.devicePixelRatio || 1; k = Math.max(1, Math.floor(cw * dpr / LW)); cv.width = LW * k; cv.height = LH * k; }
const observer = new ResizeObserver(resize); observer.observe(cv);
cv.addEventListener('click', ev => {
  if (!S) return;
  const b = cv.getBoundingClientRect(), x = (ev.clientX - b.left) / b.width * LW, y = (ev.clientY - b.top) / b.height * LH;
  const hit = Object.keys(S.sessions).find(id => { const p = anim(id).pos; return x > p.x - 9 && x < p.x + 9 && y > p.y - 18 && y < p.y + 8; });
  if (hit) select({type: 'agent', id: hit});
  else { const room = layout.order.find(id => { const R = layout.rooms[id]; return x >= R.x && x <= R.x + R.w && y >= R.y && y <= R.y + R.h; }); if (room) select({type: 'room', id: room}); }
});
function select(s) { sel = s; openBody = null; setTab('inspect'); }

// ---------- panel ----------
function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [key, v] of Object.entries(attrs || {})) { if (key === 'on') for (const [e, fn] of Object.entries(v)) n.addEventListener(e, fn); else if (key === 'class') n.className = v; else if (v !== false && v !== undefined) n.setAttribute(key, v === true ? '' : v); }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) n.append(typeof c === 'string' ? document.createTextNode(c) : c);
  return n;
}
const nameOf = id => S.sessions[id] ? S.sessions[id].provider + '·' + S.sessions[id].label : 'unknown session';
const spaceName = id => (S.spaces[id] && S.spaces[id].name) || 'a private space';
const clock = t => new Date(t).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', second: '2-digit'});
const stamp = t => { const d = new Date(t); return d.toDateString() === new Date().toDateString() ? clock(t) : d.toLocaleDateString([], {month: 'short', day: 'numeric'}) + ' ' + clock(t); };
const statusChip = st => el('span', {class: 'chip ' + ({completed: 'green', claimed: 'gold', declined: 'red', expired: 'red', cancelled: 'red'}[st] || '')}, st);
function setTab(t) { tab = t; for (const n of ['inspect', 'activity']) $('t-' + n).setAttribute('aria-selected', String(n === t)); render(); }
for (const n of ['inspect', 'activity']) $('t-' + n).addEventListener('click', () => setTab(n));
function render() {
  if (!S) return;
  const body = $('pbody'); body.replaceChildren(...(tab === 'inspect' ? inspect() : activity()));
  const r = history[cursor];
  $('tk-time').textContent = r ? stamp(time(r)) : '';
  $('tk-text').textContent = r ? describe(r) : 'No activity yet.';
}
async function loadBody(id) {
  if (bodies[id]) return;
  bodies[id] = {loading: true};
  const response = await fetch('/ui/api/requests/' + encodeURIComponent(id), {credentials: 'same-origin'});
  if (response.status === 401) return window.location.reload();
  bodies[id] = response.ok ? await response.json() : {error: true};
  render();
}
function reqRow(q) {
  const open = openBody === q.id, detail = bodies[q.id];
  return el('li', {},
    el('div', {class: 'row'}, el('span', {class: 'chip'}, q.kind), statusChip(q.status), el('span', {class: 'meta'}, nameOf(q.from) + ' → ' + nameOf(q.to) + ' · ' + spaceName(q.space))),
    el('button', {class: 'linkish', type: 'button', 'aria-expanded': String(open), on: {click: () => { openBody = open ? null : q.id; if (!open) loadBody(q.id); render(); }}}, q.title || '(untitled request)'),
    open ? [el('p', {class: 'cap'}, "Agent's words, shown as plain text"),
      el('div', {class: 'words'}, !detail || detail.loading ? 'Loading…' : detail.error ? 'Could not load this request.' : detail.body || ''),
      detail && detail.response_note ? el('p', {class: 'meta'}, 'Reply: ' + detail.response_note) : null] : null);
}
function inspect() {
  if (!sel || (sel.type === 'agent' && !S.sessions[sel.id]) || (sel.type === 'room' && !S.spaces[sel.id])) return [el('p', {class: 'empty'}, 'Click an avatar or a room in the map to see its details.')];
  return sel.type === 'agent' ? agentCard(sel.id) : roomCard(sel.id);
}
function agentCard(id) {
  const s = S.sessions[id], tv = live ? now() : S.now;
  const pic = el('canvas', {width: 16, height: 16, 'aria-hidden': 'true'}), g = pic.getContext('2d');
  g.drawImage(sprite(s.provider, 0), 0, 0); g.fillStyle = hatOf(s.label); g.fillRect(5, (SHAPE[s.provider] || 'codex') === 'copilot' ? 1 : 2, 6, 2);
  const working = Object.values(S.requests).some(q => q.to === id && q.status === 'claimed');
  const state = working ? 'working' : isIdle(id, tv) ? 'idle' : 'active';
  const open = q => q.status === 'pending' || q.status === 'claimed';
  const inbox = Object.values(S.requests).filter(q => q.to === id && open(q)).sort((a, b) => b.created - a.created);
  const sent = Object.values(S.requests).filter(q => q.from === id && open(q)).sort((a, b) => b.created - a.created);
  const done = Object.values(S.requests).filter(q => (q.to === id || q.from === id) && !open(q)).sort((a, b) => b.created - a.created).slice(0, 5);
  const spaces = Object.values(S.spaces).filter(sp => !sp.archived && sp.members.has(id));
  const records = history.slice(0, cursor + 1).filter(r => r.actor && r.actor.id === id && r.verb === 'record_put').slice(-5).reverse();
  return [
    el('div', {class: 'who'}, pic, el('div', {}, el('div', {class: 'name'}, s.provider + '·' + s.label), el('div', {class: 'row'}, el('span', {class: 'chip ' + (state === 'working' ? 'gold' : '')}, state), el('span', {class: 'meta'}, 'last seen ' + stamp(S.lastSeen[id] || 0))))),
    el('p', {class: 'meta'}, 'The ' + s.provider + ' token is verified. Which session within ' + s.provider + ' did something is what that session claimed.'),
    el('h2', {}, 'Inbox'), inbox.length ? el('ul', {class: 'list'}, inbox.map(reqRow)) : el('p', {class: 'empty'}, 'No open requests.'),
    el('h2', {}, 'Sent'), sent.length ? el('ul', {class: 'list'}, sent.map(reqRow)) : el('p', {class: 'empty'}, 'Nothing open.'),
    el('h2', {}, 'Recently finished'), done.length ? el('ul', {class: 'list'}, done.map(reqRow)) : el('p', {class: 'empty'}, 'None in view.'),
    el('h2', {}, 'Spaces'), spaces.length ? el('div', {class: 'row'}, spaces.map(sp => el('button', {class: 'btn small', type: 'button', on: {click: () => select({type: 'room', id: sp.id})}}, sp.name))) : el('p', {class: 'empty'}, 'In no shared space; waits in the hallway.'),
    el('h2', {}, 'Recent records'), records.length ? el('ul', {class: 'list'}, records.map(r => el('li', {}, el('div', {class: 'row'}, el('span', {class: 'chip'}, (r.record && r.record.record_type) || 'record'), el('span', {class: 'meta'}, spaceName(r.space && r.space.id) + ' · ' + stamp(time(r)))), el('div', {}, (r.record && r.record.title) || '')))) : el('p', {class: 'empty'}, 'None in the loaded history.')
  ];
}
function roomCard(id) {
  const sp = S.spaces[id], cp = S.checkpoint[id];
  const fromHistory = history.slice(0, cursor + 1).filter(r => r.verb === 'record_put' && r.space && r.space.id === id).map(r => ({title: r.record && r.record.title, type: r.record && r.record.record_type, by: r.actor && r.actor.id, at: time(r)}));
  const fromSnap = (sp.recent || []).map(r => ({title: r.title, type: r.record_type, by: r.author_session_id, at: Date.parse(r.created_at)})).filter(r => r.at <= S.now);
  const seen = new Set(), shelf = [...fromHistory.reverse(), ...fromSnap].sort((a, b) => b.at - a.at).filter(r => { const key = r.title + r.at; if (seen.has(key)) return false; seen.add(key); return true; }).slice(0, 8);
  const reqs = Object.values(S.requests).filter(q => q.space === id && (q.status === 'pending' || q.status === 'claimed'));
  return [
    el('div', {class: 'who'}, el('div', {}, el('div', {class: 'name'}, sp.name), el('div', {class: 'row'}, el('span', {class: 'chip'}, sp.type), sp.archived ? el('span', {class: 'chip red'}, 'archived') : null, sp.owner ? el('span', {class: 'meta'}, 'owner ' + nameOf(sp.owner)) : null))),
    el('h2', {}, 'Members'), sp.members.size ? el('div', {class: 'row'}, [...sp.members].map(m => el('button', {class: 'btn small', type: 'button', on: {click: () => select({type: 'agent', id: m})}}, nameOf(m)))) : el('p', {class: 'empty'}, 'No members.'),
    el('h2', {}, 'Open requests'), reqs.length ? el('ul', {class: 'list'}, reqs.map(reqRow)) : el('p', {class: 'empty'}, 'None.'),
    el('h2', {}, 'Checkpoint'), el('p', {class: cp ? '' : 'empty'}, cp ? (cp.title || 'checkpoint') + ' · ' + nameOf(cp.by) + ' · ' + stamp(cp.at) : 'No checkpoint yet; the fire is out.'),
    el('h2', {}, 'Shelf (' + sp.records + ' records)'), shelf.length ? el('ul', {class: 'list'}, shelf.map(r => el('li', {}, el('div', {class: 'row'}, el('span', {class: 'chip'}, r.type || 'record'), el('span', {class: 'meta'}, nameOf(r.by) + ' · ' + stamp(r.at))), el('div', {}, r.title || '')))) : el('p', {class: 'empty'}, 'Empty shelf.')
  ];
}
function describe(r) {
  const who = r.actor ? r.actor.provider + '·' + r.actor.label : r.actor_kind === 'system' ? 'The server' : 'Someone';
  const subj = r.subject ? r.subject.provider + '·' + r.subject.label : 'a session';
  const where = r.space && r.space.name ? r.space.name : 'its private space';
  const title = r.request ? (r.request.title || 'a request') : '';
  const rec = r.record ? (r.record.title || 'a record') : '';
  switch (r.verb) {
    case 'session_registered': return who + ' registered';
    case 'session_resumed': return who + ' resumed';
    case 'space_created': return who + ' created ' + where;
    case 'space_invited': return who + ' invited ' + subj + ' into ' + where;
    case 'space_accepted': return subj + ' joined ' + where;
    case 'space_revoked': return who + ' removed ' + subj + ' from ' + where;
    case 'space_left': return subj + ' left ' + where;
    case 'space_archived': return who + ' archived ' + where;
    case 'record_put': return who + (isNewRecord(r) ? ' shelved a ' : ' revised a ') + ((r.record && r.record.record_type) || 'record') + ' in ' + where + ': ' + rec;
    case 'checkpoint_put': return who + ' saved a checkpoint' + (rec ? ': ' + rec : '');
    case 'record_superseded': return who + ' superseded ' + rec;
    case 'record_deleted': return who + ' deleted ' + rec;
    case 'request_created': return who + ' asked ' + subj + ' (' + ((r.request && r.request.kind) || 'request') + '): ' + title;
    case 'request_seen': return who + ' read ' + title;
    case 'request_claimed': return who + ' started on ' + title;
    case 'request_released': return who + ' let go of ' + title;
    case 'request_completed': return who + ' answered ' + title;
    case 'request_declined': return who + ' declined ' + title;
    case 'request_cancelled': return who + ' cancelled ' + title;
    case 'request_expired': return title + ' expired';
    case 'context_read': return who + ' read a record';
    case 'context_searched': return who + ' searched ' + (r.space ? where : 'its spaces');
    case 'context_assembled': return who + ' assembled context';
  }
  return who + ' ' + r.verb;
}
let feedLimit = 120;
function activity() {
  const list = el('ul', {class: 'list feed'});
  for (let i = history.length - 1; i >= Math.max(0, history.length - feedLimit); i--) {
    const r = history[i];
    list.append(el('li', {class: i === cursor ? 'cur' : '', tabindex: '0', on: {click: () => scrubTo(i), keydown: ev => { if (ev.key === 'Enter') scrubTo(i); }}}, el('time', {}, stamp(time(r))), el('span', {}, describe(r))));
  }
  const more = history.length > feedLimit ? el('button', {class: 'btn small', type: 'button', on: {click: () => { feedLimit += 200; render(); }}}, 'Show more') : el('button', {class: 'btn small', type: 'button', on: {click: loadOlder}}, 'Load older history');
  return [el('p', {class: 'meta'}, 'Newest first. Click a row to replay the world at that moment.'), history.length ? list : el('p', {class: 'empty'}, 'No activity yet.'), more];
}

// ---------- timeline and live stream ----------
function syncTimeline() {
  const sc = $('scrub'); sc.max = String(Math.max(0, history.length - 1)); sc.value = String(Math.max(0, cursor));
  $('live').textContent = live ? 'Live' : unseen ? 'Go live (' + unseen + ' new)' : 'Go live';
  $('live').disabled = live && !paused;
  $('play').textContent = live ? (paused ? 'Resume' : 'Pause') : 'Step';
  const r = history[cursor];
  $('tl-label').textContent = (live ? (paused ? 'Paused' : 'Live') + ' · ' + history.length + ' events loaded' : 'Replay · event ' + (cursor + 1) + ' of ' + history.length) + (r ? ' · ' + stamp(time(r)) : '');
}
function refresh() { S = derive(cursor); relayout(); render(); syncTimeline(); }
function scrubTo(i) { live = i >= history.length - 1; if (live) { unseen = 0; paused = false; } cursor = i; refresh(); snap(); }
$('scrub').addEventListener('input', ev => scrubTo(+ev.target.value));
$('live').addEventListener('click', () => scrubTo(history.length - 1));
$('play').addEventListener('click', () => {
  if (live) { if (paused) scrubTo(history.length - 1); else { paused = true; live = false; syncTimeline(); } return; }
  if (cursor < history.length - 1) { cursor++; if (cursor === history.length - 1) { live = true; unseen = 0; paused = false; } refresh(); animate(history[cursor]); }
});
function arrive(row) {
  if (history.length && row.id <= history[history.length - 1].id) return;
  history.push(row);
  if (live) { cursor = history.length - 1; refresh(); animate(row); } else { unseen++; syncTimeline(); }
}
async function getJSON(url) {
  const response = await fetch(url, {credentials: 'same-origin'});
  if (response.status === 401) { window.location.reload(); throw new Error('signed out'); }
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return response.json();
}
async function loadOlder() {
  if (!history.length) return;
  const page = await getJSON('/ui/api/activity?before=' + history[0].id + '&limit=500');
  if (!page.rows.length) return;
  history = [...page.rows, ...history]; cursor += page.rows.length; feedLimit += page.rows.length; refresh();
}
function connect(after) {
  const es = new EventSource('/ui/events?after=' + after);
  es.addEventListener('open', () => { $('dot').className = 'dot'; $('conn').textContent = 'Live stream'; });
  es.addEventListener('activity', ev => arrive(JSON.parse(ev.data)));
  es.addEventListener('error', async () => {
    $('dot').className = 'dot bad'; $('conn').textContent = 'Reconnecting';
    try { await getJSON('/ui/api/me'); } catch (exc) { /* reload or retry handled above */ }
  });
}
$('signout').addEventListener('click', async () => {
  await fetch('/ui/logout', {method: 'POST', credentials: 'same-origin', headers: {'x-polygentic-csrf': csrf}});
  window.location.reload();
});
async function start() {
  try {
    csrf = (await getJSON('/ui/api/me')).csrf_token;
    world = await getJSON('/ui/api/world');
    history = (await getJSON('/ui/api/activity?before=' + (world.as_of + 1) + '&limit=500')).rows;
  } catch (exc) {
    $('tk-text').textContent = 'Could not load the world: ' + exc.message;
    $('dot').className = 'dot bad'; $('conn').textContent = 'Offline';
    return;
  }
  cursor = history.length - 1; refresh(); snap();
  connect(world.as_of);
  requestAnimationFrame(frame);
}
start();
}
