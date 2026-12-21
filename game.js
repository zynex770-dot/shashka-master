/* =========================================================
   SHASHKA MASTER – game.js
   American/English checkers: engine, AI, sound, UI.
   Sections:
     1. Engine   (pure functions, no DOM)
     2. AI       (random / minimax / alpha-beta negamax)
     3. UI       (screens, board rendering, input, sound, stats)
   ========================================================= */
'use strict';

/* =========================================================
   1. ENGINE
   Board: Int8Array(64), index = row * 8 + col, row 0 is the top.
   Pieces: 1 red man, 2 red king, -1 black man, -2 black king.
   Red starts at the bottom (rows 5-7) and moves up; black moves down.
   Dark squares are those where (row + col) is odd.
   ========================================================= */
const RED = 1, BLACK = -1;
const RED_MAN = 1, RED_KING = 2, BLACK_MAN = -1, BLACK_KING = -2;

const DIRS_RED = [[-1, -1], [-1, 1]];
const DIRS_BLACK = [[1, -1], [1, 1]];
const DIRS_KING = [[-1, -1], [-1, 1], [1, -1], [1, 1]];

function sideOf(p) { return p > 0 ? RED : BLACK; }

function dirsFor(p) {
  if (p === RED_MAN) return DIRS_RED;
  if (p === BLACK_MAN) return DIRS_BLACK;
  return DIRS_KING;
}

function initialBoard() {
  const b = new Int8Array(64);
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      if ((r + c) % 2 === 1) {
        if (r < 3) b[r * 8 + c] = BLACK_MAN;
        else if (r > 4) b[r * 8 + c] = RED_MAN;
      }
    }
  }
  return b;
}

function countPieces(board) {
  const n = { r: 0, b: 0, rk: 0, bk: 0 };
  for (let i = 0; i < 64; i++) {
    const p = board[i];
    if (p === RED_MAN) n.r++;
    else if (p === RED_KING) { n.r++; n.rk++; }
    else if (p === BLACK_MAN) n.b++;
    else if (p === BLACK_KING) { n.b++; n.bk++; }
  }
  return n;
}

/* Depth-first search for all complete jump sequences of one piece.
   The moving piece's origin square must already be cleared on `board`.
   Captured pieces stay on the board until the move ends, so a piece
   can never be jumped twice. A man that reaches the king row ends its move. */
function jumpDfs(board, origin, sq, p, side, path, caps, out) {
  const r = sq >> 3, c = sq & 7;
  const dirs = dirsFor(p);
  const isMan = (p === RED_MAN || p === BLACK_MAN);
  let found = false;
  for (let k = 0; k < dirs.length; k++) {
    const dr = dirs[k][0], dc = dirs[k][1];
    const lr = r + 2 * dr, lc = c + 2 * dc;
    if (lr < 0 || lr > 7 || lc < 0 || lc > 7) continue;
    const mid = (r + dr) * 8 + (c + dc);
    const land = lr * 8 + lc;
    const mp = board[mid];
    if (mp === 0 || sideOf(mp) === side) continue;
    if (caps.indexOf(mid) !== -1) continue;
    if (board[land] !== 0) continue;
    found = true;
    path.push(land);
    caps.push(mid);
    const promotes = isMan && ((side === RED && lr === 0) || (side === BLACK && lr === 7));
    if (promotes) {
      out.push({ from: origin, path: path.slice(), caps: caps.slice(), to: land, promoted: true });
    } else {
      jumpDfs(board, origin, land, p, side, path, caps, out);
    }
    path.pop();
    caps.pop();
  }
  if (!found && path.length > 0) {
    out.push({ from: origin, path: path.slice(), caps: caps.slice(), to: sq, promoted: false });
  }
}

/* All legal moves for `side`. If any capture exists, only captures are returned (mandatory capture).
   Move = { from, path:[landing squares], caps:[captured squares], to, promoted } */
function generateMoves(board, side) {
  const jumps = [];
  const steps = [];
  for (let i = 0; i < 64; i++) {
    const p = board[i];
    if (p === 0 || sideOf(p) !== side) continue;

    board[i] = 0; // clear origin so the piece may pass over its own start square
    jumpDfs(board, i, i, p, side, [], [], jumps);
    board[i] = p;

    if (jumps.length === 0) {
      const r = i >> 3, c = i & 7;
      const dirs = dirsFor(p);
      const isMan = (p === RED_MAN || p === BLACK_MAN);
      for (let k = 0; k < dirs.length; k++) {
        const nr = r + dirs[k][0], nc = c + dirs[k][1];
        if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
        const n = nr * 8 + nc;
        if (board[n] !== 0) continue;
        const promoted = isMan && ((side === RED && nr === 0) || (side === BLACK && nr === 7));
        steps.push({ from: i, path: [n], caps: [], to: n, promoted: promoted });
      }
    }
  }
  return jumps.length > 0 ? jumps : steps;
}

function applyMove(board, m) {
  const nb = board.slice();
  let p = nb[m.from];
  nb[m.from] = 0;
  for (let i = 0; i < m.caps.length; i++) nb[m.caps[i]] = 0;
  if (m.promoted) p = p > 0 ? RED_KING : BLACK_KING;
  nb[m.to] = p;
  return nb;
}

/* Square helpers */
function algebraic(i) { return String.fromCharCode(97 + (i & 7)) + (8 - (i >> 3)); }

function notation(m) {
  const sep = m.caps.length ? 'x' : '-';
  return [m.from].concat(m.path).map(algebraic).join(sep);
}

/* The square jumped over when moving from a to b (two diagonal steps), or null. */
function jumpedSquare(a, b) {
  const ar = a >> 3, br = b >> 3;
  if (Math.abs(ar - br) !== 2) return null;
  return ((ar + br) / 2) * 8 + (((a & 7) + (b & 7)) / 2);
}

/* =========================================================
   2. AI
   ========================================================= */
const WIN_SCORE = 100000;

/* Static evaluation from the point of view of `side` (positive = good for side). */
function evaluate(board, side) {
  let score = 0;
  for (let i = 0; i < 64; i++) {
    const p = board[i];
    if (p === 0) continue;
    const r = i >> 3, c = i & 7;
    const isRed = p > 0;
    let v;
    if (p === RED_MAN || p === BLACK_MAN) {
      v = 100;
      v += (isRed ? 7 - r : r) * 4;                       // advancement
      if ((isRed && r === 7) || (!isRed && r === 0)) v += 7; // keep back row guards
      if (c >= 2 && c <= 5 && r >= 2 && r <= 5) v += 2;    // centre control
      if (c === 0 || c === 7) v -= 1;                      // edge pieces are less active
    } else {
      v = 170;
      v -= (Math.abs(r - 3.5) + Math.abs(c - 3.5)) * 2;    // kings belong in the centre
    }
    score += isRed ? v : -v;
  }
  return side === RED ? score : -score;
}

function orderMoves(moves) {
  moves.sort(function (a, b) {
    return (b.caps.length - a.caps.length) || ((b.promoted ? 1 : 0) - (a.promoted ? 1 : 0));
  });
}

/* Negamax with alpha-beta pruning. Forced captures at the horizon are searched
   further (bounded by ctx.maxPly) so the AI does not stop in the middle of an exchange. */
function negamax(board, side, depth, alpha, beta, ply, ctx) {
  if (ctx.timedOut) return 0;
  if ((++ctx.nodes & 1023) === 0 && Date.now() > ctx.deadline) { ctx.timedOut = true; return 0; }
  const moves = generateMoves(board, side);
  if (moves.length === 0) return -(WIN_SCORE - ply);
  if (depth <= 0 && !(moves[0].caps.length > 0 && ply < ctx.maxPly)) return evaluate(board, side);
  orderMoves(moves);
  let best = -Infinity;
  for (let i = 0; i < moves.length; i++) {
    const score = -negamax(applyMove(board, moves[i]), -side, depth - 1, -beta, -alpha, ply + 1, ctx);
    if (ctx.timedOut) return 0;
    if (score > best) {
      best = score;
      if (best > alpha) alpha = best;
      if (alpha >= beta) break;
    }
  }
  return best;
}

/* Iterative deepening at the root. Ties between equally good moves are broken randomly. */
function searchRoot(board, side, moves, opts) {
  const ctx = {
    nodes: 0,
    deadline: opts.timeMs ? Date.now() + opts.timeMs : Infinity,
    timedOut: false,
    maxPly: opts.maxDepth + 6
  };
  let ordered = moves.slice();
  orderMoves(ordered);
  let bestMoves = [ordered[0]];
  for (let d = 1; d <= opts.maxDepth; d++) {
    let best = -Infinity;
    let list = [];
    for (let i = 0; i < ordered.length; i++) {
      const m = ordered[i];
      const lowerBound = best === -Infinity ? -Infinity : best - 1; // keeps exact ties
      const score = -negamax(applyMove(board, m), -side, d - 1, -Infinity, -lowerBound, 1, ctx);
      if (ctx.timedOut) break;
      if (score > best) { best = score; list = [m]; }
      else if (score === best) { list.push(m); }
    }
    if (ctx.timedOut) break;
    bestMoves = list;
    ordered = list.concat(ordered.filter(function (m) { return list.indexOf(m) === -1; }));
    if (Math.abs(best) > WIN_SCORE - 200) break; // forced win or loss found
  }
  return bestMoves[Math.floor(Math.random() * bestMoves.length)];
}

/* Public entry point: returns a legal move for `side`, or null if none exist. */
function chooseMove(board, side, difficulty) {
  const moves = generateMoves(board, side);
  if (moves.length === 0) return null;
  if (moves.length === 1) return moves[0];
  if (difficulty === 'easy') {
    if (Math.random() < 0.3) return searchRoot(board, side, moves, { maxDepth: 1 });
    return moves[Math.floor(Math.random() * moves.length)];
  }
  if (difficulty === 'medium') {
    return searchRoot(board, side, moves, { maxDepth: 3 });
  }
  return searchRoot(board, side, moves, { maxDepth: 14, timeMs: 1000 });
}

/* Expose the engine for testing / console experiments. */
const ShashkaEngine = {
  RED: RED, BLACK: BLACK, initialBoard: initialBoard, generateMoves: generateMoves,
  applyMove: applyMove, chooseMove: chooseMove, evaluate: evaluate, countPieces: countPieces,
  notation: notation, searchRoot: searchRoot
};
if (typeof module !== 'undefined' && module.exports) module.exports = ShashkaEngine;
if (typeof window !== 'undefined') window.ShashkaEngine = ShashkaEngine;

/* =========================================================
   3. UI
   ========================================================= */
function startUI() {
  const $ = function (s) { return document.querySelector(s); };
  const $$ = function (s) { return Array.prototype.slice.call(document.querySelectorAll(s)); };

  /* ---------- Storage ---------- */
  const SETTINGS_KEY = 'shashkaMaster.settings.v1';
  const STATS_KEY = 'shashkaMaster.stats.v1';
  const store = {
    get: function (k, def) {
      try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : def; } catch (e) { return def; }
    },
    set: function (k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } }
  };

  const settings = Object.assign({ mode: 'ai', difficulty: 'medium', muted: false, hints: true }, store.get(SETTINGS_KEY, {}));
  if (['ai', 'pvp'].indexOf(settings.mode) === -1) settings.mode = 'ai';
  if (['easy', 'medium', 'hard'].indexOf(settings.difficulty) === -1) settings.difficulty = 'medium';

  function defaultStats() {
    return {
      played: 0, streak: 0, bestStreak: 0, captures: 0,
      ai: { easy: { p: 0, w: 0, l: 0, d: 0 }, medium: { p: 0, w: 0, l: 0, d: 0 }, hard: { p: 0, w: 0, l: 0, d: 0 } },
      pvp: { p: 0, red: 0, black: 0, d: 0 }
    };
  }
  function loadStats() {
    const base = defaultStats();
    const saved = store.get(STATS_KEY, null);
    if (!saved || typeof saved !== 'object') return base;
    ['played', 'streak', 'bestStreak', 'captures'].forEach(function (k) { if (typeof saved[k] === 'number') base[k] = saved[k]; });
    ['easy', 'medium', 'hard'].forEach(function (d) {
      if (saved.ai && saved.ai[d]) Object.keys(base.ai[d]).forEach(function (k) { if (typeof saved.ai[d][k] === 'number') base.ai[d][k] = saved.ai[d][k]; });
    });
    if (saved.pvp) Object.keys(base.pvp).forEach(function (k) { if (typeof saved.pvp[k] === 'number') base.pvp[k] = saved.pvp[k]; });
    return base;
  }
  let stats = loadStats();

  /* ---------- Sound (Web Audio, synthesized: no asset files) ---------- */
  const Sound = (function () {
    let ctx = null, noiseBuf = null, muted = !!settings.muted;
    function ensure() {
      if (!ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return null;
        try { ctx = new AC(); } catch (e) { return null; }
      }
      if (ctx.state === 'suspended' && ctx.resume) ctx.resume();
      return ctx;
    }
    function tone(freq, dur, o) {
      o = o || {};
      if (muted) return;
      const c = ensure(); if (!c) return;
      const t = c.currentTime + (o.delay || 0);
      const osc = c.createOscillator(), g = c.createGain();
      osc.type = o.type || 'sine';
      osc.frequency.setValueAtTime(freq, t);
      if (o.slide) osc.frequency.exponentialRampToValueAtTime(Math.max(30, freq + o.slide), t + dur);
      const vol = o.vol || 0.12;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(vol, t + 0.01);
      g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
      osc.connect(g); g.connect(c.destination);
      osc.start(t); osc.stop(t + dur + 0.03);
    }
    function noise(dur, o) {
      o = o || {};
      if (muted) return;
      const c = ensure(); if (!c) return;
      if (!noiseBuf) {
        noiseBuf = c.createBuffer(1, Math.floor(c.sampleRate * 0.3), c.sampleRate);
        const d = noiseBuf.getChannelData(0);
        for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
      }
      const t = c.currentTime + (o.delay || 0);
      const src = c.createBufferSource(); src.buffer = noiseBuf;
      const f = c.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = o.freq || 1200; f.Q.value = o.q || 1.2;
      const g = c.createGain();
      g.gain.setValueAtTime(o.vol || 0.3, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
      src.connect(f); f.connect(g); g.connect(c.destination);
      src.start(t); src.stop(t + dur + 0.02);
    }
    return {
      unlock: function () { if (!muted) ensure(); },
      setMuted: function (m) { muted = !!m; },
      select: function () { tone(660, 0.05, { type: 'triangle', vol: 0.06 }); },
      error: function () { tone(150, 0.14, { type: 'square', vol: 0.04, slide: -40 }); },
      move: function () { noise(0.06, { vol: 0.35, freq: 900 }); tone(170, 0.1, { type: 'triangle', vol: 0.18, slide: -70 }); },
      capture: function () {
        noise(0.07, { vol: 0.4, freq: 900 }); tone(150, 0.1, { type: 'triangle', vol: 0.2, slide: -60 });
        noise(0.09, { vol: 0.35, freq: 1900, delay: 0.07 }); tone(110, 0.14, { type: 'triangle', vol: 0.18, delay: 0.07, slide: -40 });
      },
      king: function () { [523, 659, 784, 1047].forEach(function (f, i) { tone(f, 0.18, { type: 'triangle', vol: 0.1, delay: i * 0.08 }); }); },
      win: function () { [523, 659, 784, 1047, 1319].forEach(function (f, i) { tone(f, 0.32, { type: 'triangle', vol: 0.12, delay: i * 0.11 }); tone(f / 2, 0.32, { type: 'sine', vol: 0.06, delay: i * 0.11 }); }); },
      lose: function () { [392, 349, 311, 262].forEach(function (f, i) { tone(f, 0.34, { type: 'sawtooth', vol: 0.05, delay: i * 0.16 }); }); },
      draw: function () { tone(440, 0.25, { type: 'triangle', vol: 0.08 }); tone(440, 0.35, { type: 'triangle', vol: 0.08, delay: 0.25 }); }
    };
  })();

  /* ---------- Game state ---------- */
  const G = {
    board: initialBoard(), turn: RED, mode: settings.mode, difficulty: settings.difficulty, humanSide: RED,
    legal: [], undoStack: [], history: [], noProgress: 0, lastMove: null,
    selected: null, prefix: [], candidates: [],
    gameOver: false, busy: false, paused: false, recorded: false,
    aiPhase: 'idle', aiTimer: null, token: 0, session: { red: 0, black: 0 }
  };
  const DRAW_PLIES = 80; // 40 moves each without a capture or a man moving

  /* ---------- DOM refs ---------- */
  const sqEls = [];
  const pieceEls = new Map();
  const squaresEl = $('#squares'), piecesEl = $('#pieces');
  const statusEl = $('#status'), statusText = $('#status-text');
  const CONFIRM = { cb: null };

  /* ---------- Screens & overlays ---------- */
  function showScreen(name) {
    $$('.screen').forEach(function (s) { s.classList.toggle('active', s.id === 'screen-' + name); });
    window.scrollTo(0, 0);
  }
  function openOverlay(id) {
    const o = $('#' + id);
    o.classList.add('open'); o.setAttribute('aria-hidden', 'false');
    const b = o.querySelector('.btn-primary') || o.querySelector('button');
    if (b) b.focus({ preventScroll: true });
  }
  function closeOverlay(id) {
    const o = $('#' + id);
    o.classList.remove('open'); o.setAttribute('aria-hidden', 'true');
  }
  function closeAllOverlays() { $$('.overlay').forEach(function (o) { closeOverlay(o.id); }); }
  function openOverlayId() { const o = $$('.overlay.open'); return o.length ? o[o.length - 1].id : null; }

  function confirmDialog(title, text, okLabel, cb) {
    $('#confirm-title').textContent = title;
    $('#confirm-text').textContent = text;
    $('#confirm-ok').textContent = okLabel;
    CONFIRM.cb = cb;
    openOverlay('ov-confirm');
  }

  /* ---------- Board construction ---------- */
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const d = document.createElement('div');
      d.className = 'sq ' + ((r + c) % 2 === 1 ? 'dark' : 'light');
      d.dataset.base = d.className;
      d.dataset.i = String(r * 8 + c);
      if (c === 0) { const s = document.createElement('span'); s.className = 'coord rank'; s.textContent = String(8 - r); d.appendChild(s); }
      if (r === 7) { const s = document.createElement('span'); s.className = 'coord file'; s.textContent = String.fromCharCode(97 + c); d.appendChild(s); }
      squaresEl.appendChild(d);
      sqEls.push(d);
    }
  }

  function transformFor(i) { return 'translate(' + (i & 7) * 100 + '%,' + (i >> 3) * 100 + '%)'; }

  function makePieceEl(p, i) {
    const el = document.createElement('div');
    el.className = 'piece ' + (p > 0 ? 'red' : 'black') + (Math.abs(p) === 2 ? ' king' : '');
    el.innerHTML = '<div class="disc"></div><span class="crown"></span>';
    el.style.transform = transformFor(i);
    return el;
  }

  function renderPieces() {
    piecesEl.innerHTML = '';
    pieceEls.clear();
    for (let i = 0; i < 64; i++) {
      const p = G.board[i];
      if (p !== 0) {
        const el = makePieceEl(p, i);
        piecesEl.appendChild(el);
        pieceEls.set(i, el);
      }
    }
  }

  /* Animate one step of a move visually (state is committed separately). */
  function animateStep(from, to, cap) {
    const el = pieceEls.get(from);
    if (!el) return;
    pieceEls.delete(from);
    pieceEls.set(to, el);
    el.classList.add('moving');
    el.style.transform = transformFor(to);
    setTimeout(function () { el.classList.remove('moving'); }, 320);
    if (cap !== null && cap !== undefined) {
      const cel = pieceEls.get(cap);
      if (cel) {
        pieceEls.delete(cap);
        cel.classList.add('gone');
        setTimeout(function () { if (cel.parentNode) cel.parentNode.removeChild(cel); }, 360);
      }
      Sound.capture();
    } else {
      Sound.move();
    }
  }

  /* ---------- Rendering helpers ---------- */
  function isHumanTurn() {
    return !G.gameOver && !G.busy && !G.paused && (G.mode === 'pvp' || G.turn === G.humanSide);
  }
  function mustCapture() { return G.legal.length > 0 && G.legal[0].caps.length > 0; }

  function updateHighlights() {
    sqEls.forEach(function (s) { s.className = s.dataset.base; });
    pieceEls.forEach(function (el) { el.classList.remove('selected'); });
    if (G.lastMove) {
      sqEls[G.lastMove.from].classList.add('last');
      sqEls[G.lastMove.to].classList.add('last');
    }
    if (!isHumanTurn()) return;
    if (G.selected === null) {
      if (settings.hints) {
        const seen = {};
        G.legal.forEach(function (m) { if (!seen[m.from]) { seen[m.from] = true; sqEls[m.from].classList.add('movable'); } });
      }
      return;
    }
    const cursor = G.prefix.length ? G.prefix[G.prefix.length - 1] : G.selected;
    sqEls[cursor].classList.add('sel');
    const pe = pieceEls.get(cursor);
    if (pe) pe.classList.add('selected');
    const idx = G.prefix.length, seen = {};
    G.candidates.forEach(function (m) {
      const t = m.path[idx];
      if (t === undefined || seen[t]) return;
      seen[t] = true;
      sqEls[t].classList.add('hint');
      if (m.caps.length) sqEls[t].classList.add('cap');
    });
  }

  function setStatus(text, side) {
    statusText.textContent = text;
    const dot = statusEl.querySelector('.dot');
    dot.className = 'dot ' + (side === BLACK ? 'black' : 'red');
  }

  function updateStatus() {
    if (G.gameOver) return;
    const side = G.turn;
    let text;
    if (G.mode === 'ai') {
      if (side === G.humanSide) {
        text = G.prefix.length ? 'Keep jumping with the highlighted piece' : (mustCapture() ? 'Your move. You must capture' : 'Your move');
      } else {
        text = 'Computer is thinking…';
      }
    } else {
      const n = side === RED ? 'Red' : 'Black';
      text = G.prefix.length ? n + ', keep jumping' : (mustCapture() ? n + ' to move. You must capture' : n + ' to move');
    }
    setStatus(text, side);
  }

  let flashTimer = null;
  function flash(text) {
    Sound.error();
    statusText.textContent = text;
    statusEl.classList.remove('shake');
    void statusEl.offsetWidth;
    statusEl.classList.add('shake');
    clearTimeout(flashTimer);
    flashTimer = setTimeout(function () { statusEl.classList.remove('shake'); updateStatus(); }, 1700);
  }

  function updatePanels() {
    const n = countPieces(G.board);
    $('#red-left').textContent = n.r;
    $('#black-left').textContent = n.b;
    $('#red-taken').textContent = 12 - n.b;
    $('#black-taken').textContent = 12 - n.r;
    $('#red-wins').textContent = G.session.red;
    $('#black-wins').textContent = G.session.black;
    $('#card-red').classList.toggle('active', !G.gameOver && G.turn === RED);
    $('#card-black').classList.toggle('active', !G.gameOver && G.turn === BLACK);
    if (G.mode === 'ai') {
      $('#red-name').textContent = 'You';
      $('#black-name').textContent = 'Computer';
      $('#black-sub').textContent = 'Black, ' + G.difficulty;
    } else {
      $('#red-name').textContent = 'Player 1';
      $('#black-name').textContent = 'Player 2';
      $('#black-sub').textContent = 'Black';
    }
    $('#red-sub').textContent = 'Red';
  }

  function updateControls() {
    $('#btn-undo').disabled = G.busy || G.gameOver || (G.undoStack.length === 0 && G.prefix.length === 0);
    $('#btn-pause').disabled = G.gameOver;
    $('#btn-pause2').disabled = G.gameOver;
    $('#btn-restart').disabled = false;
  }

  function renderHistory() {
    const ol = $('#history');
    ol.innerHTML = '';
    for (let i = 0; i < G.history.length; i += 2) {
      const li = document.createElement('li');
      let html = '<b>' + (i / 2 + 1) + '.</b>';
      [G.history[i], G.history[i + 1]].forEach(function (h) {
        if (h) html += '<span class="mv ' + (h.side === RED ? 'red' : 'black') + (h.caps ? ' cap' : '') + '">' + h.text + '</span>';
        else html += '<span></span>';
      });
      li.innerHTML = html;
      ol.appendChild(li);
    }
    ol.scrollTop = ol.scrollHeight;
    ol.scrollLeft = ol.scrollWidth;
  }

  function refreshAll() {
    updatePanels();
    updateStatus();
    updateHighlights();
    updateControls();
  }

  /* ---------- Starting a game ---------- */
  function startGame(mode, difficulty, resetSession) {
    G.token++;
    clearTimeout(G.aiTimer);
    clearTimeout(flashTimer);
    Confetti.stop();
    G.mode = mode; G.difficulty = difficulty;
    G.board = initialBoard(); G.turn = RED;
    G.undoStack = []; G.history = []; G.noProgress = 0; G.lastMove = null;
    G.selected = null; G.prefix = []; G.candidates = [];
    G.gameOver = false; G.busy = false; G.paused = false; G.recorded = false; G.aiPhase = 'idle';
    if (resetSession) G.session = { red: 0, black: 0 };
    G.legal = generateMoves(G.board, G.turn);
    closeAllOverlays();
    showScreen('game');
    renderPieces();
    renderHistory();
    refreshAll();
  }

  /* ---------- Input ---------- */
  function handleSquare(i) {
    if (!isHumanTurn()) return;
    const piece = G.board[i];

    if (G.prefix.length === 0 && piece !== 0 && sideOf(piece) === G.turn) {
      if (G.selected === i) { G.selected = null; G.candidates = []; updateHighlights(); return; }
      const mv = G.legal.filter(function (m) { return m.from === i; });
      if (mv.length === 0) {
        flash(mustCapture() ? 'A capture is available, so you must take it' : 'That piece has no moves');
        return;
      }
      G.selected = i; G.candidates = mv; G.prefix = [];
      Sound.select();
      updateHighlights();
      return;
    }

    if (G.selected !== null) {
      const idx = G.prefix.length;
      const cands = G.candidates.filter(function (m) { return m.path[idx] === i; });
      if (cands.length) { humanStep(i, cands); return; }
      if (G.prefix.length === 0) { G.selected = null; G.candidates = []; updateHighlights(); }
      else flash('Keep jumping with the highlighted piece');
    }
  }

  function humanStep(to, cands) {
    const cursor = G.prefix.length ? G.prefix[G.prefix.length - 1] : G.selected;
    const cap = jumpedSquare(cursor, to);
    G.prefix.push(to);
    G.candidates = cands;
    animateStep(cursor, to, cap);
    const done = cands.filter(function (m) { return m.path.length === G.prefix.length; })[0];
    if (done) finalizeMove(done);
    else { updateStatus(); updateHighlights(); updateControls(); }
  }

  /* Commit a fully animated move to the game state. */
  function finalizeMove(m) {
    const mover = G.turn;
    const wasMan = Math.abs(G.board[m.from]) === 1;
    G.undoStack.push({ board: G.board.slice(), turn: G.turn, noProgress: G.noProgress, histLen: G.history.length, last: G.lastMove });
    G.board = applyMove(G.board, m);
    G.noProgress = (m.caps.length > 0 || wasMan) ? 0 : G.noProgress + 1;
    G.lastMove = { from: m.from, to: m.to };
    G.history.push({ side: mover, text: notation(m), caps: m.caps.length });
    if (m.promoted) {
      const el = pieceEls.get(m.to);
      if (el) { el.classList.add('king', 'crowned'); }
      setTimeout(Sound.king, 220);
    }
    G.selected = null; G.prefix = []; G.candidates = [];
    G.turn = -mover;
    G.legal = generateMoves(G.board, G.turn);
    renderHistory();

    if (G.legal.length === 0) { endGame(mover); return; }
    if (G.noProgress >= DRAW_PLIES) { endGame(0); return; }
    refreshAll();
    maybeAI();
  }

  /* ---------- Computer player ---------- */
  function maybeAI() {
    if (G.mode !== 'ai' || G.turn === G.humanSide || G.gameOver || G.paused || G.aiPhase !== 'idle') return;
    G.busy = true;
    G.aiPhase = 'waiting';
    updateControls(); updateStatus(); updateHighlights();
    const tok = G.token;
    G.aiTimer = setTimeout(function () {
      if (tok !== G.token || G.paused) return;
      const move = chooseMove(G.board, G.turn, G.difficulty);
      if (!move) { G.aiPhase = 'idle'; G.busy = false; endGame(G.humanSide); return; }
      G.aiPhase = 'animating';
      let cur = move.from, k = 0;
      (function step() {
        if (tok !== G.token) return;
        if (k >= move.path.length) {
          G.aiPhase = 'idle'; G.busy = false;
          finalizeMove(move);
          return;
        }
        const to = move.path[k];
        animateStep(cur, to, jumpedSquare(cur, to));
        cur = to; k++;
        setTimeout(step, 400);
      })();
    }, 480);
  }

  /* ---------- Undo / restart / pause ---------- */
  function restoreSnapshot(s) {
    G.board = s.board; G.turn = s.turn; G.noProgress = s.noProgress;
    G.history.length = s.histLen; G.lastMove = s.last;
  }

  function undo() {
    if (G.busy || G.gameOver || G.paused) return;
    if (G.prefix.length > 0) { // cancel a half-finished multi-jump
      G.selected = null; G.prefix = []; G.candidates = [];
      renderPieces(); refreshAll();
      return;
    }
    if (G.undoStack.length === 0) return;
    G.token++;
    restoreSnapshot(G.undoStack.pop());
    if (G.mode === 'ai' && G.turn !== G.humanSide && G.undoStack.length > 0) restoreSnapshot(G.undoStack.pop());
    G.selected = null; G.prefix = []; G.candidates = [];
    G.legal = generateMoves(G.board, G.turn);
    renderPieces(); renderHistory(); refreshAll();
    Sound.select();
  }

  function pauseGame() {
    if (G.gameOver || G.paused) return;
    G.paused = true;
    if (G.aiPhase === 'waiting') { clearTimeout(G.aiTimer); G.aiPhase = 'idle'; G.busy = false; }
    syncToggles();
    openOverlay('ov-pause');
    updateHighlights(); updateControls();
  }
  function resumeGame() {
    closeOverlay('ov-pause');
    G.paused = false;
    updateHighlights(); updateControls();
    maybeAI();
  }
  function restartGame() { startGame(G.mode, G.difficulty, false); }
  function toMenu() {
    G.token++; clearTimeout(G.aiTimer); G.aiPhase = 'idle'; G.busy = false;
    Confetti.stop(); closeAllOverlays(); showScreen('menu');
  }

  /* ---------- Game end ---------- */
  function recordResult(winner) {
    const n = countPieces(G.board);
    stats.played++;
    if (G.mode === 'ai') {
      const d = stats.ai[G.difficulty];
      d.p++;
      if (winner === G.humanSide) { d.w++; stats.streak++; if (stats.streak > stats.bestStreak) stats.bestStreak = stats.streak; }
      else if (winner === 0) { d.d++; }
      else { d.l++; stats.streak = 0; }
      stats.captures += 12 - n.b;
    } else {
      stats.pvp.p++;
      if (winner === RED) stats.pvp.red++; else if (winner === BLACK) stats.pvp.black++; else stats.pvp.d++;
    }
    store.set(STATS_KEY, stats);
  }

  function endGame(winner) {
    G.gameOver = true; G.busy = false; G.aiPhase = 'idle';
    G.selected = null; G.prefix = []; G.candidates = [];
    if (!G.recorded) { G.recorded = true; recordResult(winner); }
    if (winner === RED) G.session.red++; else if (winner === BLACK) G.session.black++;

    const n = countPieces(G.board);
    let title, sub, celebrate = false, sound = 'win', neutral = false;
    if (winner === 0) {
      title = 'Draw'; sub = '40 moves each without a capture or a regular piece moving.'; sound = 'draw'; neutral = true;
    } else if (G.mode === 'ai') {
      if (winner === G.humanSide) {
        title = 'You win!';
        sub = n.b === 0 ? 'You captured every piece the computer had.' : 'The computer has no legal moves left.';
        celebrate = true;
      } else {
        title = 'Computer wins';
        sub = n.r === 0 ? 'All of your pieces were captured.' : 'You have no legal moves left.';
        sound = 'lose'; neutral = true;
      }
    } else {
      const loserCount = winner === RED ? n.b : n.r;
      title = (winner === RED ? 'Red' : 'Black') + ' wins!';
      sub = loserCount === 0 ? 'Every opposing piece has been captured.' : 'The opponent has no legal moves left.';
      celebrate = true;
    }
    $('#result-title').textContent = title;
    $('#result-sub').textContent = sub;
    $('#res-moves').textContent = Math.ceil(G.history.length / 2);
    $('#res-red').textContent = n.r;
    $('#res-black').textContent = n.b;
    $('.result').classList.toggle('neutral', neutral);

    setStatus(title, winner === BLACK ? BLACK : RED);
    refreshAll();
    const tok = G.token;
    setTimeout(function () {
      if (tok !== G.token || !G.gameOver) return;
      Sound[sound]();
      openOverlay('ov-result');
      if (celebrate) Confetti.start();
    }, 800);
  }

  /* ---------- Confetti celebration ---------- */
  const Confetti = (function () {
    const cv = $('#confetti');
    const cx = cv.getContext ? cv.getContext('2d') : null;
    let parts = [], raf = 0, until = 0, spawnUntil = 0;
    const colors = ['#f3d88a', '#d6a84a', '#f0e2c2', '#c5362a', '#ff8a5c'];
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    function resize() {
      const dpr = window.devicePixelRatio || 1;
      cv.width = Math.floor(window.innerWidth * dpr);
      cv.height = Math.floor(window.innerHeight * dpr);
      if (cx) cx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    function spawn(n) {
      for (let i = 0; i < n; i++) {
        parts.push({
          x: Math.random() * window.innerWidth, y: -20 - Math.random() * 80,
          vx: (Math.random() - 0.5) * 4, vy: 2 + Math.random() * 4,
          w: 6 + Math.random() * 8, h: 4 + Math.random() * 6,
          rot: Math.random() * 6.28, vr: (Math.random() - 0.5) * 0.3,
          color: colors[Math.floor(Math.random() * colors.length)]
        });
      }
    }
    function frame(t) {
      cx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      if (t < spawnUntil) spawn(reduce ? 1 : 4);
      parts = parts.filter(function (p) { return p.y < window.innerHeight + 30; });
      parts.forEach(function (p) {
        p.vy += 0.05; p.x += p.vx; p.y += p.vy; p.rot += p.vr; p.vx *= 0.995;
        cx.save(); cx.translate(p.x, p.y); cx.rotate(p.rot);
        cx.fillStyle = p.color; cx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
        cx.restore();
      });
      if (t < until || parts.length) raf = requestAnimationFrame(frame);
      else { raf = 0; cx.clearRect(0, 0, window.innerWidth, window.innerHeight); }
    }
    return {
      start: function () {
        if (!cx) return;
        resize(); parts = [];
        const now = performance.now();
        spawnUntil = now + 3200; until = now + 3200;
        if (!raf) raf = requestAnimationFrame(frame);
      },
      stop: function () {
        if (!cx) return;
        if (raf) cancelAnimationFrame(raf);
        raf = 0; parts = []; spawnUntil = 0; until = 0;
        cx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      }
    };
  })();

  /* ---------- Settings UI ---------- */
  const DIFF_DESC = {
    easy: 'Plays casual moves and often misses tactics. Good for learning.',
    medium: 'Looks a few moves ahead. A fair challenge.',
    hard: 'Minimax with alpha-beta pruning searches deep. Expect a fight.'
  };
  function syncSetup() {
    $$('.choice').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.mode === settings.mode)); });
    $$('.seg button').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.diff === settings.difficulty)); });
    $('#difficulty-set').classList.toggle('off', settings.mode !== 'ai');
    $('#diff-desc').textContent = settings.mode === 'ai' ? DIFF_DESC[settings.difficulty] : 'Difficulty only applies when playing the computer.';
  }
  function syncToggles() {
    $('#sw-sound').setAttribute('aria-checked', String(!settings.muted));
    $('#sw-hints').setAttribute('aria-checked', String(settings.hints));
    const m = $('#btn-mute');
    m.setAttribute('aria-pressed', String(settings.muted));
    m.setAttribute('aria-label', settings.muted ? 'Unmute sound' : 'Mute sound');
  }
  function setMuted(v) {
    settings.muted = v; Sound.setMuted(v); store.set(SETTINGS_KEY, settings); syncToggles();
    if (!v) Sound.select();
  }

  /* ---------- Statistics UI ---------- */
  function renderStats() {
    const s = stats;
    const cap = function (t) { return t.charAt(0).toUpperCase() + t.slice(1); };
    const rows = ['easy', 'medium', 'hard'].map(function (d) {
      const x = s.ai[d];
      return '<tr><th scope="row">' + cap(d) + '</th><td>' + x.p + '</td><td>' + x.w + '</td><td>' + x.l + '</td><td>' + x.d + '</td><td>' + (x.p ? Math.round(x.w / x.p * 100) + '%' : '–') + '</td></tr>';
    }).join('');
    $('#stats-body').innerHTML =
      '<dl class="stat-tiles">' +
      '<div><dt>Games played</dt><dd>' + s.played + '</dd></div>' +
      '<div><dt>Win streak</dt><dd>' + s.streak + '</dd></div>' +
      '<div><dt>Best streak</dt><dd>' + s.bestStreak + '</dd></div></dl>' +
      '<h3>Against the computer</h3>' +
      '<table><thead><tr><th></th><th>Played</th><th>Won</th><th>Lost</th><th>Drawn</th><th>Win rate</th></tr></thead><tbody>' + rows + '</tbody></table>' +
      '<p>Pieces you have captured: <strong>' + s.captures + '</strong></p>' +
      '<h3>Two players</h3>' +
      '<table><thead><tr><th>Played</th><th>Red won</th><th>Black won</th><th>Drawn</th></tr></thead><tbody><tr><td>' + s.pvp.p + '</td><td>' + s.pvp.red + '</td><td>' + s.pvp.black + '</td><td>' + s.pvp.d + '</td></tr></tbody></table>';
  }

  /* ---------- Event wiring ---------- */
  squaresEl.addEventListener('click', function (e) {
    const sq = e.target.closest ? e.target.closest('.sq') : null;
    if (!sq) return;
    Sound.unlock();
    handleSquare(parseInt(sq.dataset.i, 10));
  });

  $('#btn-play').addEventListener('click', function () { Sound.unlock(); syncSetup(); showScreen('setup'); });
  $('#btn-stats').addEventListener('click', function () { renderStats(); openOverlay('ov-stats'); });
  $('#btn-howto').addEventListener('click', function () { openOverlay('ov-howto'); });
  $('#btn-setup-back').addEventListener('click', function () { showScreen('menu'); });
  $$('.choice').forEach(function (b) {
    b.addEventListener('click', function () { settings.mode = b.dataset.mode; store.set(SETTINGS_KEY, settings); syncSetup(); });
  });
  $$('.seg button').forEach(function (b) {
    b.addEventListener('click', function () { settings.difficulty = b.dataset.diff; store.set(SETTINGS_KEY, settings); syncSetup(); });
  });
  $('#btn-start').addEventListener('click', function () { Sound.unlock(); startGame(settings.mode, settings.difficulty, true); });

  $('#btn-undo').addEventListener('click', undo);
  $('#btn-pause').addEventListener('click', pauseGame);
  $('#btn-pause2').addEventListener('click', pauseGame);
  $('#btn-mute').addEventListener('click', function () { setMuted(!settings.muted); });
  $('#btn-restart').addEventListener('click', function () {
    if (G.gameOver || (G.history.length === 0 && G.prefix.length === 0)) { restartGame(); return; }
    confirmDialog('Restart game?', 'The current game will be abandoned.', 'Restart', restartGame);
  });

  $('#pause-resume').addEventListener('click', resumeGame);
  $('#pause-restart').addEventListener('click', function () {
    confirmDialog('Restart game?', 'The current game will be abandoned.', 'Restart', function () { restartGame(); });
  });
  $('#pause-menu').addEventListener('click', toMenu);
  $('#sw-sound').addEventListener('click', function () { setMuted(!settings.muted); });
  $('#sw-hints').addEventListener('click', function () {
    settings.hints = !settings.hints; store.set(SETTINGS_KEY, settings); syncToggles();
  });

  $('#result-again').addEventListener('click', function () { Confetti.stop(); restartGame(); });
  $('#result-review').addEventListener('click', function () { Confetti.stop(); closeOverlay('ov-result'); });
  $('#result-menu').addEventListener('click', toMenu);

  $('#stats-close').addEventListener('click', function () { closeOverlay('ov-stats'); });
  $('#stats-reset').addEventListener('click', function () {
    confirmDialog('Reset statistics?', 'All saved wins, losses and streaks will be erased.', 'Reset', function () {
      stats = defaultStats(); store.set(STATS_KEY, stats); renderStats(); openOverlay('ov-stats');
    });
  });
  $('#howto-close').addEventListener('click', function () { closeOverlay('ov-howto'); });

  $('#confirm-cancel').addEventListener('click', function () {
    closeOverlay('ov-confirm'); CONFIRM.cb = null;
  });
  $('#confirm-ok').addEventListener('click', function () {
    const cb = CONFIRM.cb; CONFIRM.cb = null;
    closeOverlay('ov-confirm');
    if (cb) cb();
  });

  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape') return;
    const open = openOverlayId();
    if (open === 'ov-pause') resumeGame();
    else if (open === 'ov-confirm') { closeOverlay('ov-confirm'); CONFIRM.cb = null; }
    else if (open) closeOverlay(open);
    else if ($('#screen-game').classList.contains('active')) pauseGame();
  });

  /* ---------- Initial state ---------- */
  Sound.setMuted(settings.muted);
  syncSetup();
  syncToggles();
  G.legal = generateMoves(G.board, G.turn);
  renderPieces();
  refreshAll();
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'complete') startUI();
  else document.addEventListener('DOMContentLoaded', startUI);
}
