// Nonogram solver: exact line propagation (forward/backward DP over block
// placements, O(1) emptiness tests via prefix sums) to a fixed point, then
// full single-cell probing at the root (small/medium puzzles), then
// depth-first search over single cells with incremental dirty-line
// propagation. Branching picks the most constrained line (fewest unknown
// cells) and tries FILLED first, matching the planted density of roughly
// one half. The search is bounded by a deterministic node budget (never the
// wall clock), so two runs on the same set write identical bytes. Unsolved
// puzzles still emit a well-formed grid (unknown cells written as '.') so
// every instance is answered in format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
type Puzzle = { w: number; h: number; rows: Clue[]; cols: Clue[] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clues: Clue[] = [];
  for (let i = 1; i < lines.length; i++) {
    const t = lines[i]!.trim();
    clues.push(t === '0' || t === '' ? [] : t.split(/\s+/).map(Number));
  }
  return { w: w!, h: h!, rows: clues.slice(0, h!), cols: clues.slice(h!) };
}

// --- scratch buffers, reused by every line solve (single-threaded) --------
const MAXL = 80;
const MAXK = 48;
const fwdBuf = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwdBuf = new Uint8Array((MAXK + 1) * (MAXL + 1));
const emptyPref = new Int32Array(MAXL + 1);
const filledPref = new Int32Array(MAXL + 1);
const canFill = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);

// --- exact line solver ----------------------------------------------------
// Returns false on contradiction. `line` holds UNKNOWN/FILLED/EMPTY,
// `out` receives the forced values (UNKNOWN where both stay possible).
function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const stride = L + 1;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyPref[b]! - emptyPref[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledPref[b]! - filledPref[a]! === 0;
  // The scratch tables are shared across calls: clear the region this call
  // uses, including the j>=1 column 0 and the j<k column L cells that the
  // loops below never write (stale values there would fake placements).
  fwdBuf.fill(0, 0, (k + 1) * stride);
  bwdBuf.fill(0, 0, (k + 1) * stride);
  // fwd[j][i]: first j blocks fit inside line[0..i).
  for (let i = 0; i <= L; i++) fwdBuf[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwdBuf[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwdBuf[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwdBuf[prev + s - 1]) ok = 1;
      }
      fwdBuf[base + i] = ok;
    }
  }
  if (!fwdBuf[k * stride + L]) return false;
  // bwd[j][i]: blocks j..k-1 fit inside line[i..L).
  for (let i = L; i >= 0; i--) bwdBuf[k * stride + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * stride;
    const next = (j + 1) * stride;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwdBuf[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwdBuf[k * stride + e] ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwdBuf[next + e + 1]) ok = 1;
      }
      bwdBuf[base + i] = ok;
    }
  }
  // A cell can be filled iff some feasible placement covers it. Mark each
  // feasible placement's interval in a difference array (O(1) per start).
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const base = j * stride;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? !!fwdBuf[s] : (s >= 1 && line[s - 1] !== FILLED && !!fwdBuf[base + s - 1]);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? !!bwdBuf[k * stride + e] : (e < L && line[e] !== FILLED && !!bwdBuf[(j + 1) * stride + e + 1]);
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) { run += fillMark[c]!; canFill[c] = run > 0 ? 1 : 0; }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { out[c] = FILLED; continue; }
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (fwdBuf[j * stride + c] && bwdBuf[j * stride + c + 1]) { canEmpty = 1; break; }
    }
    const f = canFill[c] === 1;
    if (!f && !canEmpty) return false;
    out[c] = f && canEmpty ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// --- propagation ----------------------------------------------------------
// Propagate from the dirty lines until fixed point. Returns
// 'solved' | 'stuck' | 'contradiction'. `grid` is modified in place;
// the dirty arrays are consumed (cleared as lines are processed).
function propagate(p: Puzzle, grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array, rowBuf: Int8Array, rowOut: Int8Array, colBuf: Int8Array, colOut: Int8Array): string {
  const { w, h } = p;
  for (;;) {
    let changed = false;
    for (let y = 0; y < h; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      let unk = 0;
      for (let x = 0; x < w; x++) { rowBuf[x] = grid[y * w + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (!unk) continue;
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < w; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * w + x] = rowOut[x]; dirtyC[x] = 1; changed = true; }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      let unk = 0;
      for (let y = 0; y < h; y++) { colBuf[y] = grid[y * w + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (!unk) continue;
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < h; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * w + x] = colOut[y]; dirtyR[y] = 1; changed = true; }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// Pick the unknown cell on the row or column with the fewest unknowns.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { w, h } = p;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0; let first = -1;
    for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) { n++; if (first < 0) first = y * w + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; if (n === 1) return best; }
  }
  for (let x = 0; x < w; x++) {
    let n = 0; let first = -1;
    for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) { n++; if (first < 0) first = y * w + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; if (n === 1) return best; }
  }
  return best;
}

// --- full probing at the root ---------------------------------------------
// For every unknown cell, try both values with propagation. A value that
// contradicts is ruled out; the surviving trial assumed the now-proven
// value, so every cell it settled is forced too and its whole grid is
// adopted. Cells both trials agree on are forced as well. Only forced
// cells are ever written, so stopping early (trial budget) stays sound.
// Passes repeat until one moves nothing.
function probeFull(p: Puzzle, grid: Int8Array, rowBuf: Int8Array, rowOut: Int8Array, colBuf: Int8Array, colOut: Int8Array, trialBudget: number): string {
  const { w, h } = p;
  let trials = 0;
  for (let pass = 0; pass < 16; pass++) {
    let changed = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= trialBudget) return 'stuck';
      const y0 = (cell / w) | 0;
      const x0 = cell % w;
      let gF: Int8Array | null = null;
      let gE: Int8Array | null = null;
      let sF = 'stuck';
      let sE = 'stuck';
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(h);
        const dc = new Uint8Array(w);
        dr[y0] = 1;
        dc[x0] = 1;
        trials++;
        const st = propagate(p, g, dr, dc, rowBuf, rowOut, colBuf, colOut);
        if (v === FILLED) { gF = g; sF = st; } else { gE = g; sE = st; }
        if (st === 'solved') { grid.set(g); return 'solved'; }
      }
      if (sF === 'contradiction' && sE === 'contradiction') return 'contradiction';
      if (sF === 'contradiction' || sE === 'contradiction') {
        grid.set(sF === 'contradiction' ? gE! : gF!);
        changed = true;
        continue;
      }
      let agree = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gF![i] !== UNKNOWN && gF![i] === gE![i]) { grid[i] = gF![i]; agree = true; }
      }
      if (agree) {
        const st = propagate(p, grid, new Uint8Array(h).fill(1), new Uint8Array(w).fill(1), rowBuf, rowOut, colBuf, colOut);
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
        changed = true;
      }
    }
    if (!changed) return 'stuck';
  }
  return 'stuck';
}

function solvePuzzle(p: Puzzle): Int8Array {
  const { w, h } = p;
  const rowBuf = new Int8Array(w);
  const rowOut = new Int8Array(w);
  const colBuf = new Int8Array(h);
  const colOut = new Int8Array(h);
  const area = w * h;
  // Node budget by area; the whole set must fit 60 s, so large puzzles get
  // a bounded search and small ones a deep one.
  const nodeBudget = area <= 900 ? 30000 : area <= 2500 ? 12000 : 4000;
  let nodes = 0;
  let exhausted = false;

  const dfs = (grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): Int8Array | null => {
    if (++nodes > nodeBudget) { exhausted = true; return null; }
    const st = propagate(p, grid, dirtyR, dirtyC, rowBuf, rowOut, colBuf, colOut);
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    if (nodes >= nodeBudget) { exhausted = true; return null; }
    const cell = branchCell(p, grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(h);
      const dc = new Uint8Array(w);
      dr[(cell / w) | 0] = 1;
      dc[cell % w] = 1;
      const res = dfs(g, dr, dc);
      if (res) return res;
      if (exhausted) return null;
    }
    return null;
  };

  const grid = new Int8Array(area);
  // Root probing first on small/medium puzzles: line solving leaves almost
  // everything unknown there, but probing collapses it (a 44x43 practice
  // puzzle goes from ~1900 unknowns to ~150 in a few passes), after which
  // plain search finishes it. Large puzzles skip probing: a full probe
  // pass there costs seconds and resolves almost nothing.
  if (area <= 2500) {
    propagate(p, grid, new Uint8Array(h).fill(1), new Uint8Array(w).fill(1), rowBuf, rowOut, colBuf, colOut);
    if (probeFull(p, grid, rowBuf, rowOut, colBuf, colOut, 120000) === 'solved') return grid;
  }
  const solved = dfs(grid, new Uint8Array(h).fill(1), new Uint8Array(w).fill(1));
  return solved ?? grid;
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const grid = solvePuzzle(p);
    const rows: string[] = [];
    for (let y = 0; y < p.h; y++) {
      let s = '';
      for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === FILLED ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
