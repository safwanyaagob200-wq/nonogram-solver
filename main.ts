// Nonogram solver: exact line solving (dynamic programming over block placements) to a fixed point,
// then probing (each unknown cell tried both ways; a contradiction rules the value out, and the cells
// both trials agree on are kept), then depth-first search with propagation and probing at every node.
// All budgets are counted in line solves, never the clock, so two runs write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.budget = budget; // in line solves, shared across the whole set
    this.work = 0;
    this.aborted = false;
    // Scratch for one line solve; a line is at most 70 long with at most 35 blocks.
    const L = Math.max(this.W, this.H) + 2;
    this.bufLine = new Int8Array(L);
    this.bufOut = new Int8Array(L);
    this.prefE = new Int32Array(L + 1);
    this.prefF = new Int32Array(L + 1);
    this.fwd = new Uint8Array(40 * L);
    this.bwd = new Uint8Array(40 * L);
    this.canE = new Uint8Array(L);
    this.mark = new Int32Array(L + 1);
    // Propagation state.
    this.queue = new Int32Array(this.W + this.H);
    this.inQ = new Uint8Array(this.W + this.H);
  }

  // One line solved exactly: writes into out[] the value every valid placement of the clue's blocks
  // agrees on (UNKNOWN where placements differ). Returns false when no placement fits.
  solveLine(line, L, clue) {
    const { prefE, prefF, fwd, bwd, canE, mark, bufOut: out } = this;
    const k = clue.length;
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noE = (a, b) => prefE[b] - prefE[a] === 0;
    const noF = (a, b) => prefF[b] - prefF[a] === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
    // The recurrence below never writes column 0 of rows 1..k (no blocks fit in zero cells) or
    // column L of the bwd rows 0..k-1 (blocks remain for an empty suffix): both are false, and the
    // shared scratch would otherwise leak a previous line's values into them.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noE(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noE(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    canE.fill(0, 0, L);
    mark.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canE[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        mark[s]++;
        mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const f = run > 0;
      const e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Line solving to a fixed point on grid (in place). dirtyRows/dirtyCols say where to start; null = all.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, dirtyRows, dirtyCols) {
    const { W, H, p } = this;
    const q = this.queue;
    const inQ = this.inQ;
    inQ.fill(0);
    // Ring buffer: a line sits in the queue at most once (inQ), so W + H slots always suffice,
    // however often a line is re-queued after being processed.
    const size = W + H;
    let qh = 0;
    let qt = 0;
    let count = 0;
    const push = (code) => {
      if (!inQ[code]) {
        inQ[code] = 1;
        q[qt] = code;
        qt = (qt + 1) % size;
        count++;
      }
    };
    for (let y = 0; y < H; y++) if (!dirtyRows || dirtyRows[y]) push(y);
    for (let x = 0; x < W; x++) if (!dirtyCols || dirtyCols[x]) push(H + x);
    const line = this.bufLine;
    const out = this.bufOut;
    while (count > 0) {
      const code = q[qh];
      qh = (qh + 1) % size;
      count--;
      inQ[code] = 0;
      if (++this.work > this.budget) return 'budget';
      if (code < H) {
        const y = code;
        const base = y * W;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          line[x] = grid[base + x];
          if (line[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(line, W, p.rows[y])) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (out[x] !== line[x]) {
            grid[base + x] = out[x];
            push(H + x);
          }
        }
      } else {
        const x = code - H;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          line[y] = grid[y * W + x];
          if (line[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(line, H, p.cols[x])) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (out[y] !== line[y]) {
            grid[y * W + x] = out[y];
            push(y);
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  // A trial: grid copy with cell set to value, propagated from that cell's two lines.
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  // Probing on grid (in place): tries every unknown cell both ways until a full pass moves nothing.
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  probe(grid) {
    let status = this.propagate(grid, null, null);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'budget') return 'budget';
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'budget') return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid, null, null);
            if (status !== 'stuck') return status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // The unknown cell to branch on: the first unknown cell of the line holding the fewest unknowns.
  branchCell(grid) {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search over probing; grid is this node's own copy and is settled in place.
  dfs(grid) {
    const status = this.probe(grid);
    if (status !== 'stuck') return status;
    const cell = this.branchCell(grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g);
      if (r === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (r === 'budget') return 'budget';
    }
    return 'contradiction';
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    const r = this.dfs(grid);
    return { grid, solved: r === 'solved' };
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One work budget for the whole set, counted in line solves: a hard puzzle may borrow what the easy
// ones did not spend, but no puzzle may take more than its own cap, so the run stays bounded.
// Calibrated on generator-drawn sets: every observed solve finishes by ~135k line solves, and
// 700k total keeps the worst case (every hard puzzle failing) near 30 s of the 60 s wall.
const SET_BUDGET = 700_000;
let spent = 0;
for (const id of readdirSync(I).sort()) {
  let text;
  try {
    text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const puzzle = readPuzzle(text);
  const cells = puzzle.width * puzzle.height;
  const cap = Math.min(SET_BUDGET - spent, Math.min(300_000, Math.max(25_000, cells * 90)));
  const solver = new Solver(puzzle, cap);
  const { grid } = solver.solve();
  spent += solver.work;
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
