// Nonogram solver for make.fun nonogram-solver-01-run-20261202 (round 2).
//
// Strategy (written from scratch; the round-1 exact solver alone scores
// 600,000 -- it solves the six small/medium instances but not the four big
// 60-70-a-side ones, where line solving settles almost nothing):
//
//   1. CAVITY BELIEF PROPAGATION. Each row and column is a factor over its
//      cells; messages are log-odds. The marginal for a cell in a line is
//      computed by an exact weighted forward/backward DP over the block
//      clues (lineProbs). The crucial detail is the CAVITY correction: the
//      message a line sends to a cell must EXCLUDE that cell's own incoming
//      message (subtract it in log-odds), otherwise the cell's own belief
//      is counted twice and the iteration over-polarises to a wrong fixed
//      point (~75% accurate). With the cavity correction the beliefs
//      converge to ~99% accuracy and the confident cells are ~100% right.
//   2. DECIMATION. Fix every cell whose cavity belief is confident
//      (|belief| > 5), re-run exact line propagation (which now settles
//      hundreds of cells), re-run cavity BP on the reduced puzzle, repeat.
//      This shrinks a 4,000-cell puzzle to a core of ~50 unknown cells.
//   3. EXACT FINISH. Depth-first search on the remaining core, branching
//      on the most confident unknown cell (BP-preferred value first),
//      with dirty-line propagation. The core is tiny, so this is fast.
//   4. FALLBACK. If decimation fixed a cell wrong (rare -- one practice
//      instance) the core search fails; then a full cavity-BP-guided DFS
//      from the empty grid (dirty-line propagation) solves it. The DFS
//      backtracks over the wrong fix instead of trusting it.
//   5. BUDGETS. Every search is bounded by WORK (line solves counted),
//      never by the clock, and there is a global work cap across the
//      whole run, so two runs write identical bytes and the 60 s wall is
//      respected. A puzzle that exhausts its budget is answered with its
//      best-effort grid (unknown cells filled by BP belief), a valid
//      answer file that simply earns no points for that instance.
//
// Input:  /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR/<id>/puzzle.txt):
//         "<width> <height>", then one line of block lengths per row
//         (top to bottom), then one per column (left to right); an empty
//         line's clue is "0".
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR/<id>/...):
//         one line per row, '#' filled / '.' empty, newline after each line.
//         The output directory for each instance is created here.
//
// Node 22 runs `node /bot/main.ts`; TypeScript erasable syntax only, no
// dependencies, no network, no clock reads, no randomness.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction';

function readPuzzle(text: string): Puzzle {
  const lines: string[] = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line: string): number[] => {
    const t: string = line.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/**
 * Exact line solve: `cells` holds FILLED/EMPTY/UNKNOWN for one line and
 * `clue` its block lengths. Writes the forced value of every cell into
 * `out` (UNKNOWN where both values stay possible). Returns false when no
 * placement of the blocks is consistent with the known cells.
 * Forward/backward DP over block placements.
 */
function solveLine(cells: Int8Array, clue: number[], out: Int8Array): boolean {
  const L: number = cells.length;
  const k: number = clue.length;
  const filledBefore = new Int32Array(L + 1);
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const Wd: number = L + 1;
  const fwd = new Uint8Array((k + 1) * Wd);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len: number = clue[j - 1];
    const base: number = j * Wd;
    const prev: number = (j - 1) * Wd;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED) ok = 1;
      if (ok === 0) {
        const s: number = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * Wd + L] !== 1) return false;
  const bwd = new Uint8Array((k + 1) * Wd);
  for (let i = 0; i <= L; i++) bwd[k * Wd + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len: number = clue[j];
    const base: number = j * Wd;
    const next: number = (j + 1) * Wd;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      if (ok === 0) {
        const e: number = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * Wd + e] === 1 ? 1 : 0;
          else if (e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * Wd + c] === 1 && bwd[j * Wd + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const cover = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len: number = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left: boolean =
        j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * Wd + s - 1] === 1;
      if (!left) continue;
      const e: number = s + len;
      const right: boolean =
        j === k - 1
          ? bwd[k * Wd + e] === 1
          : e < L && cells[e] !== FILLED && bwd[(j + 1) * Wd + e + 1] === 1;
      if (!right) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const canFill: boolean = run > 0;
    const canBeEmpty: boolean = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Per-cell P(filled) for one line under its clue, given independent
 * per-cell fill probabilities `p`. Exact weighted forward/backward DP.
 * Returns a fresh array of marginal probabilities.
 */
function lineProbs(p: Float64Array, clue: number[]): Float64Array {
  const L: number = p.length;
  const k: number = clue.length;
  const W: number = L + 1;
  const fwd = new Float64Array((k + 1) * W);
  const logM = new Float64Array(k + 1);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * (1 - p[i - 1]);
  for (let j = 1; j <= k; j++) {
    const len: number = clue[j - 1];
    const base: number = j * W;
    const prev: number = (j - 1) * W;
    let mx = 0;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0) v += fwd[base + i - 1] * (1 - p[i - 1]);
      const s: number = i - len;
      if (s >= 0) {
        let prod = 1;
        for (let t = s; t < i; t++) prod *= p[t];
        if (j === 1) v += fwd[s] * prod;
        else if (s >= 1) v += fwd[prev + s - 1] * (1 - p[s - 1]) * prod;
      }
      fwd[base + i] = v;
      if (v > mx) mx = v;
    }
    if (mx > 0) {
      for (let i = 0; i <= L; i++) fwd[base + i] /= mx;
      logM[j] = logM[j - 1] + Math.log(mx);
    } else {
      logM[j] = logM[j - 1];
    }
  }
  const bwd = new Float64Array((k + 1) * W);
  const logN = new Float64Array(k + 1);
  for (let i = L; i >= 0; i--) bwd[k * W + i] = i === L ? 1 : bwd[k * W + i + 1] * (1 - p[i]);
  for (let j = k - 1; j >= 0; j--) {
    const len: number = clue[j];
    const base: number = j * W;
    const next: number = (j + 1) * W;
    let mx = 0;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L) v += bwd[base + i + 1] * (1 - p[i]);
      const e: number = i + len;
      if (e <= L) {
        let prod = 1;
        for (let t = i; t < e; t++) prod *= p[t];
        if (j === k - 1) v += bwd[k * W + e] * prod;
        else if (e < L) v += bwd[next + e + 1] * (1 - p[e]) * prod;
      }
      bwd[base + i] = v;
      if (v > mx) mx = v;
    }
    if (mx > 0) {
      for (let i = 0; i <= L; i++) bwd[base + i] /= mx;
      logN[j] = logN[j + 1] + Math.log(mx);
    } else {
      logN[j] = logN[j + 1];
    }
  }
  const logZ: number = Math.log(fwd[k * W + L]) + logM[k];
  const out = new Float64Array(L);
  const terms = new Float64Array(k + 1);
  for (let c = 0; c < L; c++) {
    for (let j = 0; j <= k; j++) {
      const a: number = fwd[j * W + c];
      const b: number = bwd[j * W + c + 1];
      terms[j] = a > 0 && b > 0 ? Math.log(a) + Math.log(b) + logM[j] + logN[j] : -Infinity;
    }
    let mx = -Infinity;
    for (let j = 0; j <= k; j++) if (terms[j] > mx) mx = terms[j];
    let s = 0;
    for (let j = 0; j <= k; j++) if (terms[j] > -Infinity) s += Math.exp(terms[j] - mx);
    const logPe: number = Math.log(1 - p[c]) + mx + Math.log(s) - logZ;
    let pe: number = Math.exp(logPe);
    if (!(pe >= 0) || pe > 1) pe = Math.min(1, Math.max(0, pe));
    out[c] = 1 - pe;
  }
  return out;
}

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));
const logit = (q: number): number => Math.log(q / (1 - q));
const clampP = (v: number): number => Math.min(1 - 1e-9, Math.max(1e-9, v));

/**
 * Cavity belief propagation. Messages are log-odds between rows and
 * columns. `clamped` is 0 unknown, 1 filled, -1 empty. Returns the belief
 * (log-odds) per cell plus the messages, so a later run can warm-start.
 * The cavity correction (subtract the cell's own incoming message when
 * forming a line's message to it) is what makes this converge to the
 * right assignment instead of an over-polarised wrong one.
 */
function runCavityBP(
  p: Puzzle,
  clamped: Int8Array,
  sweeps: number,
  damp: number,
  rowMsg0: Float64Array | null,
  colMsg0: Float64Array | null,
): { belief: Float64Array; rowMsg: Float64Array; colMsg: Float64Array } {
  const { width: W, height: H, rows, cols } = p;
  const rowMsg: Float64Array = rowMsg0 ? rowMsg0.slice() : new Float64Array(W * H);
  const colMsg: Float64Array = colMsg0 ? colMsg0.slice() : new Float64Array(W * H);
  const pRow = new Float64Array(Math.max(W, H));
  const pCol = new Float64Array(Math.max(W, H));
  const L = 20;
  for (let s = 0; s < sweeps; s++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        pRow[x] =
          clamped[y * W + x] !== 0
            ? clamped[y * W + x] === 1
              ? 0.999999
              : 0.000001
            : clampP(sigmoid(colMsg[y * W + x]));
      }
      const m: Float64Array = lineProbs(pRow.subarray(0, W), rows[y]);
      for (let x = 0; x < W; x++) {
        const i: number = y * W + x;
        if (clamped[i] !== 0) {
          rowMsg[i] = clamped[i] === 1 ? L : -L;
          continue;
        }
        // Cavity: the row's message to this cell excludes the cell's own
        // column message, so no belief is counted twice.
        rowMsg[i] = damp * rowMsg[i] + (1 - damp) * (logit(clampP(m[x])) - colMsg[i]);
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        pCol[y] =
          clamped[y * W + x] !== 0
            ? clamped[y * W + x] === 1
              ? 0.999999
              : 0.000001
            : clampP(sigmoid(rowMsg[y * W + x]));
      }
      const m: Float64Array = lineProbs(pCol.subarray(0, H), cols[x]);
      for (let y = 0; y < H; y++) {
        const i: number = y * W + x;
        if (clamped[i] !== 0) {
          colMsg[i] = clamped[i] === 1 ? L : -L;
          continue;
        }
        colMsg[i] = damp * colMsg[i] + (1 - damp) * (logit(clampP(m[y])) - rowMsg[i]);
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    belief[i] = clamped[i] !== 0 ? (clamped[i] === 1 ? L : -L) : rowMsg[i] + colMsg[i];
  }
  return { belief, rowMsg, colMsg };
}

/** Exact line propagation to a fixed point, dirty-line driven. Counts line solves in `work`. */
class Propagator {
  p: Puzzle;
  work: number;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  constructor(p: Puzzle) {
    this.p = p;
    this.work = 0;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }
  propagate(grid: Int8Array, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty: Uint8Array = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty: Uint8Array = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (rowDirty[y] === 0) continue;
        rowDirty[y] = 0;
        for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x];
        this.work++;
        if (!solveLine(this.rowBuf, rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (colDirty[x] === 0) continue;
        colDirty[x] = 0;
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
        this.work++;
        if (!solveLine(this.colBuf, cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }
}

// Tunables: fixed counts, so the run is deterministic.
const BP_SWEEPS = 50;
const FIX_THRESH = 5;
const MAX_ROUNDS = 20;
const FINISH_BUDGET = 300000;
const DFS_BUDGET = 250000;
const GLOBAL_WORK_CAP = 800000;
let globalWork = 0;

/**
 * Decimation: fix every cell whose cavity belief is confident, propagate,
 * re-run cavity BP warm-started, repeat. Returns the grid, whether it is
 * solved, and the last belief (for branch ordering in the finish search).
 */
function cavityDecimate(
  p: Puzzle,
  prop: Propagator,
  prefixed: { cell: number; value: number }[],
): { grid: Int8Array; solved: boolean; belief: Float64Array } {
  const { width: W, height: H } = p;
  const grid = new Int8Array(W * H);
  for (const { cell, value } of prefixed) grid[cell] = value;
  let rowMsg: Float64Array | null = null;
  let colMsg: Float64Array | null = null;
  let belief = new Float64Array(W * H);
  for (let round = 0; round < MAX_ROUNDS; round++) {
    const st: Status = prop.propagate(grid, null, null);
    if (st === 'solved') return { grid, solved: true, belief };
    if (st === 'contradiction') return { grid, solved: false, belief };
    const clamped = new Int8Array(W * H);
    for (let i = 0; i < grid.length; i++) {
      clamped[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? -1 : 0;
    }
    const r = runCavityBP(p, clamped, BP_SWEEPS, 0.5, rowMsg, colMsg);
    rowMsg = r.rowMsg;
    colMsg = r.colMsg;
    belief = r.belief;
    let nFixed = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && Math.abs(belief[i]) > FIX_THRESH) {
        grid[i] = belief[i] > 0 ? FILLED : EMPTY;
        nFixed++;
      }
    }
    if (nFixed === 0) return { grid, solved: false, belief };
  }
  return { grid, solved: false, belief };
}

/**
 * Depth-first search on the unknown cells of `grid`, branching on the
 * most confident unknown cell (BP-preferred value first), dirty-line
 * propagation at each node. Bounded by `budget` line solves (counted
 * work, shared with the caller's propagator). Returns a solved grid or
 * null.
 */
function exactFinish(
  p: Puzzle,
  grid: Int8Array,
  belief: Float64Array | null,
  budget: number,
): Int8Array | null {
  const { width: W, height: H } = p;
  const prop = new Propagator(p);
  function dfs(g: Int8Array, dr: Uint8Array | null, dc: Uint8Array | null): Int8Array | null {
    if (prop.work > budget || globalWork + prop.work > GLOBAL_WORK_CAP) return null;
    const st: Status = prop.propagate(g, dr, dc);
    if (st === 'solved') return g;
    if (st === 'contradiction') return null;
    if (prop.work > budget || globalWork + prop.work > GLOBAL_WORK_CAP) return null;
    let best = -1;
    let bestAbs = -1;
    for (let i = 0; i < g.length; i++) {
      if (g[i] === UNKNOWN) {
        const a: number = belief ? Math.abs(belief[i]) : 0;
        if (a > bestAbs) {
          bestAbs = a;
          best = i;
        }
      }
    }
    if (best < 0) {
      for (let i = 0; i < g.length; i++) {
        if (g[i] === UNKNOWN) {
          best = i;
          break;
        }
      }
    }
    if (best < 0) return null;
    const vals: number[] =
      belief && belief[best] < 0 ? [EMPTY, FILLED] : [FILLED, EMPTY];
    for (const v of vals) {
      const ng: Int8Array = g.slice();
      ng[best] = v;
      const dr2 = new Uint8Array(H);
      const dc2 = new Uint8Array(W);
      dr2[Math.floor(best / W)] = 1;
      dc2[best % W] = 1;
      const found: Int8Array | null = dfs(ng, dr2, dc2);
      if (found !== null) return found;
      if (prop.work > budget || globalWork + prop.work > GLOBAL_WORK_CAP) return null;
    }
    return null;
  }
  const sol: Int8Array | null = dfs(grid.slice(), null, null);
  globalWork += prop.work;
  return sol;
}

/** Solve one puzzle: decimate, exact-finish the core, fall back to a full BP-guided DFS. */
function solvePuzzle(p: Puzzle): Int8Array {
  const { width: W, height: H } = p;
  const prop = new Propagator(p);
  const dec = cavityDecimate(p, prop, []);
  globalWork += prop.work;
  if (dec.solved) return dec.grid;
  const fin: Int8Array | null = exactFinish(p, dec.grid, dec.belief, FINISH_BUDGET);
  if (fin !== null) return fin;
  // Decimation fixed a cell wrong; redo the search from the empty grid so
  // the DFS can backtrack over that fix instead of trusting it.
  const clamped = new Int8Array(W * H);
  const { belief } = runCavityBP(p, clamped, BP_SWEEPS, 0.5, null, null);
  const dfs: Int8Array | null = exactFinish(p, new Int8Array(W * H), belief, DFS_BUDGET);
  if (dfs !== null) return dfs;
  // Last resort: best-effort grid (unknown cells by BP belief); valid
  // format, earns no points for this instance but keeps the other nine.
  const out = new Int8Array(W * H);
  for (let i = 0; i < out.length; i++) {
    out[i] = dec.grid[i] !== UNKNOWN ? dec.grid[i] : dec.belief[i] > 0 ? FILLED : EMPTY;
  }
  return out;
}

const INPUT_DIR: string = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle: Puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid: Int8Array = solvePuzzle(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line: string = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(line);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
}
