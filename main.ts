// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (written from scratch):
//   1. Exact line solving: for every row and column, a forward/backward dynamic
//      program over the block clues computes, for each cell, whether it can be
//      filled, can be empty, or both, over all placements consistent with the
//      cells already known. Cells forced one way are fixed; the lines are
//      re-solved to a fixed point.
//   2. Probing: when line solving stalls, every unknown cell is tried both
//      ways on a copy (line solving only); a value that contradicts is ruled
//      out, and cells both trials agree on are fixed. Repeats to a fixed point.
//   3. Depth-first search: branch on the first unknown cell of the most
//      constrained line (fewest unknown cells), filled first, with probing at
//      every node. The search is bounded by WORK (line solves counted), never
//      by the clock, so two runs write identical bytes.
//   4. Budgets are fixed per puzzle by size; a puzzle that exhausts its
//      budget is answered with its partial grid (unknown cells written '.'),
//      which is a valid answer file that simply earns no points.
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

const UNKNOWN: number = 0;
const FILLED: number = 1;
const EMPTY: number = 2;

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

/** Parse puzzle.txt into a Puzzle. */
function readPuzzle(text: string): Puzzle {
  const lines: string[] = text.trim().split('\n');
  const first: string[] = lines[0]!.trim().split(/\s+/);
  const width: number = Number(first[0]);
  const height: number = Number(first[1]);
  const clue = (line: string): number[] => {
    const t: string = line.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

/**
 * Solve one line exactly. `cells` holds UNKNOWN/FILLED/EMPTY per position,
 * `clue` the block lengths. Writes the cells every consistent placement
 * agrees on into `out` (UNKNOWN where placements disagree). Returns false
 * when no placement is consistent (a contradiction).
 *
 * Method: a forward table fwd[j][i] (first j blocks fit in [0, i)) and a
 * backward table bwd[j][i] (blocks j.. fit in [i, L)), both built with
 * prefix counts of known FILLED/EMPTY cells. A cell may be empty when some
 * split of the blocks around it is feasible; it may be filled when some
 * block can cover it with feasible blocks on both sides.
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
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;

  const W: number = L + 1;
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len: number = clue[j - 1]!;
    const base: number = j * W;
    const prev: number = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok: number = 0;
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
  if (fwd[k * W + L] !== 1) return false;

  const bwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len: number = clue[j]!;
    const base: number = j * W;
    const next: number = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok: number = 0;
      if (cells[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      if (ok === 0) {
        const e: number = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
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
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const cover = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len: number = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left: boolean =
        j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e: number = s + len;
      const right: boolean =
        j === k - 1 ? bwd[k * W + e] === 1 : e < L && cells[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      cover[s] = cover[s]! + 1;
      cover[e] = cover[e]! - 1;
    }
  }
  let run: number = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c]!;
    const canFill: boolean = run > 0;
    const canBeEmpty: boolean = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

/** The block lengths of one solved line (FILLED runs). */
function lineClue(cells: Int8Array | number[]): number[] {
  const out: number[] = [];
  let run: number = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a complete grid satisfies every clue. */
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

/**
 * One puzzle's solver. Work is counted in line solves and shared across
 * every call, so a fixed budget bounds the whole search deterministically.
 */
class NonogramSolver {
  p: Puzzle;
  work: number = 0;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). Only the
   * lines flagged dirty are solved; pass null for both to solve all lines.
   * Returns 'solved' when no cell is unknown and the grid verifies,
   * 'contradiction' when a line has no consistent placement, 'stuck'
   * otherwise (including when the work budget runs out).
   */
  propagate(
    grid: Int8Array,
    budget: number,
    dirtyRows: Uint8Array | null,
    dirtyCols: Uint8Array | null,
  ): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty: Uint8Array = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty: Uint8Array = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (rowDirty[y] === 0) continue;
        rowDirty[y] = 0;
        let unknown: number = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!solveLine(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (colDirty[x] === 0) continue;
        colDirty[x] = 0;
        let unknown: number = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > budget) return 'stuck';
        if (!solveLine(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 'stuck';
    }
    return verifyGrid(this.p, grid) ? 'solved' : 'contradiction';
  }

  /** Line solving with one cell set, on a copy: the copy and its status. */
  trial(grid: Int8Array, cell: number, value: number, budget: number): { grid: Int8Array; status: Status } {
    const { width: W, height: H } = this.p;
    const g: Int8Array = grid.slice();
    g[cell] = value;
    const dirtyRows = new Uint8Array(H);
    const dirtyCols = new Uint8Array(W);
    dirtyRows[Math.floor(cell / W)] = 1;
    dirtyCols[cell % W] = 1;
    const status: Status = this.propagate(g, budget, dirtyRows, dirtyCols);
    return { grid: g, status };
  }

  /**
   * Probing on `grid` (changed in place): line solving, then each unknown
   * cell tried filled and empty; a value that contradicts is ruled out, the
   * cells both trials agree on are fixed, and it repeats until a full pass
   * moves nothing.
   */
  probe(grid: Int8Array, budget: number): Status {
    let status: Status = this.propagate(grid, budget, null, null);
    if (status !== 'stuck' || this.work > budget) return status;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED, budget);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY, budget);
        if (this.work > budget) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed: boolean = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid, budget, null, null);
            if (status !== 'stuck') return status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best: number = -1;
    let bestCount: number = Infinity;
    for (let y = 0; y < H; y++) {
      let n: number = 0;
      let first: number = -1;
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
      let n: number = 0;
      let first: number = -1;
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

  /** Depth-first search: probing at every node, cell branching. Returns a solved grid or null. */
  search(grid: Int8Array, budget: number): Int8Array | null {
    if (this.work > budget) return null;
    const status: Status = this.probe(grid, budget);
    if (this.work > budget || status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const cell: number = this.branchCell(grid);
    if (cell < 0) return null;
    for (const value of [FILLED, EMPTY]) {
      const g: Int8Array = grid.slice();
      g[cell] = value;
      const found: Int8Array | null = this.search(g, budget);
      if (found !== null) return found;
      if (this.work > budget) return null;
    }
    return null;
  }

  /** Solve one puzzle within `budget` line solves; returns the solved grid, or the partial grid when unsolved. */
  solve(budget: number): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.p.width * this.p.height);
    const found: Int8Array | null = this.search(grid, budget);
    if (found !== null) return { grid: found, solved: true };
    return { grid, solved: false };
  }
}

/** Work budget (line solves) for one puzzle, by its cell count. */
function budgetFor(cells: number): number {
  if (cells <= 1200) return 60000;
  if (cells <= 2600) return 200000;
  return 30000;
}

const INPUT_DIR: string = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR: string = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle: Puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solver = new NonogramSolver(puzzle);
  const budget: number = budgetFor(puzzle.width * puzzle.height);
  const { grid } = solver.solve(budget);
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
