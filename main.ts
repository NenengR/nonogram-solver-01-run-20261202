// Nonogram solver, written from the puzzle spec in the kit (puzzle.txt: "W H",
// then one clue line a row, then one a column; an empty clue is "0").
//
// Method: exact line solving with forward/backward feasibility tables,
// propagation to a fixed point, then deterministic depth-first search with
// incremental propagation at every node. Work is budgeted in line solves,
// never by the clock, so two runs write identical bytes. Unsolved puzzles
// still get a valid-format grid (unknowns written as '.').
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- line solver
// solveLine(line, clue, out, ws): exact. line holds UNKNOWN/FILLED/EMPTY
// cells, clue the block lengths. out receives the cells every consistent
// placement agrees on (UNKNOWN where placements disagree). Returns false on
// contradiction. ws is reusable scratch, sized for the longest line.
function solveLine(line, clue, out, ws) {
  const L = line.length;
  const k = clue.length;
  const pf = ws.pf;
  const pe = ws.pe;
  for (let i = 0; i < L; i++) {
    pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
    pe[i + 1] = pe[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => pf[b] - pf[a] === 0;
  const noEmpty = (a, b) => pe[b] - pe[a] === 0;

  // F[j * (L + 1) + i]: the first j blocks fit in cells [0, i).
  // The scratch is shared between calls, so clear the region this call uses:
  // entries F[j][0] and B[j][L] are read but never written below.
  const W1 = L + 1;
  const F = ws.F;
  F.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) F[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && F[base + i - 1]) {
        ok = 1;
      } else {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) {
            if (F[s]) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && F[prev + s - 1]) {
            ok = 1;
          }
        }
      }
      F[base + i] = ok;
    }
  }
  if (!F[k * W1 + L]) return false;

  // B[j * (L + 1) + i]: blocks j..k-1 fit in cells [i, L).
  const B = ws.B;
  B.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) B[k * W1 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && B[base + i + 1]) {
        ok = 1;
      } else {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) {
            if (B[k * W1 + e]) ok = 1;
          } else if (e < L && line[e] !== FILLED && B[next + e + 1]) {
            ok = 1;
          }
        }
      }
      B[base + i] = ok;
    }
  }

  // canEmpty[c]: some placement leaves cell c empty.
  const canEmpty = ws.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (F[j * W1 + c] && B[j * W1 + c + 1]) {
        ce = 1;
        break;
      }
    }
    canEmpty[c] = ce;
  }
  // fillMark: difference array over the cells some placement fills.
  const fillMark = ws.fillMark;
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const next = (j + 1) * W1;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      let left;
      if (j === 0) left = F[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && F[j * W1 + s - 1] === 1;
      if (!left) continue;
      let right;
      if (j === k - 1) right = B[k * W1 + e] === 1;
      else right = e < L && line[e] !== FILLED && B[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canE = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      if (!canFill) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!canE) return false;
      out[c] = EMPTY;
    } else {
      if (!canFill && !canE) return false;
      out[c] = canFill && !canE ? FILLED : !canFill && canE ? EMPTY : UNKNOWN;
    }
  }
  return true;
}

// ------------------------------------------------------------------- puzzle
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function lineClueOf(cells, len) {
  const out = [];
  let n = 0;
  for (let i = 0; i < len; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) {
      out.push(n);
      n = 0;
    }
  }
  if (n > 0) out.push(n);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verify(pz, grid) {
  const { width: W, height: H, rows, cols } = pz;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(grid.subarray(y * W, (y + 1) * W), W), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClueOf(col, H), cols[x])) return false;
  }
  return true;
}

// Workspace of reusable scratch arrays, sized for the puzzle's longest line
// and longest clue list.
function makeWorkspace(pz) {
  const maxL = Math.max(pz.width, pz.height);
  let maxK = 0;
  for (const c of pz.rows) maxK = Math.max(maxK, c.length);
  for (const c of pz.cols) maxK = Math.max(maxK, c.length);
  return {
    pf: new Int32Array(maxL + 1),
    pe: new Int32Array(maxL + 1),
    F: new Uint8Array((maxK + 1) * (maxL + 1)),
    B: new Uint8Array((maxK + 1) * (maxL + 1)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    line: new Int8Array(maxL),
    out: new Int8Array(maxL),
  };
}

// --------------------------------------------------------------- propagation
// Propagates grid in place, starting from the dirty lines given. state =
// {work, budget}: work counts line solves. Returns 'solved', 'stuck' or
// 'contradiction'; 'stuck' also covers budget out.
function propagate(pz, grid, state, rowDirty, colDirty, ws) {
  const { width: W, height: H, rows, cols } = pz;
  const line = ws.line;
  const out = ws.out;
  for (let changed = true; changed; ) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        line[x] = grid[y * W + x];
        if (line[x] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!sameClue(lineClueOf(line, W), rows[y])) return 'contradiction';
        continue;
      }
      if (++state.work > state.budget) return 'stuck';
      if (!solveLine(line.subarray(0, W), rows[y], out.subarray(0, W), ws)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (out[x] !== UNKNOWN && out[x] !== line[x]) {
          grid[y * W + x] = out[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        line[y] = grid[y * W + x];
        if (line[y] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!sameClue(lineClueOf(line, H), cols[x])) return 'contradiction';
        continue;
      }
      if (++state.work > state.budget) return 'stuck';
      if (!solveLine(line.subarray(0, H), cols[x], out.subarray(0, H), ws)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (out[y] !== UNKNOWN && out[y] !== line[y]) {
          grid[y * W + x] = out[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(pz, grid) ? 'solved' : 'contradiction';
}

// -------------------------------------------------------------------- search
// Probing: trial each unknown cell both ways with propagation; a value that
// contradicts is ruled out, cells both trials agree on are set. Bounded by
// state.budget, and a pass that settles almost nothing ends probing early
// (probing only pays when it moves). Returns 'solved' | 'stuck' |
// 'contradiction'.
function probe(pz, grid, state, ws) {
  let status = propagate(pz, grid, state, ...allDirty(pz), ws);
  if (status !== 'stuck') return status;
  for (let pass = 0; ; pass++) {
    let settled = 0;
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (state.work > state.budget) return 'stuck';
      const gF = grid.slice();
      gF[cell] = FILLED;
      let [rd, cd] = singleDirty(pz, cell);
      const sF = propagate(pz, gF, state, rd, cd, ws);
      if (sF === 'solved') {
        grid.set(gF);
        return 'solved';
      }
      const gE = grid.slice();
      gE[cell] = EMPTY;
      [rd, cd] = singleDirty(pz, cell);
      const sE = propagate(pz, gE, state, rd, cd, ws);
      if (sE === 'solved') {
        grid.set(gE);
        return 'solved';
      }
      if (state.work > state.budget) return 'stuck';
      if (sF === 'contradiction' && sE === 'contradiction') return 'contradiction';
      if (sF === 'contradiction') {
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN && gE[i] !== UNKNOWN) settled++;
        grid.set(gE);
        moved = true;
      } else if (sE === 'contradiction') {
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN) settled++;
        grid.set(gF);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            grid[i] = gF[i];
            settled++;
            changed = true;
          }
        }
        if (changed) {
          const st = propagate(pz, grid, state, ...allDirty(pz), ws);
          if (st !== 'stuck') return st;
          moved = true;
        }
      }
    }
    if (!moved) return 'stuck';
    if (settled < 8) return 'stuck';
  }
}

// The unknown cell of the line (row or column) with the fewest unknowns.
function branchCell(pz, grid) {
  const { width: W, height: H } = pz;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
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
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  return best;
}

function allDirty(pz) {
  return [new Uint8Array(pz.height).fill(1), new Uint8Array(pz.width).fill(1)];
}

function singleDirty(pz, cell) {
  const rd = new Uint8Array(pz.height);
  const cd = new Uint8Array(pz.width);
  rd[(cell / pz.width) | 0] = 1;
  cd[cell % pz.width] = 1;
  return [rd, cd];
}

// Iterative depth-first search. Returns a solved grid, or the best partial
// grid reached when the budget runs out.
function solvePuzzle(pz, budget) {
  const ws = makeWorkspace(pz);
  const state = { work: 0, budget };
  let cur = new Int8Array(pz.width * pz.height);
  let [rd, cd] = allDirty(pz);
  let status = propagate(pz, cur, state, rd, cd, ws);
  if (status === 'solved') return cur;
  // Probe first (capped), but only on smaller puzzles: on the large ones a
  // probe pass settles almost nothing, so the work is better spent on search.
  if (pz.width * pz.height <= 2600) {
    state.budget = Math.min(budget, state.work + 120000);
    status = probe(pz, cur, state, ws);
    if (status === 'solved') return cur;
  }
  state.budget = budget;
  if (state.work > state.budget) return cur;
  const stack = [];
  for (;;) {
    if (status === 'solved') return cur;
    if (status === 'contradiction' || state.work > state.budget) {
      let advanced = false;
      while (stack.length > 0) {
        const f = stack[stack.length - 1];
        if (!f.triedEmpty) {
          f.triedEmpty = true;
          cur = f.grid.slice();
          cur[f.cell] = EMPTY;
          [rd, cd] = singleDirty(pz, f.cell);
          status = propagate(pz, cur, state, rd, cd, ws);
          advanced = true;
          break;
        }
        stack.pop();
      }
      if (!advanced) return cur;
      if (state.work > state.budget) return cur;
      continue;
    }
    const cell = branchCell(pz, cur);
    if (cell < 0) return cur;
    stack.push({ grid: cur, cell, triedEmpty: false });
    cur = cur.slice();
    cur[cell] = FILLED;
    [rd, cd] = singleDirty(pz, cell);
    status = propagate(pz, cur, state, rd, cd, ws);
  }
}

// ---------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const pz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = pz.width * pz.height;
  // Work budget scaled by puzzle size. Small and medium puzzles keep the full
  // budget (they solve inside it); the large ones are capped so the whole set
  // stays well inside the 60 s wall even on a slower sandbox.
  const budget = cells <= 2600 ? 20000 + 60 * cells : 60000;
  const grid = solvePuzzle(pz, budget);
  const lines = [];
  for (let y = 0; y < pz.height; y++) {
    let s = '';
    for (let x = 0; x < pz.width; x++) s += grid[y * pz.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
