// Nonogram solver, written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
// Plain JavaScript (no TypeScript-only syntax) in a .ts file.
// Strategy: exact line solving by dynamic programming over block
// placements (forward "ready" states + backward suffix states,
// intersected to find forced cells), iterated to a fixed point
// with a work queue, then deterministic depth-first search that
// branches on a whole line's placements when the line has few of
// them, or on the most balanced cell of the most constrained line
// otherwise. Work is budgeted by counted operations only -- the
// program never reads the clock, so two runs are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let work = 0; // counted line analyses
let nodes = 0; // counted search nodes

// Scratch buffers, reused by every line analysis (max line 70,
// max blocks ~40). No per-call allocation in the hot path.
const MAXN = 72;
const MAXM = 42;
const SW = MAXN + 1;
const S = {
  ready: new Uint8Array(MAXM * SW),
  placedEnd: new Uint8Array(MAXM * SW),
  endOk: new Uint8Array(MAXM * SW),
  suff: new Uint8Array(MAXM * SW),
  prefFill: new Int32Array(SW),
  prefEmpty: new Int32Array(SW),
  diff: new Float64Array(SW),
  forced: new Int8Array(MAXN),
  fwd: new Float64Array(MAXM * SW),
  bwd: new Float64Array(MAXM * SW),
  rPos: new Int32Array(MAXM + 2),
  hiPos: new Int32Array(MAXM + 2),
};

const CAP = 1e12; // count cap: counts above this are "many"
function capAdd(a, b) {
  const s = a + b;
  return s > CAP ? CAP : s;
}

// Analyse one line. clue: block lengths, known: Int8Array n (-1/0/1).
// Fills S.ready / S.placedEnd / S.endOk / S.suff for this line.
// Returns 1 when at least one placement is consistent, else 0.
function analyzeLine(clue, known, n) {
  work++;
  const m = clue.length;
  const W = n + 1;
  const { ready, placedEnd, endOk, suff, prefFill, prefEmpty, rPos, hiPos } = S;
  // Clear only the region this line uses (one native fill each).
  const span = m * SW + W;
  ready.fill(0, 0, span);
  placedEnd.fill(0, 0, span);
  endOk.fill(0, 0, span);
  suff.fill(0, 0, span);
  prefFill[0] = 0;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    prefFill[i + 1] = prefFill[i] + (known[i] === 1 ? 1 : 0);
    prefEmpty[i + 1] = prefEmpty[i] + (known[i] === 0 ? 1 : 0);
  }
  const blockOk = (j, s) => {
    const len = clue[j];
    return s + len <= n && prefEmpty[s + len] - prefEmpty[s] === 0;
  };
  // ready[j][i]: first j blocks in [0,i), position i ready to start.
  // Earliest ready position for j blocks, and latest, bound the loop.
  {
    let s = 0;
    for (let j = 0; j <= m; j++) {
      rPos[j] = s;
      s += (j < m ? clue[j] : 0) + 1;
    }
    let t = 0;
    for (let j = m; j >= 0; j--) {
      // Remaining blocks j..m-1 need their lengths plus a gap
      // between consecutive blocks; hi is the exclusive bound.
      hiPos[j] = n - t + 1;
      t += (j > 0 ? clue[j - 1] : 0) + (j > 0 && j < m ? 1 : 0);
    }
  }
  ready[0] = 1;
  for (let j = 0; j <= m; j++) {
    const lo = rPos[j];
    const hi = hiPos[j] < n ? hiPos[j] : n;
    const base = j * SW;
    const len = j < m ? clue[j] : 0;
    for (let i = lo; i < hi; i++) {
      if (!ready[base + i]) continue;
      if (known[i] !== 1) ready[base + i + 1] = 1;
      if (j < m && i + len <= n && prefEmpty[i + len] - prefEmpty[i] === 0) {
        const e = i + len;
        placedEnd[base + e] = 1;
        if (e < n && known[e] !== 1) ready[base + SW + e + 1] = 1;
      }
    }
  }
  // endOk[j][i]: first j blocks somewhere inside [0,i).
  for (let i = 0; i <= n; i++) endOk[i] = prefFill[i] === 0 ? 1 : 0;
  for (let j = 1; j <= m; j++) {
    const base = j * SW;
    const prev = base - SW;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (endOk[base + i - 1] && known[i - 1] !== 1) v = 1;
      else if (placedEnd[prev + i]) v = 1;
      endOk[base + i] = v;
    }
  }
  if (!endOk[m * SW + n]) return 0;
  // suff[j][i]: blocks j.. can be placed in [i,n), position i ready.
  for (let i = 0; i <= n; i++) suff[m * SW + i] = prefFill[n] - prefFill[i] === 0 ? 1 : 0;
  for (let j = m - 1; j >= 0; j--) {
    const base = j * SW;
    const len = clue[j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && known[i] !== 1 && suff[base + i + 1]) v = 1;
      else if (i + len <= n && prefEmpty[i + len] - prefEmpty[i] === 0) {
        const e = i + len;
        if (e === n) v = j + 1 === m ? 1 : 0;
        else if (known[e] !== 1 && suff[base + SW + e + 1]) v = 1;
      }
      suff[base + i] = v;
    }
  }
  return 1;
}

// Forced cells of the analysed line, written into S.forced.
// Returns S.forced, or null on contradiction (should not happen
// when analyzeLine returned 1, except for a both-impossible cell).
function forcedOf(clue, known, n) {
  const m = clue.length;
  const W = n + 1;
  const { ready, endOk, suff, prefEmpty, diff, forced } = S;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    const base = j * SW;
    for (let s = 0; s + len <= n; s++) {
      if (!ready[base + s]) continue;
      if (prefEmpty[s + len] - prefEmpty[s] !== 0) continue;
      const e = s + len;
      let okAfter;
      if (e === n) okAfter = j + 1 === m;
      else okAfter = known[e] !== 1 && suff[base + SW + e + 1] === 1;
      if (!okAfter) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    const possFill = run > 0;
    let possEmpty = known[p] !== 1;
    if (possEmpty) {
      possEmpty = false;
      for (let j = 0; j <= m; j++) {
        if (endOk[j * SW + p] && suff[j * SW + p + 1]) {
          possEmpty = true;
          break;
        }
      }
    }
    if (possFill && !possEmpty) forced[p] = 1;
    else if (!possFill && possEmpty) forced[p] = 0;
    else if (!possFill && !possEmpty) return null;
    else forced[p] = -1;
  }
  return forced;
}

// Cache of line results, keyed by line id + exact known pattern.
// Pure speedup: every entry is a deterministic function of its key,
// so a hit can never change the output. Bounded; clearing it only
// costs time, never correctness.
const lineCache = new Map();
const CACHE_MAX = 80000;
function cacheKey(lineId, lineBuf, n) {
  return lineId + '|' + lineBuf.subarray(0, n).join('');
}
function cachePut(key, entry) {
  if (lineCache.size >= CACHE_MAX) lineCache.clear();
  lineCache.set(key, entry);
}

// Second cache, for placement counts and fill-count marginals used
// only to choose a branch (heuristic). Keyed by a 32-bit FNV hash
// of the pattern: a collision can only make the search pick a
// different branch, never a wrong answer, so a cheap hash is fine.
const fcCache = new Map();
function fcHash(lineBuf, n) {
  let h = 2166136261;
  for (let i = 0; i < n; i++) {
    h ^= lineBuf[i] + 2;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

// Number of consistent placements of the analysed line (capped).
// Also fills S.fwd / S.bwd for fill-count queries. Self-contained:
// computes its own prefix counts from `known`.
// (Analyses are cached by pattern in the callers; counts are used
// only to choose a branch, never for correctness.)
function countPlacements(clue, known, n) {
  const m = clue.length;
  const W = n + 1;
  const { prefFill, prefEmpty, fwd, bwd, rPos, hiPos } = S;
  prefFill[0] = 0;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    prefFill[i + 1] = prefFill[i] + (known[i] === 1 ? 1 : 0);
    prefEmpty[i + 1] = prefEmpty[i] + (known[i] === 0 ? 1 : 0);
  }
  fwd.fill(0, 0, (m + 1) * SW);
  bwd.fill(0, 0, (m + 1) * SW);
  // Position bounds for j blocks placed (same as analyzeLine).
  {
    let s = 0;
    for (let j = 0; j <= m; j++) {
      rPos[j] = s;
      s += (j < m ? clue[j] : 0) + 1;
    }
    let t = 0;
    for (let j = m; j >= 0; j--) {
      hiPos[j] = n - t + 1;
      t += (j > 0 ? clue[j - 1] : 0) + (j > 0 && j < m ? 1 : 0);
    }
  }
  fwd[0] = 1;
  let done = 0;
  for (let j = 0; j <= m; j++) {
    const base = j * SW;
    const len = j < m ? clue[j] : 0;
    const lo = rPos[j];
    const hi = hiPos[j] < n ? hiPos[j] : n;
    for (let i = lo; i < hi; i++) {
      const c = fwd[base + i];
      if (!c) continue;
      if (known[i] !== 1) {
        const nv = fwd[base + i + 1] + c;
        fwd[base + i + 1] = nv > CAP ? CAP : nv;
      }
      if (j < m && i + len <= n && prefEmpty[i + len] - prefEmpty[i] === 0) {
        const e = i + len;
        if (e === n) {
          if (j + 1 === m) {
            done += c;
            if (done > CAP) done = CAP;
          }
        } else if (known[e] !== 1) {
          const t2 = fwd[base + SW + e + 1] + c;
          fwd[base + SW + e + 1] = t2 > CAP ? CAP : t2;
        }
      }
    }
  }
  for (let i = 0; i <= n; i++) bwd[m * SW + i] = prefFill[n] - prefFill[i] === 0 ? 1 : 0;
  for (let j = m - 1; j >= 0; j--) {
    const base = j * SW;
    const len = clue[j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && known[i] !== 1) v = bwd[base + i + 1];
      if (i + len <= n && prefEmpty[i + len] - prefEmpty[i] === 0) {
        const e = i + len;
        if (e === n) {
          if (j + 1 === m) {
            v += 1;
            if (v > CAP) v = CAP;
          }
        } else if (known[e] !== 1) {
          v += bwd[base + SW + e + 1];
          if (v > CAP) v = CAP;
        }
      }
      bwd[base + i] = v;
    }
  }
  const tot = fwd[m * SW + n] + done;
  return tot > CAP ? CAP : tot;
}

// Fill counts per cell: out[p] = placements where cell p is filled.
// Requires countPlacements to have run on the same line.
function fillCounts(clue, known, n, total, out) {
  const m = clue.length;
  const W = n + 1;
  const { prefEmpty, fwd, bwd, diff } = S;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      const c = fwd[j * SW + s];
      if (!c) continue;
      if (prefEmpty[s + len] - prefEmpty[s] !== 0) continue;
      const e = s + len;
      let after;
      if (e === n) after = j + 1 === m ? 1 : 0;
      else after = known[e] !== 1 ? bwd[(j + 1) * SW + e + 1] : 0;
      if (!after) continue;
      const w = Math.min(CAP, c * after);
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    out[p] = run;
  }
}

// Enumerate placements of the analysed line (at most `cap` of
// them). Each placement is an Int8Array of 0/1 of length n.
// Uses S.suff for pruning; deterministic order.
function enumPlacements(clue, known, n, cap) {
  const m = clue.length;
  const W = n + 1;
  const { suff, prefFill, prefEmpty } = S;
  const out = [];
  const cur = new Int8Array(n);
  const noFill = (a, b) => a >= b || prefFill[b] - prefFill[a] === 0;
  const blockOk = (j, s) => {
    const len = clue[j];
    return s + len <= n && prefEmpty[s + len] - prefEmpty[s] === 0;
  };
  function gen(j, pos) {
    if (out.length >= cap) return;
    if (j === m) {
      if (noFill(pos, n)) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= n; s++) {
      if (!noFill(pos, s)) break; // a filled cell blocks later starts
      if (!blockOk(j, s)) continue;
      const e = s + len;
      let okAfter;
      if (e === n) okAfter = j + 1 === m;
      else okAfter = known[e] !== 1 && suff[(j + 1) * SW + e + 1] === 1;
      if (!okAfter) continue;
      for (let t = s; t < e; t++) cur[t] = 1;
      gen(j + 1, e + 1);
      for (let t = s; t < e; t++) cur[t] = 0;
      if (out.length >= cap) return;
    }
  }
  gen(0, 0);
  return out;
}

// ------------------------------------------------------------------
// Propagation. `init` is an array of line ids to start from
// (null = all lines). Returns 1 solved, 0 stalled, -1 contradiction.
// Mutates grid in place.
// ------------------------------------------------------------------
function propagate(grid, W, H, rowClues, colClues, init) {
  const totalLines = W + H;
  const inQueue = new Uint8Array(totalLines);
  const queue = [];
  const push = (l) => {
    if (!inQueue[l]) {
      queue.push(l);
      inQueue[l] = 1;
    }
  };
  if (init === null) {
    for (let i = 0; i < totalLines; i++) push(i);
  } else {
    for (const l of init) push(l);
  }
  const lineBuf = new Int8Array(Math.max(W, H));
  let unknown = 0;
  for (let i = 0; i < W * H; i++) if (grid[i] === -1) unknown++;
  let head = 0;
  while (head < queue.length) {
    const line = queue[head++];
    inQueue[line] = 0;
    let isRow, idx, n, clue;
    if (line < H) {
      isRow = true;
      idx = line;
      n = W;
      clue = rowClues[idx];
      for (let i = 0; i < n; i++) lineBuf[i] = grid[idx * W + i];
    } else {
      isRow = false;
      idx = line - H;
      n = H;
      clue = colClues[idx];
      for (let i = 0; i < n; i++) lineBuf[i] = grid[i * W + idx];
    }
    const key = cacheKey(line, lineBuf, n);
    const entry = lineCache.get(key);
    let forced;
    if (entry !== undefined && entry.f !== undefined) {
      forced = entry.f;
      if (forced === null) return -1;
    } else {
      if (!analyzeLine(clue, lineBuf, n)) {
        cachePut(key, { f: null });
        return -1;
      }
      const f = forcedOf(clue, lineBuf, n);
      if (f === null) {
        cachePut(key, { f: null });
        return -1;
      }
      forced = f.slice();
      cachePut(key, { f: forced });
    }
    for (let i = 0; i < n; i++) {
      const v = forced[i];
      if (v === -1) continue;
      const pos = isRow ? idx * W + i : i * W + idx;
      if (grid[pos] === -1) {
        grid[pos] = v;
        unknown--;
        push(isRow ? H + i : i);
      } else if (grid[pos] !== v) {
        return -1;
      }
    }
    if (unknown === 0) return 1;
  }
  return unknown === 0 ? 1 : 0;
}

// Placement branching was the poison: even lines with <=4
// placements fan out into badly-ordered subtrees, while cell-only
// decimation solves the 40-side tier in ~1k nodes. Keep it off.
const PLACEMENT_BRANCH_MAX = 0;

// Scratch for per-cell fill probabilities from row / column lines.
const margRow = new Float64Array(70 * 70);
const margCol = new Float64Array(70 * 70);

// Choose a branch: compute every line's fill-count marginals
// (cached by pattern), combine each unknown cell's row and column
// marginals by log-odds, and return the most certain cell plus
// the smallest-placement-count line (for placement branching when
// a line has collapsed to few placements). Returns
// {bestLine, bestCell} where bestCell is {y, x, P} or null.
function chooseBranch(grid, W, H, rowClues, colClues) {
  const lineBuf = new Int8Array(Math.max(W, H));
  const fc = new Float64Array(Math.max(W, H));
  let bestLine = null;
  const consider = (line, isRow, idx, n, clue, marg) => {
    let unk = 0;
    if (isRow) {
      for (let i = 0; i < n; i++) {
        lineBuf[i] = grid[idx * W + i];
        if (lineBuf[i] === -1) unk++;
      }
    } else {
      for (let i = 0; i < n; i++) {
        lineBuf[i] = grid[i * W + idx];
        if (lineBuf[i] === -1) unk++;
      }
    }
    if (unk === 0) {
      for (let i = 0; i < n; i++) {
        const pos = isRow ? idx * W + i : i * W + idx;
        marg[pos] = grid[pos] === 1 ? 1 : 0;
      }
      return;
    }
    const key = line * 4294967296 + fcHash(lineBuf, n);
    const entry = fcCache.get(key);
    let total;
    let farr;
    if (entry !== undefined) {
      total = entry.c;
      farr = entry.fc;
    } else {
      total = countPlacements(clue, lineBuf, n);
      fillCounts(clue, lineBuf, n, total, fc);
      farr = fc.slice();
      if (fcCache.size >= CACHE_MAX) fcCache.clear();
      fcCache.set(key, { c: total, fc: farr });
    }
    if (total === 0) {
      for (let i = 0; i < n; i++) {
        const pos = isRow ? idx * W + i : i * W + idx;
        marg[pos] = 0.5;
      }
      return;
    }
    for (let i = 0; i < n; i++) {
      const pos = isRow ? idx * W + i : i * W + idx;
      marg[pos] = farr[i] / total;
    }
    if (bestLine === null || total < bestLine.total) {
      bestLine = { isRow, idx, n, clue, total, known: lineBuf.slice() };
    }
  };
  for (let y = 0; y < H; y++) consider(y, true, y, W, rowClues[y], margRow);
  for (let x = 0; x < W; x++) consider(H + x, false, x, H, colClues[x], margCol);
  // Most certain unknown cell by combined log-odds.
  let bestCell = null;
  let bestCert = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const pos = y * W + x;
      if (grid[pos] !== -1) continue;
      let r = margRow[pos];
      let c = margCol[pos];
      if (r < 1e-9) r = 1e-9;
      else if (r > 1 - 1e-9) r = 1 - 1e-9;
      if (c < 1e-9) c = 1e-9;
      else if (c > 1 - 1e-9) c = 1 - 1e-9;
      const L = Math.log(r / (1 - r)) + Math.log(c / (1 - c));
      const P = 1 / (1 + Math.exp(-L));
      const cert = P > 0.5 ? P - 0.5 : 0.5 - P;
      if (cert > bestCert) {
        bestCert = cert;
        bestCell = { y, x, P };
      }
    }
  }
  return { bestLine, bestCell };
}

function search(grid, W, H, rowClues, colClues, init, budget) {
  nodes++;
  if (nodes > budget.nodes) return null;
  const g = grid.slice();
  const r = propagate(g, W, H, rowClues, colClues, init);
  if (r === -1) return null;
  if (r === 1) return g;
  if (work > budget.work) return null;
  const choice = chooseBranch(g, W, H, rowClues, colClues);
  if (work > budget.work) return null;
  const br = choice.bestLine;
  if (br !== null && br.total <= PLACEMENT_BRANCH_MAX) {
    // Branch over the whole line's placements, most likely first:
    // score each placement by the line's own per-cell fill counts
    // (log-likelihood under the line's placement marginals), so
    // the planted placement tends to be tried early.
    if (!analyzeLine(br.clue, br.known, br.n)) return null;
    const placements = enumPlacements(br.clue, br.known, br.n, PLACEMENT_BRANCH_MAX);
    countPlacements(br.clue, br.known, br.n);
    const fc = new Float64Array(br.n);
    fillCounts(br.clue, br.known, br.n, br.total, fc);
    const scored = placements.map((pl, k) => {
      let s = 0;
      for (let i = 0; i < br.n; i++) {
        const p = fc[i] / br.total;
        s += pl[i] === 1 ? Math.log(p) : Math.log(1 - p);
      }
      return [s, k, pl];
    });
    scored.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
    for (const [, , pl] of scored) {
      const child = g.slice();
      const changed = [];
      for (let i = 0; i < br.n; i++) {
        const pos = br.isRow ? br.idx * W + i : i * W + br.idx;
        if (child[pos] === -1 && child[pos] !== pl[i]) {
          child[pos] = pl[i];
          changed.push(br.isRow ? H + i : i);
        } else if (child[pos] !== -1 && child[pos] !== pl[i]) {
          changed.length = 0;
          break;
        }
      }
      // Placement contradicts already-known cells: skip.
      let ok = true;
      for (let i = 0; i < br.n; i++) {
        const pos = br.isRow ? br.idx * W + i : i * W + br.idx;
        if (g[pos] !== -1 && g[pos] !== pl[i]) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      const solved = search(child, W, H, rowClues, colClues, changed, budget);
      if (solved !== null) return solved;
      if (work > budget.work || nodes > budget.nodes) return null;
    }
    return null;
  }
  // Otherwise branch on the most certain unknown cell (decimation):
  // its combined row+column marginal is closest to 0 or 1, so the
  // likely value is usually right; try it first.
  const cell = choice.bestCell;
  if (cell === null) return g; // no unknowns left (should be r===1)
  const y = cell.y;
  const x = cell.x;
  const pos = y * W + x;
  const order = cell.P >= 0.5 ? [1, 0] : [0, 1];
  for (const v of order) {
    const child = g.slice();
    child[pos] = v;
    const solved = search(child, W, H, rowClues, colClues, [y, H + x], budget);
    if (solved !== null) return solved;
    if (work > budget.work || nodes > budget.nodes) return null;
  }
  return null;
}

function solvePuzzle(W, H, rowClues, colClues) {
  // The caches are keyed by line id + pattern, which is only
  // unique within one puzzle's clues: clear them per instance so a
  // later puzzle can never reuse an earlier puzzle's line results.
  lineCache.clear();
  fcCache.clear();
  const cells = W * H;
  const budget = {
    work: work + 120000 + 120 * cells,
    // Node cap: solved practice instances need <=64 nodes, while the
    // unsolved ones still fail at 300k nodes, so a large cap only
    // burns wall time. 4000 nodes keeps a wide margin for harder
    // draws of the solvable tiers and keeps the whole set fast.
    nodes: nodes + 4000,
  };
  // Global backstop: if earlier instances already burned most of
  // the counted budget, answer this one by propagation only so
  // the whole run still finishes with valid-format grids.
  if (work > 1000000 || nodes > 50000) {
    const g = new Int8Array(cells).fill(-1);
    propagate(g, W, H, rowClues, colClues, null);
    const out = new Int8Array(cells);
    for (let i = 0; i < cells; i++) out[i] = g[i] === 1 ? 1 : 0;
    return out;
  }
  const grid = new Int8Array(cells).fill(-1);
  const solved = search(grid, W, H, rowClues, colClues, null, budget);
  if (solved !== null) return solved;
  const g = new Int8Array(cells).fill(-1);
  propagate(g, W, H, rowClues, colClues, null);
  const out = new Int8Array(cells);
  for (let i = 0; i < cells; i++) out[i] = g[i] === 1 ? 1 : 0;
  return out;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [];
  for (let y = 0; y < H; y++) rowClues.push(clue(lines[1 + y]));
  const colClues = [];
  for (let x = 0; x < W; x++) colClues.push(clue(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const { W, H, rowClues, colClues } = parsePuzzle(
      readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'),
    );
    const solved = solvePuzzle(W, H, rowClues, colClues);
    const rows = [];
    for (let y = 0; y < H; y++) {
      let s = '';
      for (let x = 0; x < W; x++) s += solved[y * W + x] === 1 ? '#' : '.';
      rows.push(s);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
