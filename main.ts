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
let lsSteps = 0; // counted local-search steps (annealing + descent)

// Deterministic RNG (mulberry32). Fixed seed: every run draws the
// same sequence, so local search is byte-identical across runs.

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

// Forbidden block starts, from block probing: line id -> Set of
// j*100+s. A start eliminated by probing can never occur in a
// solution, so line analyses must never place a block there.
// Eliminations only ever REMOVE placements, so a line result cached
// under a looser forbidden set stays sound under a tighter one;
// forbidVer is bumped (and the cache cleared) when a probing round
// applies new eliminations, so later rounds see the tighter set.
const forbidMap = new Map();
let forbidVer = 0;
let curForbid = null; // Set of j*100+s for the line being analysed, or null

const CAP = 1e12; // count cap: counts above this are "many"
const INF = 1e9; // line-cost infinity (a line's cost never exceeds ~70)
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
      if (j < m && i + len <= n && prefEmpty[i + len] - prefEmpty[i] === 0 && !(curForbid && curForbid.has(j * 100 + i))) {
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
      else if (i + len <= n && prefEmpty[i + len] - prefEmpty[i] === 0 && !(curForbid && curForbid.has(j * 100 + i))) {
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
      if (curForbid && curForbid.has(j * 100 + s)) continue;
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
  return lineId + '|' + forbidVer + '|' + lineBuf.subarray(0, n).join('');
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
    curForbid = forbidMap.get(line) || null;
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

// Feasible block starts of one line under the current forbidden
// set: for each block, the start positions consistent with the
// known cells and with the line's other blocks.
function feasibleStarts(clue, known, n, lineId) {
  curForbid = forbidMap.get(lineId) || null;
  if (!analyzeLine(clue, known, n)) {
    curForbid = null;
    return null;
  }
  const m = clue.length;
  const out = [];
  const { ready, suff, prefEmpty } = S;
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    const starts = [];
    for (let s = 0; s + len <= n; s++) {
      if (!ready[j * SW + s]) continue;
      if (curForbid && curForbid.has(j * 100 + s)) continue;
      if (prefEmpty[s + len] - prefEmpty[s] !== 0) continue;
      const e = s + len;
      let okAfter;
      if (e === n) okAfter = j + 1 === m;
      else okAfter = known[e] !== 1 && suff[(j + 1) * SW + e + 1] === 1;
      if (okAfter) starts.push(s);
    }
    out.push(starts);
  }
  curForbid = null;
  return out;
}

// SINGLE-CELL PROBING: for each unknown cell, tentatively set it
// filled and empty and propagate each way; if one side contradicts,
// the other value is forced. Repeat to a fixed point (bounded by
// counted work). Returns 1 solved, 0 stalled, -1 contradiction.
// This is the classic strong technique for hard random nonograms:
// on the 44x43 practice instance it drives 1,874 unknowns down to
// 26, where plain search then finishes immediately.
function cellProbing(grid, W, H, rowClues, colClues, maxPasses, workLimit) {
  for (let pass = 0; pass < maxPasses; pass++) {
    let forced = 0;
    for (let pos = 0; pos < W * H; pos++) {
      if (grid[pos] !== -1) continue;
      if (work > workLimit) return 0;
      const y = Math.floor(pos / W);
      const x = pos % W;
      let ok1 = false;
      let ok0 = false;
      for (const v of [1, 0]) {
        const c = grid.slice();
        c[pos] = v;
        if (propagate(c, W, H, rowClues, colClues, [y, H + x]) !== -1) {
          if (v === 1) ok1 = true;
          else ok0 = true;
        }
      }
      if (ok1 && !ok0) {
        grid[pos] = 1;
        forced++;
      } else if (ok0 && !ok1) {
        grid[pos] = 0;
        forced++;
      } else if (!ok1 && !ok0) {
        return -1;
      }
    }
    const r = propagate(grid, W, H, rowClues, colClues, null);
    if (r === -1) return -1;
    if (r === 1) return 1;
    if (forced === 0) return 0;
  }
  return 0;
}

// BLOCK PROBING: for each line, for each feasible start of each
// block, tentatively place that block (plus its mandatory empty
// neighbours) and propagate; if it contradicts, the start is
// eliminated from the line for good. Eliminations tighten the
// line analyses, which can force new cells and cascade. Only
// dirty lines are probed each round: a line becomes dirty when
// propagation forces a cell on it or an elimination lands on it.
// Bounded by counted probes and counted work.
function blockProbing(grid, W, H, rowClues, colClues, maxRounds, probeLimit, workLimit) {
  const totalLines = W + H;
  const dirty = new Uint8Array(totalLines).fill(1);
  const lineBuf = new Int8Array(Math.max(W, H));
  let probes = 0;
  for (let round = 0; round < maxRounds; round++) {
    let newElim = 0;
    for (let line = 0; line < totalLines; line++) {
      if (!dirty[line]) continue;
      dirty[line] = 0;
      if (probes >= probeLimit || work > workLimit) return 0;
      const isRow = line < H;
      const idx = isRow ? line : line - H;
      const n = isRow ? W : H;
      const clue = isRow ? rowClues[idx] : colClues[idx];
      for (let i = 0; i < n; i++) lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
      const fs = feasibleStarts(clue, lineBuf, n, line);
      if (!fs) return -1;
      let forb = forbidMap.get(line);
      for (let j = 0; j < clue.length; j++) {
        for (const s of fs[j]) {
          if (probes >= probeLimit || work > workLimit) return 0;
          const len = clue[j];
          const e = s + len;
          const c = grid.slice();
          const changed = [];
          let ok = true;
          const setCell = (pos, v) => {
            if (c[pos] === -1) {
              c[pos] = v;
              changed.push(pos);
            } else if (c[pos] !== v) {
              ok = false;
            }
          };
          for (let t = s; t < e; t++) setCell(isRow ? idx * W + t : t * W + idx, 1);
          if (e < n) setCell(isRow ? idx * W + e : e * W + idx, 0);
          if (s > 0) setCell(isRow ? idx * W + s - 1 : (s - 1) * W + idx, 0);
          if (!ok) continue;
          probes++;
          const init = [line];
          for (const pos of changed) init.push(Math.floor(pos / W), H + (pos % W));
          if (propagate(c, W, H, rowClues, colClues, init) === -1) {
            if (!forb) {
              forb = new Set();
              forbidMap.set(line, forb);
            }
            if (!forb.has(j * 100 + s)) {
              forb.add(j * 100 + s);
              newElim++;
              dirty[line] = 1;
            }
          }
        }
      }
    }
    if (newElim > 0) {
      forbidVer++;
      lineCache.clear();
    }
    const before = grid.slice();
    const r = propagate(grid, W, H, rowClues, colClues, null);
    if (r === -1) return -1;
    if (r === 1) return 1;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== before[i]) {
        dirty[Math.floor(i / W)] = 1;
        dirty[H + (i % W)] = 1;
      }
    }
    if (newElim === 0) return 0;
  }
  return 0;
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

// ------------------------------------------------------------------
// Local search (finisher for the hard tiers). Cost of a grid is the
// sum over all lines of the minimum Hamming distance to a placement
// satisfying the line's clue; a grid is a solution exactly when
// the cost is 0. Two tools share one exact line-cost engine:
// forward/backward min-cost tables per line, from which the cost
// of a line with one cell forced to either value follows in O(m).
// The engine was verified against brute-force enumeration on
// hundreds of random lines (the first, naive DP for this cost was
// wrong: its empty-cell transition advanced the block layer, so
// it could only place a block at the line's start; the tables
// below use the corrected recurrence).
// ------------------------------------------------------------------
function lsRng(seed) {
  let a = seed;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function lsMakeTables(clue, n) {
  const m = clue.length;
  const W = n + 1;
  return {
    fwd: new Int32Array((m + 1) * W),
    bwd: new Int32Array((m + 1) * W),
    pref: new Int32Array(W),
    pat: new Int8Array(n),
    m,
    n,
    clue,
  };
}

function lsRebuildTables(T, pat) {
  const { fwd, bwd, pref, m, n, clue } = T;
  const W = n + 1;
  T.pat.set(pat);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + pat[i];
  fwd.fill(INF);
  bwd.fill(INF);
  fwd[0] = 0;
  for (let j = 0; j <= m; j++) {
    const base = j * W;
    for (let i = 0; i < n; i++) {
      const c = fwd[base + i];
      if (c >= INF) continue;
      const v = c + pat[i];
      if (v < fwd[base + i + 1]) fwd[base + i + 1] = v;
    }
    if (j === m) break;
    const len = clue[j];
    for (let i = 0; i <= n; i++) {
      const c = fwd[base + i];
      if (c >= INF) continue;
      const e = i + len;
      if (e > n) continue;
      const bc = len - (pref[e] - pref[i]);
      if (e === n) {
        if (j + 1 === m) {
          const v = c + bc;
          if (v < fwd[(j + 1) * W + e]) fwd[(j + 1) * W + e] = v;
        }
      } else {
        const v = c + bc + pat[e];
        if (v < fwd[(j + 1) * W + e + 1]) fwd[(j + 1) * W + e + 1] = v;
      }
    }
  }
  for (let i = 0; i <= n; i++) bwd[m * W + i] = pref[n] - pref[i];
  for (let j = m - 1; j >= 0; j--) {
    const base = j * W;
    const len = clue[j];
    for (let i = n; i >= 0; i--) {
      let best = INF;
      if (i < n) {
        const c = bwd[base + i + 1];
        if (c < INF) best = c + pat[i];
      }
      const e = i + len;
      if (e <= n) {
        const bc = len - (pref[e] - pref[i]);
        if (e === n) {
          if (j + 1 === m && bc < best) best = bc;
        } else {
          const c = bwd[(j + 1) * W + e + 1];
          if (c < INF) {
            const v = bc + pat[e] + c;
            if (v < best) best = v;
          }
        }
      }
      bwd[base + i] = best;
    }
  }
  return T;
}

function lsLineCost(T) {
  const { fwd, pref, m, n } = T;
  const W = n + 1;
  let best = INF;
  for (let i = 0; i <= n; i++) {
    if (fwd[m * W + i] < INF) {
      const c = fwd[m * W + i] + (pref[n] - pref[i]);
      if (c < best) best = c;
    }
  }
  return best;
}

// Min cost of this line over placements with cell p filled (A)
// and with cell p empty (B), against the line's current pattern.
function lsMinCostCell(T, p) {
  const { fwd, bwd, pref, m, n, clue, pat } = T;
  const W = n + 1;
  let A = INF;
  let B = INF;
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    const sMin = Math.max(0, p - len + 1);
    const sMax = Math.min(p, n - len);
    for (let s = sMin; s <= sMax; s++) {
      const f = fwd[j * W + s];
      if (f >= INF) continue;
      const e = s + len;
      const z = len - (pref[e] - pref[s]);
      const gap = e < n ? pat[e] : 0;
      const b = bwd[(j + 1) * W + (e < n ? e + 1 : e)];
      if (b >= INF) continue;
      const tot = f + z + gap + b;
      if (tot < A) A = tot;
    }
  }
  for (let j = 0; j <= m; j++) {
    const ord = fwd[j * W + p] + pat[p] + bwd[j * W + p + 1];
    if (ord < B) B = ord;
    if (j >= 1) {
      const len = clue[j - 1];
      const s = p - len;
      if (s >= 0) {
        const f = fwd[(j - 1) * W + s];
        if (f < INF) {
          const z = len - (pref[p] - pref[s]);
          const tot = f + z + pat[p] + bwd[j * W + p + 1];
          if (tot < B) B = tot;
        }
      }
    }
  }
  return { A, B };
}

// Cost of this line if cell p were set to v (other cells as now).
function lsCostForced(T, p, v) {
  const { A, B } = lsMinCostCell(T, p);
  const pv = T.pat[p];
  if (v === pv) return Math.min(A, B);
  if (v === 1) return Math.min(A - 1, B + 1);
  return Math.min(A + 1, B - 1);
}

// Best placement of one line given per-cell costs c0[x], c1[x]:
// the placement minimising the sum of the cells' costs. Returns
// {pl, cost}. Used by coordinate descent.
const lsC0 = new Float64Array(72);
const lsC1 = new Float64Array(72);
function lsBestPlacement(clue, n, c0, c1) {
  const m = clue.length;
  const W = n + 1;
  const dp = new Float64Array((m + 1) * W).fill(Infinity);
  dp[0] = 0;
  const p0 = new Float64Array(W + 1);
  const p1 = new Float64Array(W + 1);
  for (let i = 0; i < n; i++) {
    p0[i + 1] = p0[i] + c0[i];
    p1[i + 1] = p1[i] + c1[i];
  }
  for (let j = 0; j <= m; j++) {
    for (let i = 0; i < n; i++) {
      const c = dp[j * W + i];
      if (!isFinite(c)) continue;
      if (c + c0[i] < dp[j * W + i + 1]) dp[j * W + i + 1] = c + c0[i];
      if (j < m) {
        const len = clue[j];
        const e = i + len;
        if (e <= n) {
          let v = c + (p1[e] - p1[i]);
          const ni = e < n ? e + 1 : e;
          if (e < n) v += c0[e];
          if (v < dp[(j + 1) * W + ni]) dp[(j + 1) * W + ni] = v;
        }
      }
    }
  }
  let best = Infinity;
  let bi = 0;
  for (let i = 0; i <= n; i++) {
    const c = dp[m * W + i] + (p0[n] - p0[i]);
    if (c < best) {
      best = c;
      bi = i;
    }
  }
  const pl = new Int8Array(n);
  let j = m;
  let i = bi;
  while (j > 0) {
    let found = false;
    const len = clue[j - 1];
    for (let s = 0; s <= n; s++) {
      const e = s + len;
      if (e > n) continue;
      const ni = e < n ? e + 1 : e;
      if (ni !== i) continue;
      const prev = dp[(j - 1) * W + s];
      if (!isFinite(prev)) continue;
      let v = prev + (p1[e] - p1[s]);
      if (e < n) v += c0[e];
      if (Math.abs(v - dp[j * W + i]) < 1e-9) {
        for (let t = s; t < e; t++) pl[t] = 1;
        i = s;
        j--;
        found = true;
        break;
      }
    }
    if (!found) {
      for (let s = i - 1; s >= 0; s--) {
        const prev = dp[j * W + s];
        if (!isFinite(prev)) continue;
        if (Math.abs(prev + (p0[i] - p0[s]) - dp[j * W + i]) < 1e-9) {
          i = s;
          found = true;
          break;
        }
      }
      if (!found) break;
    }
  }
  return { pl, cost: best };
}

// Independent verification: compute the grid's row/column clues
// directly and compare with the given ones. A local-search grid
// is only trusted when this passes.
function lsVerifyGrid(grid, W, H, rowClues, colClues) {
  for (let y = 0; y < H; y++) {
    const clue = rowClues[y];
    let k = 0;
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === 1) run++;
      else if (run > 0) {
        if (k >= clue.length || clue[k] !== run) return false;
        k++;
        run = 0;
      }
    }
    if (run > 0) {
      if (k >= clue.length || clue[k] !== run) return false;
      k++;
    }
    if (k !== clue.length) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue = colClues[x];
    let k = 0;
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === 1) run++;
      else if (run > 0) {
        if (k >= clue.length || clue[k] !== run) return false;
        k++;
        run = 0;
      }
    }
    if (run > 0) {
      if (k >= clue.length || clue[k] !== run) return false;
      k++;
    }
    if (k !== clue.length) return false;
  }
  return true;
}

// Coordinate descent + simulated annealing over the unknown
// cells of a partially solved grid (known cells held fixed).
// Returns a verified solution grid, or null. All budgets are
// counted steps, never wall time.
function localSearchFinish(partial, W, H, rowClues, colClues, annealSteps) {
  const rnd = lsRng(0x9e3779b9);
  const grid = partial.slice();
  const free = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === -1) {
      free[i] = 1;
      grid[i] = rnd() < 0.5 ? 1 : 0;
    }
  }
  const rowPat = new Int8Array(W);
  const colPat = new Int8Array(H);
  const rowT = [];
  const colT = [];
  const rowCost = new Float64Array(H);
  const colCost = new Float64Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowPat[x] = grid[y * W + x];
    const T = lsMakeTables(rowClues[y], W);
    lsRebuildTables(T, rowPat);
    rowT.push(T);
    rowCost[y] = lsLineCost(T);
    total += rowCost[y];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colPat[y] = grid[y * W + x];
    const T = lsMakeTables(colClues[x], H);
    lsRebuildTables(T, colPat);
    colT.push(T);
    colCost[x] = lsLineCost(T);
    total += colCost[x];
  }
  if (total === 0 && lsVerifyGrid(grid, W, H, rowClues, colClues)) return grid;
  const rebuildRow = (y) => {
    for (let x = 0; x < W; x++) rowPat[x] = grid[y * W + x];
    lsRebuildTables(rowT[y], rowPat);
  };
  const rebuildCol = (x) => {
    for (let y = 0; y < H; y++) colPat[y] = grid[y * W + x];
    lsRebuildTables(colT[x], colPat);
  };
  // Coordinate descent: repeatedly replace each line by the
  // placement minimising the sum of the crossing lines' forced
  // costs, until no line improves. Fast (a few sweeps) and
  // decisive: from a probed start it cuts the cost by ~80%.
  const coordSweeps = (maxSweeps) => {
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      let improved = 0;
      const order = [];
      for (let y = 0; y < H; y++) order.push(y);
      for (let i = H - 1; i > 0; i--) {
        const k = (rnd() * (i + 1)) | 0;
        const t = order[i];
        order[i] = order[k];
        order[k] = t;
      }
      for (const y of order) {
        for (let x = 0; x < W; x++) {
          if (!free[y * W + x]) {
            lsC0[x] = grid[y * W + x] === 0 ? 0 : 1e6;
            lsC1[x] = grid[y * W + x] === 1 ? 0 : 1e6;
          } else {
            lsC0[x] = lsCostForced(colT[x], y, 0);
            lsC1[x] = lsCostForced(colT[x], y, 1);
          }
        }
        const { pl } = lsBestPlacement(rowClues[y], W, lsC0, lsC1);
        let d = -rowCost[y];
        const changed = [];
        for (let x = 0; x < W; x++) {
          if (pl[x] !== grid[y * W + x]) {
            changed.push(x);
            d += (pl[x] === 1 ? lsC1[x] : lsC0[x]) - colCost[x];
          }
        }
        if (d < 0) {
          for (const x of changed) {
            grid[y * W + x] = pl[x];
            rebuildCol(x);
            colCost[x] = lsLineCost(colT[x]);
          }
          rebuildRow(y);
          rowCost[y] = 0;
          total += d;
          improved++;
        }
      }
      const order2 = [];
      for (let x = 0; x < W; x++) order2.push(x);
      for (let i = W - 1; i > 0; i--) {
        const k = (rnd() * (i + 1)) | 0;
        const t = order2[i];
        order2[i] = order2[k];
        order2[k] = t;
      }
      for (const x of order2) {
        for (let y = 0; y < H; y++) {
          if (!free[y * W + x]) {
            lsC0[y] = grid[y * W + x] === 0 ? 0 : 1e6;
            lsC1[y] = grid[y * W + x] === 1 ? 0 : 1e6;
          } else {
            lsC0[y] = lsCostForced(rowT[y], x, 0);
            lsC1[y] = lsCostForced(rowT[y], x, 1);
          }
        }
        const { pl } = lsBestPlacement(colClues[x], H, lsC0, lsC1);
        let d = -colCost[x];
        const changed = [];
        for (let y = 0; y < H; y++) {
          if (pl[y] !== grid[y * W + x]) {
            changed.push(y);
            d += (pl[y] === 1 ? lsC1[y] : lsC0[y]) - rowCost[y];
          }
        }
        if (d < 0) {
          for (const y of changed) {
            grid[y * W + x] = pl[y];
            rebuildRow(y);
            rowCost[y] = lsLineCost(rowT[y]);
          }
          rebuildCol(x);
          colCost[x] = 0;
          total += d;
          improved++;
        }
      }
      if (total === 0) return true;
      if (improved === 0) break;
    }
    return total === 0;
  };
  if (coordSweeps(40)) {
    return lsVerifyGrid(grid, W, H, rowClues, colClues) ? grid : null;
  }
  // Simulated annealing (single-cell flips, linear cooling) from
  // the descent's local optimum, then one more descent.
  const flipDelta = (T, p) => {
    const { A, B } = lsMinCostCell(T, p);
    const cur = Math.min(A, B);
    const v = T.pat[p];
    const nc = v === 1 ? Math.min(A + 1, B - 1) : Math.min(A - 1, B + 1);
    return { d: nc - cur, newCost: nc };
  };
  for (let s = 0; s < annealSteps; s++) {
    lsSteps++;
    const T = 0.9 * (1 - s / annealSteps) + 0.02;
    let y;
    let x;
    let tr = 0;
    do {
      y = (rnd() * H) | 0;
      x = (rnd() * W) | 0;
      tr++;
    } while (!free[y * W + x] && tr < 20);
    if (!free[y * W + x]) continue;
    const pos = y * W + x;
    const fr = flipDelta(rowT[y], x);
    const fc = flipDelta(colT[x], y);
    const d = fr.d + fc.d;
    if (d <= 0 || rnd() < Math.exp(-d / T)) {
      grid[pos] ^= 1;
      rowCost[y] = fr.newCost;
      colCost[x] = fc.newCost;
      total += d;
      rebuildRow(y);
      rebuildCol(x);
      if (total === 0) break;
    }
  }
  if (total === 0 || coordSweeps(40)) {
    return lsVerifyGrid(grid, W, H, rowClues, colClues) ? grid : null;
  }
  return null;
}

function solvePuzzle(W, H, rowClues, colClues) {
  // The caches are keyed by line id + pattern, which is only
  // unique within one puzzle's clues: clear them per instance so a
  // later puzzle can never reuse an earlier puzzle's line results.
  // Forbidden starts are per-instance too.
  lineCache.clear();
  fcCache.clear();
  forbidMap.clear();
  forbidVer = 0;
  const cells = W * H;
  // Global backstop: if earlier instances already burned most of
  // the counted budget, answer this one by propagation only so
  // the whole run still finishes with valid-format grids.
  if (work > 1500000 || nodes > 120000 || lsSteps > 1000000) {
    const g = new Int8Array(cells).fill(-1);
    propagate(g, W, H, rowClues, colClues, null);
    const out = new Int8Array(cells);
    for (let i = 0; i < cells; i++) out[i] = g[i] === 1 ? 1 : 0;
    return out;
  }
  const grid = new Int8Array(cells).fill(-1);
  const r0 = propagate(grid, W, H, rowClues, colClues, null);
  if (r0 === 1) return grid;
  // 1) Single-cell probing to a fixed point. Cheap on the small
  // tiers and decisive on the 40-side tier; on the 60-side tier it
  // forces almost nothing, so its work budget caps the cost.
  const pr = cellProbing(grid, W, H, rowClues, colClues, 15, work + 250000);
  if (pr === 1) return grid;
  if (pr === -1) {
    const g = new Int8Array(cells).fill(-1);
    propagate(g, W, H, rowClues, colClues, null);
    const out = new Int8Array(cells);
    for (let i = 0; i < cells; i++) out[i] = g[i] === 1 ? 1 : 0;
    return out;
  }
  let unknowns = 0;
  for (let i = 0; i < cells; i++) if (grid[i] === -1) unknowns++;
  // 2) Depth-first search, first attempt. The solved practice
  // instances need <=67 nodes, so 2,000 leaves a wide margin for
  // harder draws of the solvable tiers -- and when it solves the
  // instance (as on the 49x40 tier) the expensive phases below
  // never run at all.
  const solved1 = search(grid, W, H, rowClues, colClues, null, {
    work: work + 200000 + 120 * cells,
    nodes: nodes + 2000,
  });
  if (solved1 !== null) return solved1;
  // 3) Block probing, only when many cells are still unknown.
  // It tightens the big puzzles' lines (on the 61x66 practice
  // instance it drives 4,024 unknowns down to ~2,632) before
  // search, at a counted probe budget.
  if (unknowns > 200) {
    const br = blockProbing(grid, W, H, rowClues, colClues, 6, 20000, work + 300000);
    if (br === 1) return grid;
    unknowns = 0;
    for (let i = 0; i < cells; i++) if (grid[i] === -1) unknowns++;
  }
  // 4) Depth-first search, second attempt on the tightened grid.
  const solved2 = search(grid, W, H, rowClues, colClues, null, {
    work: work + 200000 + 120 * cells,
    nodes: nodes + 2000,
  });
  if (solved2 !== null) return solved2;
  // 5) Local-search finisher, only for the hard tiers: exact
  // coordinate descent plus simulated annealing over the cells
  // probing left unknown, with the probed cells held fixed.
  // It is the only route that has moved the 60-side tier at all
  // (practice i007: cost 1,194 -> 228 by descent, -> ~70 by a
  // long anneal), so it gets a counted step budget; a grid is
  // only used when it is verified to satisfy every clue.
  if (unknowns > 200) {
    const finished = localSearchFinish(grid, W, H, rowClues, colClues, 80000);
    if (finished !== null) return finished;
  }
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
