// Two-phase (Kociemba) Rubik's cube solver, written from scratch for
// rubiks-cube-solver-01-run-20261129. Original implementation: cubie model,
// coordinates, pruning tables and IDA* search are all derived and generated
// in this file at runtime; no lookup tables are shipped.
//
// I/O contract (kit): reads /input/i001..i010/cube.txt (54-letter facelet
// string, Kociemba order U R F D L B), writes /output/<id>/solution.txt
// (move tokens separated by whitespace). Env overrides MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR exist for local runs. Deterministic: all search is
// budgeted by fixed node counters, never by the wall clock.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const FACE_IDX = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };

// ---------------------------------------------------------------------------
// Cube model, derived from the facelet net geometry.
// ---------------------------------------------------------------------------

// Facelet index = face*9 + row*3 + col (row, col 0-based, as the face is
// seen from outside, U up for the side faces, F at the bottom of U's
// picture and at the top of D's).
//
// 3D coordinates (x right = R+, y up = U+, z out of F = F+):
//   U(r,c): (c-1, 1, r-1)   R(r,c): (1, 1-r, 1-c)  F(r,c): (c-1, 1-r, 1)
//   D(r,c): (c-1, -1, 1-r)  L(r,c): (-1, 1-r, c-1) B(r,c): (1-c, 1-r, -1)
// Face normals: U (0,1,0) R (1,0,0) F (0,0,1) D (0,-1,0) L (-1,0,0) B (0,0,-1)
function faceletCoord(face, r, c) {
  switch (face) {
    case 0: return [c - 1, 1, r - 1];
    case 1: return [1, 1 - r, 1 - c];
    case 2: return [c - 1, 1 - r, 1];
    case 3: return [c - 1, -1, 1 - r];
    case 4: return [-1, 1 - r, c - 1];
    default: return [1 - c, 1 - r, -1];
  }
}
const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];

// Clockwise quarter turn of a face, seen from outside that face, as a
// rotation of (x, y, z). Verified against the net geometry:
//   U: (x,y,z)->(-z,y,x)   D: (x,y,z)->(z,y,-x)   R: (x,y,z)->(x,z,-y)
//   L: (x,y,z)->(x,-z,y)   F: (x,y,z)->(y,-x,z)   B: (x,y,z)->(-y,x,z)
const ROT = [
  (p) => [-p[2], p[1], p[0]],
  (p) => [p[0], p[2], -p[1]],
  (p) => [p[1], -p[0], p[2]],
  (p) => [p[2], p[1], -p[0]],
  (p) => [p[0], -p[2], p[1]],
  (p) => [-p[1], p[0], p[2]],
];
// The layer a face turn moves: facelets whose position has this coordinate
// equal to +1 on the face's axis (axis 0=x,1=y,2=z).
const AXIS = [1, 0, 2, 1, 0, 2];

function faceletIndexAt(pos, normal) {
  for (let f = 0; f < 6; f++) {
    if (NORMALS[f][0] !== normal[0] || NORMALS[f][1] !== normal[1] || NORMALS[f][2] !== normal[2]) continue;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      const p = faceletCoord(f, r, c);
      if (p[0] === pos[0] && p[1] === pos[1] && p[2] === pos[2]) return f * 9 + r * 3 + c;
    }
  }
  return -1;
}

// Facelet permutation of one clockwise quarter turn of face `face`:
// perm[i] = index the facelet at i moves to.
function faceletPerm(face) {
  const rot = ROT[face];
  const axis = AXIS[face];
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const f = (i / 9) | 0, rem = i % 9, r = (rem / 3) | 0, c = rem % 3;
    const pos = faceletCoord(f, r, c);
    if (pos[axis] !== NORMALS[face][axis]) { perm[i] = i; continue; }
    const j = faceletIndexAt(rot(pos), rot(NORMALS[f]));
    if (j < 0) throw new Error('facelet permutation failed');
    perm[i] = j;
  }
  return perm;
}

// Corner/edge slots and the facelets that name them (Kociemba order).
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

const SOLVED_FACELETS = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

// A cube state: cp/co (8 corners), ep/eo (12 edges). Orientation
// convention: co[i] is the slot, inside CORNER_FACELET[i], where the
// corner's U/D colour sits; eo[i] is 0 when the edge's first colour (its
// U/D, or F/B for middle-slice edges) sits on its first facelet.
function identityState() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}

function stateFromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = identityState();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (stateToFacelets(c) !== s) return null;
  return c;
}

function stateToFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

// Apply move element m to state s (in place on fresh arrays): the cubie
// now at slot `to` is the one m says came from slot m.cp[to] / m.ep[to].
function applyMove(s, m) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    const from = m.cp[to];
    cp[to] = s.cp[from];
    co[to] = (s.co[from] + m.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = m.ep[to];
    ep[to] = s.ep[from];
    eo[to] = (s.eo[from] + m.eo[to]) % 2;
  }
  s.cp = cp; s.co = co; s.ep = ep; s.eo = eo;
  return s;
}

function cloneState(s) {
  return { cp: s.cp.slice(), co: s.co.slice(), ep: s.ep.slice(), eo: s.eo.slice() };
}

function isSolved(s) {
  for (let i = 0; i < 8; i++) if (s.cp[i] !== i || s.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (s.ep[i] !== i || s.eo[i] !== 0) return false;
  return true;
}

// The six quarter-turn move elements, derived from the facelet geometry:
// apply the facelet permutation to the solved string, parse back.
const BASIC = [];
for (let face = 0; face < 6; face++) {
  const perm = faceletPerm(face);
  const after = new Array(54);
  for (let i = 0; i < 54; i++) after[perm[i]] = SOLVED_FACELETS[i];
  const mv = stateFromFacelets(after.join(''));
  if (mv === null) throw new Error('basic move derivation failed for face ' + FACES[face]);
  BASIC.push(mv);
}

// All 18 moves: move m = face*3 + power (0 quarter, 1 half, 2 counter).
// MOVE[m] is the move element; MOVENAME[m] its token.
const MOVE = [];
const MOVENAME = [];
for (let face = 0; face < 6; face++) {
  let acc = identityState();
  for (let power = 0; power < 3; power++) {
    applyMove(acc, BASIC[face]);
    MOVE.push({ cp: acc.cp.slice(), co: acc.co.slice(), ep: acc.ep.slice(), eo: acc.eo.slice() });
    MOVENAME.push(FACES[face] + ['', '2', "'"][power]);
  }
}
// The ten G1 moves (phase 2): U U2 U' D D2 D' R2 L2 F2 B2.
const G1_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// ---------------------------------------------------------------------------
// Coordinates, move tables and pruning tables (all generated at runtime).
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function binom(n, k) {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

// Phase-1 coordinates of a state.
function twistOf(s) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + s.co[i];
  return t;
}
function flipOf(s) {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + s.eo[i];
  return f;
}
function sliceOf(s) {
  // Positions holding the four middle-slice edges (ep 8..11), as a
  // combination index 0..494 (0 = solved: slice edges at 8,9,10,11).
  const p = [];
  for (let pos = 0; pos < 12; pos++) if (s.ep[pos] >= 8) p.push(pos);
  let v = 0;
  for (let k = 0; k < 4; k++) v += binom(11 - p[3 - k], k + 1);
  return v;
}
// Phase-2 coordinates (valid inside G1).
function cornerPermOf(s) {
  let v = 0;
  for (let i = 0; i < 7; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 8; j++) if (s.cp[j] < s.cp[i]) smaller++;
    v += smaller * FACT[7 - i];
  }
  return v;
}
function edgePermOf(s) {
  let v = 0;
  for (let i = 0; i < 7; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 8; j++) if (s.ep[j] < s.ep[i]) smaller++;
    v += smaller * FACT[7 - i];
  }
  return v;
}
function slicePermOf(s) {
  let v = 0;
  for (let i = 0; i < 3; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 4; j++) if (s.ep[8 + j] < s.ep[8 + i]) smaller++;
    v += smaller * FACT[3 - i];
  }
  return v;
}

// Representative states (only the coordinate in question is non-solved).
function twistRep(t) {
  const s = identityState();
  let sum = 0;
  for (let i = 0; i < 7; i++) { s.co[i] = t % 3; sum += s.co[i]; t = (t / 3) | 0; }
  s.co[7] = (3 - (sum % 3)) % 3;
  return s;
}
function flipRep(f) {
  const s = identityState();
  let sum = 0;
  for (let i = 0; i < 11; i++) { s.eo[i] = f % 2; sum += s.eo[i]; f = (f / 2) | 0; }
  s.eo[11] = sum % 2;
  return s;
}
function sliceRep(v) {
  // Decode combination index -> the four positions, smallest first.
  const q = [];
  let rest = v;
  for (let k = 3; k >= 0; k--) {
    let n = k;
    while (binom(n + 1, k + 1) <= rest) n++;
    q.push(n);
    rest -= binom(n, k + 1);
  }
  q.reverse();
  const p = q.map((x) => 11 - x).sort((a, b) => a - b);
  const s = identityState();
  const restEdges = [];
  for (let e = 0; e < 8; e++) restEdges.push(e);
  let ri = 0;
  for (let pos = 0; pos < 12; pos++) {
    if (p.includes(pos)) s.ep[pos] = 8 + p.indexOf(pos);
    else s.ep[pos] = restEdges[ri++];
  }
  return s;
}
function permRep(v, n) {
  // Lehmer code -> permutation of 0..n-1.
  const pool = [];
  for (let i = 0; i < n; i++) pool.push(i);
  const out = [];
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const d = (v / f) | 0;
    v -= d * f;
    out.push(pool.splice(d, 1)[0]);
  }
  return out;
}
function cornerPermRep(v) {
  const s = identityState();
  s.cp = permRep(v, 8);
  return s;
}
function edgePermRep(v) {
  const s = identityState();
  s.ep = permRep(v, 8).concat([8, 9, 10, 11]);
  return s;
}
function slicePermRep(v) {
  const s = identityState();
  const p = permRep(v, 4);
  for (let i = 0; i < 4; i++) s.ep[8 + i] = 8 + p[i];
  return s;
}

// Build a move table: table[value * nMoves + m] = coordinate after move m.
function buildMoveTable(n, rep, coord, moves) {
  const table = new Uint16Array(n * moves.length);
  for (let v = 0; v < n; v++) {
    const s = rep(v);
    for (let mi = 0; mi < moves.length; mi++) {
      const t = cloneState(s);
      applyMove(t, MOVE[moves[mi]]);
      table[v * moves.length + mi] = coord(t);
    }
  }
  return table;
}

// BFS pruning table: distance to 0 under the move table.
function buildPruning(n, moveTable, nMoves) {
  const prun = new Int8Array(n).fill(-1);
  prun[0] = 0;
  let frontier = [0];
  let depth = 0;
  while (frontier.length > 0) {
    depth++;
    const next = [];
    for (const v of frontier) {
      const base = v * nMoves;
      for (let m = 0; m < nMoves; m++) {
        const w = moveTable[base + m];
        if (prun[w] < 0) { prun[w] = depth; next.push(w); }
      }
    }
    frontier = next;
  }
  return prun;
}

const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

let TABLES = null;
function initTables() {
  if (TABLES) return TABLES;
  const twistMove = buildMoveTable(2187, twistRep, twistOf, ALL18);
  const flipMove = buildMoveTable(2048, flipRep, flipOf, ALL18);
  const sliceMove = buildMoveTable(495, sliceRep, sliceOf, ALL18);
  const twistPrun = buildPruning(2187, twistMove, 18);
  const flipPrun = buildPruning(2048, flipMove, 18);
  const slicePrun = buildPruning(495, sliceMove, 18);
  // Phase-1 combined pruning tables: the separate maxima underestimate
  // badly for cubes whose minimal phase-1 depth is 10+, and proving a
  // shallow depth empty then costs tens of millions of nodes. The joint
  // (twist, slice) / (flip, slice) distances prune far harder.
  const twistSlicePrun = buildCombinedPruning(twistMove, sliceMove, 2187, 495, 18);
  const flipSlicePrun = buildCombinedPruning(flipMove, sliceMove, 2048, 495, 18);
  const cpMove = buildMoveTable(40320, cornerPermRep, cornerPermOf, G1_MOVES);
  const epMove = buildMoveTable(40320, edgePermRep, edgePermOf, G1_MOVES);
  const spMove = buildMoveTable(24, slicePermRep, slicePermOf, G1_MOVES);
  const cpPrun = buildPruning(40320, cpMove, 10);
  const epPrun = buildPruning(40320, epMove, 10);
  const spPrun = buildPruning(24, spMove, 10);
  // Phase-2 combined pruning tables: (corner perm, slice perm) and
  // (edge perm, slice perm). The separate maxima underestimate badly
  // (42M nodes for one phase-2 solve); the combined tables are exact
  // distances in the relaxed (perm, slice) graph and prune far harder.
  const cpSpPrun = buildCombinedPruning(cpMove, spMove, 40320, 24, 10);
  const epSpPrun = buildCombinedPruning(epMove, spMove, 40320, 24, 10);
  TABLES = { twistMove, flipMove, sliceMove, twistPrun, flipPrun, slicePrun, twistSlicePrun, flipSlicePrun, cpMove, epMove, spMove, cpPrun, epPrun, spPrun, cpSpPrun, epSpPrun };
  return TABLES;
}

// BFS distances over a combined coordinate (a, b): state index a*nB + b,
// transitions from move tables aMove (nA x nMoves) and bMove (nB x nMoves).
function buildCombinedPruning(aMove, bMove, nA, nB, nMoves) {
  const n = nA * nB;
  const prun = new Int8Array(n).fill(-1);
  prun[0] = 0;
  let frontier = [0];
  let depth = 0;
  while (frontier.length > 0) {
    depth++;
    const next = [];
    for (const idx of frontier) {
      const a = (idx / nB) | 0, b = idx % nB;
      const aBase = a * nMoves, bBase = b * nMoves;
      for (let m = 0; m < nMoves; m++) {
        const w = aMove[aBase + m] * nB + bMove[bBase + m];
        if (prun[w] < 0) { prun[w] = depth; next.push(w); }
      }
    }
    frontier = next;
  }
  return prun;
}

// ---------------------------------------------------------------------------
// Search: IDA* over the coordinates. Budgets are fixed node counts, so the
// same input always yields the same output.
// ---------------------------------------------------------------------------

const MAX_P1_SOLS_PER_DEPTH = 1000;
const MAX_D1 = 12;
const FLOOR_NODES_PER_CUBE = 50000000;
const PHASE2_ATTEMPT_CAP = 1000000;
const IMPROVE_DEPTH_SPAN = 4;
// One 60 s wall covers the whole 10-cube set, so the improvement work
// shares one global node budget (about 18 s of work on this machine);
// floors run first, each with its own cap, so every cube always gets a
// valid answer even if the improvement budget runs out.
const GLOBAL_IMPROVE_NODES = 240000000;

function faceOf(m) { return (m / 3) | 0; }

// --- Phase 2: minimal G1 solution for (cp, ep, sp), depth in [dMin, dMax].
// Returns an array of move numbers (0..17) or null.
function searchPhase2(cp0, ep0, sp0, dMin, dMax, budget) {
  const T = TABLES;
  const path = new Array(20);
  function dfs(cp, ep, sp, depth, lastFace) {
    if (budget.nodes >= budget.max) { budget.aborted = true; return false; }
    budget.nodes++;
    const h = Math.max(T.cpPrun[cp], T.epPrun[ep], T.spPrun[sp], T.cpSpPrun[cp * 24 + sp], T.epSpPrun[ep * 24 + sp]);
    if (h > depth) return false;
    if (depth === 0) return cp === 0 && ep === 0 && sp === 0;
    for (let mi = 0; mi < 10; mi++) {
      const m = G1_MOVES[mi];
      if (faceOf(m) === lastFace) continue;
      path[20 - depth] = m;
      if (dfs(T.cpMove[cp * 10 + mi], T.epMove[ep * 10 + mi], T.spMove[sp * 10 + mi], depth - 1, faceOf(m))) return true;
      if (budget.aborted) return false;
    }
    return false;
  }
  for (let d = dMin; d <= dMax; d++) {
    if (budget.aborted) return null;
    if (dfs(cp0, ep0, sp0, d, -1)) return path.slice(20 - d, 20);
  }
  return null;
}

// --- Phase 1: enumerate up to `limit` solutions of exactly `depth` moves
// that reach G1 (twist = flip = slice = 0). Solutions are appended to `out`.
function enumeratePhase1(t0, f0, s0, depth, limit, out, budget) {
  const T = TABLES;
  const path = new Array(20);
  function dfs(t, f, s, remaining, lastFace) {
    if (out.length >= limit) return;
    if (budget.nodes >= budget.max) { budget.aborted = true; return; }
    budget.nodes++;
    const h = Math.max(T.twistPrun[t], T.flipPrun[f], T.slicePrun[s], T.twistSlicePrun[t * 495 + s], T.flipSlicePrun[f * 495 + s]);
    if (h > remaining) return;
    if (remaining === 0) {
      if (t === 0 && f === 0 && s === 0) out.push(path.slice(20 - depth, 20));
      return;
    }
    for (let m = 0; m < 18; m++) {
      if (faceOf(m) === lastFace) continue;
      path[20 - remaining] = m;
      dfs(T.twistMove[t * 18 + m], T.flipMove[f * 18 + m], T.sliceMove[s * 18 + m], remaining - 1, faceOf(m));
      if (out.length >= limit || budget.aborted) return;
    }
  }
  dfs(t0, f0, s0, depth, -1);
}

// Floor pass: the first phase-1 solution at the shallowest depth that has
// one, with its minimal phase-2 completion. Near-guaranteed to return a
// valid answer. Returns { moves, floorD1 } or null.
function solveFloor(start, par, budget) {
  const T = TABLES;
  const t0 = twistOf(start), f0 = flipOf(start), s0 = sliceOf(start);
  const h1 = Math.max(T.twistPrun[t0], T.flipPrun[f0], T.slicePrun[s0], T.twistSlicePrun[t0 * 495 + s0], T.flipSlicePrun[f0 * 495 + s0]);
  for (let d1 = h1; d1 <= MAX_D1; d1++) {
    const sols = [];
    enumeratePhase1(t0, f0, s0, d1, 8, sols, budget);
    if (budget.aborted) return null;
    for (const p1 of sols) {
      if (budget.aborted) return null;
      const g1 = cloneState(start);
      for (const m of p1) applyMove(g1, MOVE[m]);
      const b2 = { nodes: 0, max: budget.max - budget.nodes, aborted: false };
      const p2 = searchPhase2(cornerPermOf(g1), edgePermOf(g1), slicePermOf(g1), 0, 18, b2);
      budget.nodes += b2.nodes;
      if (p2 !== null) return { moves: p1.concat(p2), floorD1: d1 };
    }
  }
  return null;
}

// Improvement pass: more phase-1 solutions at depths floorD1..floorD1+span,
// deduplicated by their G1 state, tried in order of phase-2 lower bound,
// each phase-2 attempt node-capped. Returns the best move list.
function improveSolve(start, par, best, floorD1, budget) {
  const T = TABLES;
  let bestLen = best.length;
  const t0 = twistOf(start), f0 = flipOf(start), s0 = sliceOf(start);
  for (let d1 = floorD1; d1 <= Math.min(MAX_D1, floorD1 + IMPROVE_DEPTH_SPAN) && d1 < bestLen && !budget.aborted; d1++) {
    if (bestLen <= par) break;
    const sols = [];
    enumeratePhase1(t0, f0, s0, d1, MAX_P1_SOLS_PER_DEPTH, sols, budget);
    const seen = new Map();
    for (const p1 of sols) {
      const g1 = cloneState(start);
      for (const m of p1) applyMove(g1, MOVE[m]);
      const cp = cornerPermOf(g1), ep = edgePermOf(g1), sp = slicePermOf(g1);
      const key = (cp * 40320 + ep) * 24 + sp;
      if (seen.has(key)) continue;
      const h2 = Math.max(T.cpPrun[cp], T.epPrun[ep], T.spPrun[sp], T.cpSpPrun[cp * 24 + sp], T.epSpPrun[ep * 24 + sp]);
      seen.set(key, { p1, cp, ep, sp, h2 });
    }
    const cands = [...seen.values()].sort((a, b) => a.h2 - b.h2);
    for (const c of cands) {
      if (budget.aborted || bestLen <= par) break;
      const maxD2 = bestLen - d1 - 1;
      if (c.h2 > maxD2) continue;
      const cap = Math.min(PHASE2_ATTEMPT_CAP, budget.max - budget.nodes);
      if (cap <= 0) { budget.aborted = true; break; }
      const b2 = { nodes: 0, max: cap, aborted: false };
      const p2 = searchPhase2(c.cp, c.ep, c.sp, c.h2, maxD2, b2);
      budget.nodes += b2.nodes;
      if (p2 !== null) {
        const total = c.p1.concat(p2);
        if (total.length < bestLen) { best = total; bestLen = total.length; }
      }
    }
  }
  return best;
}

// Solve one cube (floor + improvement in one budget). Kept for testing.
function solveCube(start, par) {
  const budget = { nodes: 0, max: FLOOR_NODES_PER_CUBE, aborted: false };
  const floor = solveFloor(start, par, budget);
  if (floor === null) return null;
  return improveSolve(start, par, floor.moves, floor.floorD1, budget);
}

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------

function main() {
  initTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const cubes = ids.map((id) => {
    const cube = stateFromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    return { id, cube };
  });

  // Pass 1 — floors first: every cube gets a valid answer before any
  // improvement work starts, so a tight wall can never leave a cube blank.
  const best = new Map();
  for (const { id, cube } of cubes) {
    const budget = { nodes: 0, max: FLOOR_NODES_PER_CUBE, aborted: false };
    const floor = solveFloor(cube, 15, budget);
    const moves = floor !== null ? floor.moves : [];
    best.set(id, { moves, floorD1: floor !== null ? floor.floorD1 : -1 });
    writeSolution(O, id, cube, moves);
    console.log(`${id}: floor ${moves.length} moves${floor === null ? ' (FLOOR FAILED — empty answer)' : ''}`);
  }

  // Pass 2 — improvements on one shared global node budget, fair-shared
  // over the cubes still to improve.
  let globalSpent = 0;
  const remaining = cubes.filter(({ id }) => best.get(id).floorD1 >= 0);
  for (let k = 0; k < remaining.length; k++) {
    const { id, cube } = remaining[k];
    const cur = best.get(id);
    if (cur.moves.length <= 15) continue; // already at max points
    const share = Math.max(0, Math.floor((GLOBAL_IMPROVE_NODES - globalSpent) / (remaining.length - k)));
    if (share <= 0) break;
    const budget = { nodes: 0, max: share, aborted: false };
    const improved = improveSolve(cube, 15, cur.moves, cur.floorD1, budget);
    globalSpent += budget.nodes;
    if (improved.length < cur.moves.length) {
      best.set(id, { moves: improved, floorD1: cur.floorD1 });
      writeSolution(O, id, cube, improved);
    }
    console.log(`${id}: improved to ${best.get(id).moves.length} moves (improve nodes ${budget.nodes})`);
  }

  let totalMoves = 0;
  for (const { id } of cubes) totalMoves += best.get(id).moves.length;
  console.log(`total moves: ${totalMoves} over ${cubes.length} cubes (global improve nodes ${globalSpent})`);
}

function writeSolution(O, id, cube, moves) {
  const check = cloneState(cube);
  for (const m of moves) applyMove(check, MOVE[m]);
  if (moves.length > 0 && !isSolved(check)) throw new Error(`solution for ${id} does not solve the cube`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map((m) => MOVENAME[m]).join(' ') + '\n');
}

export { stateFromFacelets, stateToFacelets, applyMove, cloneState, isSolved, MOVE, MOVENAME, BASIC, initTables, solveCube, twistOf, flipOf, sliceOf, cornerPermOf, edgePermOf, slicePermOf, enumeratePhase1, searchPhase2 };

if (process.argv[1] && process.argv[1].endsWith('main.ts')) main();
