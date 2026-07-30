#!/usr/bin/env python3
"""One-file reproduction of matrix-challenges Challenges 1, 2, and 3.

Pipeline
--------
original CNF -> construct/search 621 semantic factor bits -> reconstruct all
25,920 Tseitin variables by unit propagation -> verify every original clause
-> write a complete DIMACS .model and a readable .terms.json certificate.

Challenge 1
  A two-phase stochastic walk searches the 23 triples (A_t,B_t,C_t) of
  9-bit factors.  Direct moves repair a selected tensor defect; gain moves
  may first activate a rank-one term and are scored by break-minus-make.

Challenge 2
  Although the benchmark describes these ten formulas as expected UNSAT,
  every one is SAT.  We generate eight exact schemes of the Challenge-1
  formula MM-23-2-2-2-2-A.cnf, apply explicit matrix-multiplication tensor
  automorphisms (GL(3,2)^3, plus one cyclic factor rotation), then find a
  perfect matching that permutes the 23 summands into the target slots.
  The resulting assignments satisfy all ten original Challenge-2 CNFs.

Challenge 3
  Starting from a freshly searched MM-23-2-2-2-3-4 scheme, a locked repair
  and the exact GF(2) identity

      92⊗89 + 438⊗24 = 92⊗65 + 490⊗24

  produce a scheme whose constrained first summand has no type-3 monomial.

Dependencies:  python -m pip install numpy==2.3.5 numba==0.65.1
Run all:      python mm23_all_reproduce.py /path/to/matrix-challenges -o models
Run one set:  python mm23_all_reproduce.py /path/to/matrix-challenges --only 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

try:
    import numpy as np
    from numba import njit
except ImportError as e:
    raise SystemExit(
        "install dependencies: python -m pip install numpy==2.3.5 numba==0.65.1"
    ) from e

R, D, NF, NQ = 23, 9, 621, 729
SOURCE = "MM-23-2-2-2-3-4.cnf"
CH3 = "MM-23-no-type3.cnf"

# filename -> (seed, random free-bit density denominator)
PRESET = {
    "MM-23-2-2-2-2-3.cnf": (3, 8),
    "MM-23-2-2-2-2-A.cnf": (2, 8),
    "MM-23-2-2-2-2-B.cnf": (14, 8),
    "MM-23-2-2-2-2-C.cnf": (4, 8),
    "MM-23-2-2-2-2-D.cnf": (0, 8),
    "MM-23-2-2-2-2-M.cnf": (37, 8),
    SOURCE: (3, 8),
    "MM-23-2-2-2-4-A.cnf": (20, 10),
    "MM-23-2-2-2-4-B.cnf": (6, 8),
    "MM-23-4-4-4-4-1.cnf": (0, 8),
}

# Locked homotopy target: term -> (A-mask,B-mask,C-mask).
LOCKED_TERMS = {2: (64, 4, 511), 5: (92, 89, 2), 10: (438, 24, 2)}

# Every Challenge-2 target is constructed from a freshly searched exact
# solution of this single Challenge-1 CNF.  A case is
#     target filename -> (source-search seed, outer automorphism, P, Q, R)
# where P,Q,R are indices in the deterministic enumeration of GL(3,2).
CH2_SOURCE = "MM-23-2-2-2-2-A.cnf"
CH2_CASES = {
    "MM-23-2-2-3-A.cnf": (128, 0, 117, 117, 155),
    "MM-23-2-2-3-B.cnf": (145, 1, 167, 158, 119),
    "MM-23-2-4-A.cnf":   (87,  0, 118, 155, 54),
    "MM-23-2-4-B.cnf":   (15,  0, 71,  31,  155),
    "MM-23-3-3-A.cnf":   (49,  0, 71,  143, 154),
    "MM-23-3-3-B.cnf":   (8,   0, 156, 67,  163),
    "MM-23-3-3-M.cnf":   (15,  0, 81,  106, 53),
    "MM-23-3-3-N.cnf":   (106, 0, 163, 119, 131),
    "MM-23-5-A.cnf":     (20,  0, 79,  139, 161),
    "MM-23-5-B.cnf":     (15,  0, 141, 31,  143),
}


# ---------- DIMACS ----------

def read_cnf(path: Path):
    nvars = nclauses = None
    clauses, pending = [], []
    with path.open("r", encoding="ascii") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line[0] in "c%":
                continue
            if line.startswith("p"):
                fields = line.split()
                if len(fields) != 4 or fields[1] != "cnf":
                    raise ValueError(f"{path}:{line_no}: bad header")
                nvars, nclauses = int(fields[2]), int(fields[3])
                continue
            if nvars is None:
                raise ValueError(f"{path}:{line_no}: clause before header")
            for token in line.split():
                lit = int(token)
                if lit:
                    if abs(lit) > nvars:
                        raise ValueError(f"{path}:{line_no}: variable out of range")
                    pending.append(lit)
                else:
                    if not pending:
                        raise ValueError(f"{path}:{line_no}: empty clause")
                    clauses.append(tuple(pending)); pending.clear()
    if nvars is None or pending or len(clauses) != nclauses:
        raise ValueError(f"{path}: malformed DIMACS")
    return nvars, clauses


def semantic_units(clauses):
    forced = np.zeros(NF, np.uint8)
    frozen = np.zeros(NF, np.uint8)
    for c in clauses:
        if len(c) == 1 and abs(c[0]) <= NF:
            i, value = abs(c[0]) - 1, int(c[0] > 0)
            if frozen[i] and forced[i] != value:
                raise ValueError(f"contradictory units on variable {i+1}")
            forced[i], frozen[i] = value, 1
    return forced, frozen


def check_ch1_shape(path, clauses):
    bad = [c for c in clauses if all(abs(x) <= NF for x in c) and len(c) != 1]
    if bad:
        raise ValueError(f"{path}: {len(bad)} unexpected semantic non-unit clauses")


# ---------- Deterministic semantic walk ----------

@njit(cache=True)
def new_rng(seed):
    return np.array([np.uint64(seed + 1) * np.uint64(0x9E3779B97F4A7C15)],
                    dtype=np.uint64)

@njit(cache=True)
def rng_next(s):
    x = s[0]
    x ^= (x << np.uint64(13)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x ^= x >> np.uint64(7)
    x ^= (x << np.uint64(17)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s[0] = x
    return x

@njit(cache=True)
def rand_int(s, n):
    return int(rng_next(s) % np.uint64(n))

@njit(cache=True)
def rand_float(s):
    return float(rng_next(s) >> np.uint64(11)) / 9007199254740992.0

@njit(cache=True)
def random_state(forced, frozen, seed, den):
    x, rng = np.zeros((R, 3, D), np.uint8), new_rng(seed)
    for t in range(R):
        for ax in range(3):
            for i in range(D):
                k = t * 27 + ax * 9 + i
                x[t, ax, i] = forced[k] if frozen[k] else int(rand_int(rng, den) == 0)
    return x, rng

@njit(cache=True)
def residual(x):
    r = np.zeros(NQ, np.uint8)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                a, b, c = 3*i+j, 3*j+k, 3*k+i
                r[(a*9+b)*9+c] = 1
    for t in range(R):
        for a in range(D):
            if x[t, 0, a]:
                for b in range(D):
                    if x[t, 1, b]:
                        base = (a*9+b)*9
                        for c in range(D):
                            if x[t, 2, c]: r[base+c] ^= 1
    return r

@njit(cache=True)
def unsat_set(r):
    uns = np.empty(NQ, np.int16)
    pos = np.full(NQ, -1, np.int16)
    n = 0
    for q in range(NQ):
        if r[q]: uns[n], pos[q], n = q, n, n + 1
    return uns, pos, n

@njit(cache=True)
def toggle(r, uns, pos, n, q):
    if r[q]:
        i = pos[q]; n -= 1; last = uns[n]
        uns[i], pos[last], pos[q], r[q] = last, i, -1, 0
    else:
        uns[n], pos[q], r[q], n = q, n, 1, n + 1
    return n

@njit(cache=True)
def eval_flip(x, r, t, ax, i):
    br = mk = 0
    if ax == 0:
        for b in range(D):
            if x[t, 1, b]:
                base = (i*9+b)*9
                for c in range(D):
                    if x[t, 2, c]:
                        if r[base+c]: mk += 1
                        else: br += 1
    elif ax == 1:
        for a in range(D):
            if x[t, 0, a]:
                base = (a*9+i)*9
                for c in range(D):
                    if x[t, 2, c]:
                        if r[base+c]: mk += 1
                        else: br += 1
    else:
        for a in range(D):
            if x[t, 0, a]:
                for b in range(D):
                    if x[t, 1, b]:
                        q = (a*9+b)*9+i
                        if r[q]: mk += 1
                        else: br += 1
    return br, mk

@njit(cache=True)
def apply_flip(x, r, uns, pos, n, t, ax, i):
    if ax == 0:
        for b in range(D):
            if x[t, 1, b]:
                base = (i*9+b)*9
                for c in range(D):
                    if x[t, 2, c]: n = toggle(r, uns, pos, n, base+c)
    elif ax == 1:
        for a in range(D):
            if x[t, 0, a]:
                base = (a*9+i)*9
                for c in range(D):
                    if x[t, 2, c]: n = toggle(r, uns, pos, n, base+c)
    else:
        for a in range(D):
            if x[t, 0, a]:
                for b in range(D):
                    if x[t, 1, b]: n = toggle(r, uns, pos, n, (a*9+b)*9+i)
    x[t, ax, i] ^= 1
    return n

@njit(cache=True)
def walk(x, frozen, rng, break_steps, gain_steps):
    r = residual(x); uns, pos, n = unsat_set(r)
    best, best_x, best_step = n, x.copy(), 0
    ct = np.empty(69, np.int16); ca = np.empty(69, np.int8)
    ci = np.empty(69, np.int8); cb = np.empty(69, np.int16)
    cg = np.empty(69, np.int16)

    for step in range(break_steps + gain_steps):
        if step == break_steps:                 # restart phase 2 from phase-1 best
            x = best_x.copy(); r = residual(x); uns, pos, n = unsat_set(r)
        if n == 0: return x, 0, step, best_step

        q = int(uns[rand_int(rng, n)])
        a, rem = q // 81, q % 81
        b, c, gain = rem // 9, rem % 9, step >= break_steps
        count = 0

        for t in range(R):
            idx = t*27 + a
            direct = x[t, 1, b] and x[t, 2, c]
            if not frozen[idx] and (gain or direct):
                br, mk = eval_flip(x, r, t, 0, a)
                ct[count], ca[count], ci[count] = t, 0, a
                cb[count], cg[count], count = br, br-mk, count+1

            idx = t*27 + 9 + b
            direct = x[t, 0, a] and x[t, 2, c]
            if not frozen[idx] and (gain or direct):
                br, mk = eval_flip(x, r, t, 1, b)
                ct[count], ca[count], ci[count] = t, 1, b
                cb[count], cg[count], count = br, br-mk, count+1

            idx = t*27 + 18 + c
            direct = x[t, 0, a] and x[t, 1, b]
            if not frozen[idx] and (gain or direct):
                br, mk = eval_flip(x, r, t, 2, c)
                ct[count], ca[count], ci[count] = t, 2, c
                cb[count], cg[count], count = br, br-mk, count+1

        if count == 0: continue
        minimum = 32767
        for j in range(count):
            score = cg[j] if gain else cb[j]
            if score < minimum: minimum = score

        total = 0.0
        for j in range(count):
            d = (cg[j] if gain else cb[j]) - minimum
            if d < 40: total += np.exp(-1.5*d)
        z, acc, chosen = rand_float(rng)*total, 0.0, count-1
        for j in range(count):
            d = (cg[j] if gain else cb[j]) - minimum
            if d < 40: acc += np.exp(-1.5*d)
            if z <= acc: chosen = j; break

        n = apply_flip(x, r, uns, pos, n, int(ct[chosen]),
                       int(ca[chosen]), int(ci[chosen]))
        if n < best: best, best_x, best_step = n, x.copy(), step+1

    return best_x, best, break_steps + gain_steps, best_step

@njit(cache=True)
def search_random(forced, frozen, seed, den, break_steps=400_000,
                  gain_steps=600_000):
    x, rng = random_state(forced, frozen, seed, den)
    return walk(x, frozen, rng, break_steps, gain_steps)

@njit(cache=True)
def search_from(x, frozen, seed, break_steps, gain_steps):
    return walk(x.copy(), frozen, new_rng(seed), break_steps, gain_steps)


# ---------- Semantic construction ----------

def set_term(x, t, masks):
    for ax, mask in enumerate(masks):
        for i in range(D): x[t, ax, i] = (mask >> i) & 1


def get_term(x, t):
    return tuple(sum(int(x[t, ax, i]) << i for i in range(D)) for ax in range(3))


def residual_weight(x):
    return int(residual(x).sum())


def units_hold(x, clauses):
    flat = x.reshape(-1)
    return all(int(flat[abs(c[0])-1]) == int(c[0] > 0)
               for c in clauses if len(c) == 1 and abs(c[0]) <= NF)


def solve_ch1(path):
    nvars, clauses = read_cnf(path)
    check_ch1_shape(path, clauses)
    if path.name not in PRESET:
        raise ValueError(f"no deterministic preset for {path.name}")
    seed, den = PRESET[path.name]
    forced, frozen = semantic_units(clauses)
    start = time.perf_counter()
    x, remaining, steps, best_step = search_random(forced, frozen, seed, den)
    elapsed = time.perf_counter() - start
    print(f"  search seed={seed} density=1/{den}: residual={remaining}, "
          f"iterations={steps:,}, {elapsed:.3f}s")
    if remaining or residual_weight(x) or not units_hold(x, clauses):
        raise RuntimeError(f"semantic reproduction failed for {path.name}")
    return (nvars, clauses), x


def type3_count(x, t=0):
    count = 0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                count += int(x[t, 0, 3*i+j] and x[t, 1, 3*j+k]
                             and x[t, 2, 3*k+i])
    return count


def construct_ch3(source_x, source_clauses):
    _, frozen = semantic_units(source_clauses)
    x = source_x.copy()
    for t, masks in LOCKED_TERMS.items():
        set_term(x, t, masks)
        frozen[t*27:(t+1)*27] = 1
    if not units_hold(x, source_clauses):
        raise RuntimeError("locked terms conflict with source units")

    print(f"  locked repair starts at residual {residual_weight(x)}")
    start = time.perf_counter()
    x, remaining, steps, _ = search_from(x, frozen, 14, 400_000, 2_600_000)
    elapsed = time.perf_counter() - start
    print(f"  repair seed=14: residual={remaining}, iterations={steps:,}, "
          f"{elapsed:.3f}s")
    if remaining or residual_weight(x) or not units_hold(x, source_clauses):
        raise RuntimeError("Challenge-3 locked repair failed")
    if any(get_term(x, t) != masks for t, masks in LOCKED_TERMS.items()):
        raise RuntimeError("a locked term changed")

    # 89=65 xor 24 and 490=92 xor 438, so this preserves the tensor.
    set_term(x, 5, (92, 65, 2)); set_term(x, 10, (490, 24, 2))
    old = x.copy()
    x[0], x[2], x[10] = old[10], old[0], old[2]
    if residual_weight(x) or type3_count(x, 0):
        raise RuntimeError("Challenge-3 identity/permutation verification failed")
    return x


# ---------- Challenge 2: exact tensor automorphisms ----------

def gf2_rank3(a):
    """Rank of a 3x3 matrix over GF(2)."""
    x = a.copy().astype(np.uint8)
    rank = 0
    for col in range(3):
        pivot = next((row for row in range(rank, 3) if x[row, col]), None)
        if pivot is None:
            continue
        x[[rank, pivot]] = x[[pivot, rank]]
        for row in range(3):
            if row != rank and x[row, col]:
                x[row] ^= x[rank]
        rank += 1
    return rank


def gf2_inverse3(a):
    """Inverse of an invertible 3x3 matrix over GF(2)."""
    x = np.concatenate((a.copy().astype(np.uint8), np.eye(3, dtype=np.uint8)), axis=1)
    for col in range(3):
        pivot = next(row for row in range(col, 3) if x[row, col])
        x[[col, pivot]] = x[[pivot, col]]
        for row in range(3):
            if row != col and x[row, col]:
                x[row] ^= x[col]
    return x[:, 3:]


def enumerate_gl3():
    """The 168 elements of GL(3,2), in a stable bit-pattern order."""
    matrices = []
    for bits in range(1 << 9):
        a = np.array([(bits >> i) & 1 for i in range(9)], dtype=np.uint8).reshape(3, 3)
        if gf2_rank3(a) == 3:
            matrices.append(a)
    gl = np.asarray(matrices, dtype=np.uint8)
    inv = np.asarray([gf2_inverse3(a) for a in gl], dtype=np.uint8)
    if len(gl) != 168:
        raise RuntimeError(f"expected |GL(3,2)|=168, got {len(gl)}")
    return gl, inv


def outer_automorphism(m, number):
    """Outer tensor automorphism used by the certificates.

    number 0 is the identity.  Number 1 is cyclic trace invariance:
    (A,B,C) -> (B,C,A).  Here m has shape (23,3,3,3).
    """
    if number == 0:
        return m.copy()
    if number == 1:
        return m[:, [1, 2, 0]].copy()
    raise ValueError(f"unsupported outer automorphism {number}")


def apply_isotropy(m, p, q, r, gl, inv):
    """Apply the GL(3,2)^3 action preserving trace(A B C).

      A -> P^T A Q^{-T}
      B -> Q^T B R^{-T}
      C -> R^T C P^{-T}
    """
    out = np.empty_like(m)
    for term in range(R):
        out[term, 0] = (gl[p].T @ m[term, 0] @ inv[q].T) & 1
        out[term, 1] = (gl[q].T @ m[term, 1] @ inv[r].T) & 1
        out[term, 2] = (gl[r].T @ m[term, 2] @ inv[p].T) & 1
    return out


def perfect_term_order(transformed, forced, frozen):
    """Match transformed source terms to all 23 constrained target slots."""
    adjacency = []
    for target in range(R):
        allowed = []
        mask = frozen[target]
        wanted = forced[target]
        for source in range(R):
            if np.all(transformed[source][mask != 0] == wanted[mask != 0]):
                allowed.append(source)
        if not allowed:
            raise RuntimeError(f"target term {target} has no compatible source term")
        adjacency.append(allowed)

    # Standard deterministic augmenting-path matching, processing tight slots first.
    source_to_target = [-1] * R

    def augment(target, seen):
        for source in adjacency[target]:
            if seen[source]:
                continue
            seen[source] = True
            previous = source_to_target[source]
            if previous < 0 or augment(previous, seen):
                source_to_target[source] = target
                return True
        return False

    for target in sorted(range(R), key=lambda t: (len(adjacency[t]), t)):
        if not augment(target, [False] * R):
            raise RuntimeError("no perfect matching between transformed terms and target slots")

    target_to_source = [-1] * R
    for source, target in enumerate(source_to_target):
        target_to_source[target] = source
    if any(source < 0 for source in target_to_source):
        raise RuntimeError("incomplete term matching")
    return target_to_source


def construct_ch2(source_x, target_clauses, outer, p, q, r, gl, inv):
    """Construct and verify one Challenge-2 semantic assignment."""
    m = source_x.reshape(R, 3, 3, 3).copy()
    m = outer_automorphism(m, outer)
    m = apply_isotropy(m, p, q, r, gl, inv)

    forced, frozen = semantic_units(target_clauses)
    forced = forced.reshape(R, 3, 3, 3)
    frozen = frozen.reshape(R, 3, 3, 3)
    permutation = perfect_term_order(m, forced, frozen)
    x = m[permutation].reshape(R, 3, D).copy()

    if residual_weight(x) != 0:
        raise RuntimeError("Challenge-2 tensor automorphism did not preserve the tensor")
    if not units_hold(x, target_clauses):
        raise RuntimeError("Challenge-2 term matching failed a forced semantic unit")
    return x, permutation


# ---------- Auxiliary variables, full verification, output ----------

def complete_model(nvars, clauses, x):
    values = [0] * (nvars + 1)       # -1=false, 0=unknown, +1=true
    for var, bit in enumerate(x.reshape(-1), 1): values[var] = 1 if bit else -1

    while True:
        changed = 0
        for number, clause in enumerate(clauses, 1):
            sat, unknown, last = False, 0, 0
            for lit in clause:
                value = values[abs(lit)]
                if value == 0: unknown, last = unknown+1, lit
                elif value == (1 if lit > 0 else -1): sat = True; break
            if sat: continue
            if unknown == 0:
                raise RuntimeError(f"semantic state contradicts clause {number}")
            if unknown == 1:
                var, required = abs(last), (1 if last > 0 else -1)
                if values[var] not in (0, required):
                    raise RuntimeError(f"propagation conflict on variable {var}")
                if values[var] == 0: values[var], changed = required, changed+1
        if not changed: break

    missing = sum(v == 0 for v in values[1:])
    if missing: raise RuntimeError(f"unit propagation left {missing} variables unknown")
    for number, clause in enumerate(clauses, 1):
        if not any(values[abs(lit)] == (1 if lit > 0 else -1) for lit in clause):
            raise RuntimeError(f"completed model fails clause {number}")
    return values


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def independent_verify_model(cnf_path, model_path):
    """Second parser/evaluator, separate from read_cnf and complete_model."""
    assignment = {}
    for raw in model_path.read_text(encoding="ascii").splitlines():
        line = raw.strip()
        if not line or line[0] in "cs":
            continue
        tokens = line.split()
        if tokens[0] == "v":
            tokens = tokens[1:]
        for token in tokens:
            lit = int(token)
            if lit == 0:
                continue
            var, value = abs(lit), lit > 0
            if var in assignment and assignment[var] != value:
                raise RuntimeError(f"model gives conflicting values for variable {var}")
            assignment[var] = value

    nvars = expected = None
    pending = []
    clauses = 0
    with cnf_path.open("r", encoding="ascii") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line[0] in "c%":
                continue
            if line.startswith("p"):
                fields = line.split()
                if len(fields) != 4 or fields[1] != "cnf":
                    raise RuntimeError(f"{cnf_path}:{line_no}: bad DIMACS header")
                nvars, expected = int(fields[2]), int(fields[3])
                continue
            for token in line.split():
                lit = int(token)
                if lit:
                    pending.append(lit)
                else:
                    clauses += 1
                    if not any(assignment.get(abs(x)) == (x > 0) for x in pending):
                        raise RuntimeError(f"written model fails clause {clauses}")
                    pending.clear()

    if nvars is None or expected is None or pending or clauses != expected:
        raise RuntimeError(f"independent DIMACS parse failed for {cnf_path}")
    if set(assignment) != set(range(1, nvars + 1)):
        raise RuntimeError("written model does not assign every DIMACS variable exactly once")
    return nvars, clauses


def write_outputs(path, cnf, x, out, challenge, metadata=None):
    nvars, clauses = cnf
    print("  reconstructing auxiliaries and checking every clause")
    values = complete_model(nvars, clauses, x)
    model = out / f"{path.stem}.model"
    terms = out / f"{path.stem}.terms.json"

    literals = [str(i if values[i] == 1 else -i) for i in range(1, nvars + 1)]
    with model.open("w", encoding="ascii", newline="\n") as f:
        f.write("s SATISFIABLE\n")
        for i in range(0, len(literals), 20):
            f.write("v " + " ".join(literals[i:i + 20]) + " 0\n")

    data = [{"term": t, "A": get_term(x, t)[0],
             "B": get_term(x, t)[1], "C": get_term(x, t)[2]}
            for t in range(R)]
    with terms.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")

    _, independently_checked = independent_verify_model(path, model)
    print(f"  independently verified {independently_checked:,} clauses")
    print(f"  wrote {model}\n  wrote {terms}")

    record = {
        "challenge": challenge,
        "cnf": path.name,
        "variables": nvars,
        "clauses": len(clauses),
        "semantic_ones": int(x.sum()),
        "tensor_residual": residual_weight(x),
        "model": model.name,
        "terms": terms.name,
        "cnf_sha256": sha256_file(path),
        "model_sha256": sha256_file(model),
        "terms_sha256": sha256_file(terms),
    }
    if metadata:
        record.update(metadata)
    return record


# ---------- CLI ----------

def locate_repository(path):
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        if path.parent.name not in {"challenge1", "challenge2", "challenge3"}:
            raise ValueError("a single CNF must live in challenge1/, challenge2/, or challenge3/")
        return path.parent.parent, path
    if all((path / name).is_dir() for name in ("challenge1", "challenge2", "challenge3")):
        return path, None
    if path.name in {"challenge1", "challenge2", "challenge3"}:
        return path.parent, None
    raise ValueError("expected the matrix-challenges root, a challenge directory, or one CNF")


def selected_challenges(input_path, single_file, only):
    if single_file is not None:
        return {int(single_file.parent.name[-1])}
    if input_path.is_dir() and input_path.name.startswith("challenge"):
        return {int(input_path.name[-1])}
    if only == "all":
        return {1, 2, 3}
    selected = {int(part) for part in only.split(",") if part}
    if not selected or not selected <= {1, 2, 3}:
        raise ValueError("--only must be all or a comma-separated subset of 1,2,3")
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path,
                    help="matrix-challenges root, challenge directory, or one CNF")
    ap.add_argument("-o", "--output", type=Path, default=Path("models"))
    ap.add_argument("--only", default="all",
                    help="for a repository root: all (default), 1, 2, 3, or e.g. 1,2")
    args = ap.parse_args()

    root, single_file = locate_repository(args.input)
    selected = selected_challenges(args.input.expanduser().resolve(), single_file, args.only)
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    solved_ch1 = {}

    ch1_dir, ch2_dir, ch3_dir = (root / "challenge1", root / "challenge2", root / "challenge3")
    if not ch1_dir.is_dir():
        raise FileNotFoundError(ch1_dir)

    if single_file is not None:
        ch1_targets = [single_file] if 1 in selected else []
        ch2_targets = [single_file] if 2 in selected else []
        ch3_target = single_file if 3 in selected else None
    else:
        ch1_targets = ([ch1_dir / name for name in sorted(PRESET)] if 1 in selected else [])
        ch2_targets = ([ch2_dir / name for name in CH2_CASES] if 2 in selected else [])
        ch3_target = (ch3_dir / CH3) if 3 in selected else None

    for path in ch1_targets + ch2_targets + ([ch3_target] if ch3_target else []):
        if not path.is_file():
            raise FileNotFoundError(path)

    total_start = time.perf_counter()
    print(f"output: {out}")
    print("first semantic call compiles the Numba kernels\n")

    # Challenge 1 models requested by the user.
    for path in ch1_targets:
        print(f"[Challenge 1] {path.name}")
        cnf, x = solve_ch1(path)
        solved_ch1[path.name] = (cnf, x)
        print(f"  exact tensor; semantic ones={int(x.sum())}")
        manifest.append(write_outputs(path, cnf, x, out, 1))
        print()

    # Challenge 2: search a small pool of exact source schemes, then transport
    # each one through an exact tensor automorphism and a summand permutation.
    if ch2_targets:
        source_path = ch1_dir / CH2_SOURCE
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        source_nvars, source_clauses = read_cnf(source_path)
        check_ch1_shape(source_path, source_clauses)
        forced, frozen = semantic_units(source_clauses)
        needed_seeds = sorted({CH2_CASES[path.name][0] for path in ch2_targets})
        sources = {}

        print(f"[Challenge 2 source pool] {source_path.name}")
        for seed in needed_seeds:
            start = time.perf_counter()
            x, remaining, steps, best_step = search_random(
                forced, frozen, seed, 8, 150_000, 350_000)
            elapsed = time.perf_counter() - start
            print(f"  seed={seed:3d}: residual={remaining}, iterations={steps:,}, "
                  f"best-step={best_step:,}, {elapsed:.3f}s")
            if remaining or residual_weight(x) or not units_hold(x, source_clauses):
                raise RuntimeError(f"Challenge-2 source search failed for seed {seed}")
            sources[seed] = x
        print()

        gl, inv = enumerate_gl3()
        for path in ch2_targets:
            seed, outer, p, q, r = CH2_CASES[path.name]
            print(f"[Challenge 2 — SAT] {path.name}")
            cnf = read_cnf(path)
            x, permutation = construct_ch2(
                sources[seed], cnf[1], outer, p, q, r, gl, inv)
            print(f"  source seed={seed}; outer={outer}; GL indices=({p},{q},{r})")
            print(f"  exact tensor; forced units hold; semantic ones={int(x.sum())}")
            manifest.append(write_outputs(path, cnf, x, out, 2, {
                "source_cnf": CH2_SOURCE,
                "source_seed": seed,
                "outer_automorphism": outer,
                "gl_indices": [p, q, r],
                "target_slot_to_transformed_source_term": permutation,
            }))
            print()

    # Challenge 3 source is an internal Challenge-1 solve unless it was already
    # requested above.
    if ch3_target is not None:
        source_path = ch1_dir / SOURCE
        if SOURCE in solved_ch1:
            source_cnf, source_x = solved_ch1[SOURCE]
        else:
            print(f"[Challenge 3 source] {source_path.name}")
            source_cnf, source_x = solve_ch1(source_path)
            print(f"  exact tensor; semantic ones={int(source_x.sum())}\n")

        print(f"[Challenge 3] {ch3_target.name}")
        ch3_cnf = read_cnf(ch3_target)
        x = construct_ch3(source_x, source_cnf[1])
        print(f"  exact tensor; slot-0 type-3 count={type3_count(x, 0)}")
        manifest.append(write_outputs(ch3_target, ch3_cnf, x, out, 3, {
            "source_cnf": SOURCE,
            "slot0_type3_count": type3_count(x, 0),
        }))
        print()

    manifest_path = out / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    elapsed = time.perf_counter() - total_start
    print(f"done: {len(manifest)} complete SAT models in {elapsed:.3f}s")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2)
