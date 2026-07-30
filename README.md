# SAT Certificates for the Matrix-Multiplication Challenges over F₂

This repository accompanies the paper **“SAT Certificates for the
Matrix-Multiplication Challenges over F₂.”** It contains editable LaTeX, a
deterministic reproducer, and complete satisfying assignments for the 21
CNFs in the upstream repository's top-level `challenge1/`, `challenge2/`,
and `challenge3/` directories at commit
[`150b2e2f`](https://github.com/marijnheule/matrix-challenges/commit/150b2e2f519fa9896ad6dbb5103d886aa009f872).

The certificates establish:

- Challenge 1: all 10 instances are satisfiable.
- Challenge 2: all 10 instances described as expected UNSAT are satisfiable
  as encoded.
- Challenge 3: the instance is satisfiable with a type-3-free distinguished
  summand.
- Challenge 4 is not addressed.

## Upstream benchmark

- [matrix-challenges repository](https://github.com/marijnheule/matrix-challenges)
- [Audited upstream revision](https://github.com/marijnheule/matrix-challenges/tree/150b2e2f519fa9896ad6dbb5103d886aa009f872)
- [Upstream README and challenge descriptions](https://github.com/marijnheule/matrix-challenges/blob/150b2e2f519fa9896ad6dbb5103d886aa009f872/README.md)
- [Challenge 1 — local search without streamlining](https://github.com/marijnheule/matrix-challenges/tree/150b2e2f519fa9896ad6dbb5103d886aa009f872/challenge1)
- [Challenge 2 — expected-UNSAT subproblems](https://github.com/marijnheule/matrix-challenges/tree/150b2e2f519fa9896ad6dbb5103d886aa009f872/challenge2)
- [Challenge 3 — avoiding a type-3 term](https://github.com/marijnheule/matrix-challenges/tree/150b2e2f519fa9896ad6dbb5103d886aa009f872/challenge3)
- [Challenge 4 — rank 22](https://github.com/marijnheule/matrix-challenges/tree/150b2e2f519fa9896ad6dbb5103d886aa009f872/challenge4)
- [Original encoder and supporting C sources](https://github.com/marijnheule/matrix-challenges/tree/150b2e2f519fa9896ad6dbb5103d886aa009f872/src)
- [SAT 2019 benchmark paper](https://arxiv.org/abs/1903.11391)

## Contents

- [`paper/MM23_challenge_findings_paper.tex`](paper/MM23_challenge_findings_paper.tex)
  — editable LaTeX source.
- [`paper/MM23_challenge_findings_paper.pdf`](paper/MM23_challenge_findings_paper.pdf)
  — compiled preview of the editable source.
- [`paper/references.bib`](paper/references.bib) — BibTeX records for the
  cited literature. The self-contained paper source also includes the
  formatted bibliography.
- [`mm23_all_reproduce.py`](mm23_all_reproduce.py) — end-to-end certificate
  generator and checker.
- [`mm23_complete_reproduction/`](mm23_complete_reproduction/) — certificate
  directory containing 21 complete DIMACS `.model` files and 21 readable
  `.md` decompositions.

Each model assigns all 26,541 variables of its corresponding CNF. Together,
the 21 models assign 557,361 variables and satisfy all 2,461,316 original
clauses.

## Build the paper

The LaTeX source is self-contained and does not require a BibTeX run.

With `latexmk` and pdfLaTeX:

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  MM23_challenge_findings_paper.tex
```

With [Tectonic](https://tectonic-typesetting.github.io/):

```sh
cd paper
tectonic MM23_challenge_findings_paper.tex
```

The generated PDF is written inside `paper/` alongside the editable source.

## Reproduce the certificates

Python, NumPy, and Numba are required:

```sh
git clone https://github.com/marijnheule/matrix-challenges.git
git -C matrix-challenges checkout --detach \
  150b2e2f519fa9896ad6dbb5103d886aa009f872
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 numba==0.65.1
python mm23_all_reproduce.py matrix-challenges -o reproduced-models
```

A subset can be selected with `--only 1`, `--only 2`, `--only 3`, or a
comma-separated combination such as `--only 1,3`.

The reproducer searches or constructs the semantic 23-summand
decompositions, reconstructs all Tseitin variables, writes total DIMACS
models and structured `.terms.json` decompositions, independently reparses
the original CNFs, evaluates every clause, and writes `manifest.json`. The
checked-in `.md` files present the same 23 mask triples in a more readable
format; they are not additional reproducer output.

## Integrity note

The extracted certificate contents have been checked successfully: all 21
models are total assignments, all corresponding tensor residuals are zero,
and every original clause is satisfied. A fresh reproduction generated 21
byte-identical model files.
