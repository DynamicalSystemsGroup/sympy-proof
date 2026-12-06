# sympy-proof

**Business-casual verification for algorithm design.** Interpretable, low-friction symbolic proofs in SymPy, built for *validation* and interoperable with the numerical tools you already use. sympy-proof (`symproof` for short) is not a proof assistant; it is designed to complement one.

Declare axioms, bind hypotheses, build lemma chains, and seal reproducible hashed proof bundles. Every sealed proof gets a deterministic SHA-256 hash — same inputs, same hash, every time.

Maintained by Dynamical Systems Group. sympy-proof is the symbolic layer of a toolchain that also includes SysML v2 models on [OpenMBEE](https://www.openmbee.org/) (system specification and requirements), scientific Python (numerical and discrete-event simulation), and [tradespace](https://github.com/DynamicalSystemsGroup/tradespace) (learning the shape of a design trade space). Together they cover specify, explore, simulate, prove.

## Why symproof: business-casual verification

Interest in formal verification has never been higher. Interactive theorem provers (proof assistants such as Lean, Coq/Rocq and Isabelle) are formalizing large bodies of mathematics, and AI-assisted theorem proving is making them more accessible every year. This is good news. **When certainty is the deliverable**, for example a published theorem, a cryptographic primitive or a safety-critical kernel, use a purpose-built proof assistant. For code-against-spec guarantees, use a formal verifier such as Dafny or CBMC. symproof does not try to compete with either.

Yet most of the mathematics that drives engineering decisions never comes near a proof assistant. It lives in design docs, notebooks and review meetings:

- an engineer derives a control law;
- a mechanism designer argues that an invariant survives fees;
- an analyst claims that rounding errors cancel out;
- a researcher applies a convergence theorem to a new setting.

Formalizing all of that costs too much, so in practice it gets no checking beyond *"looks right to me."* **symproof works in the gap between kernel-checked certainty and nothing at all.**

In that gap the bottleneck is *understanding*, not certainty. The expensive failures catalogued below (Therac-25, Mars Climate Orbiter, 737 MAX MCAS, and the hidden-axiom failures) were not true theorems that someone forgot to prove. They were wrong designs and unstated assumptions. Catching them takes a tool that people will actually use during design: one that makes the math legible, explains why it fails, and fits into the numerical workflow already in place. We call this **business-casual verification**: rigorous enough to catch the mistakes that matter, and light enough that people actually do it.

| | Proof assistants / formal verifiers (e.g. Lean, Coq/Rocq, Isabelle, Dafny) | symproof |
|---|---|---|
| **Question** | Is this statement certainly true? Does this code meet its spec? | Is this the right design, and what exactly does it assume? |
| **Trust basis** | A small trusted kernel checks every inference | SymPy's computer algebra, with advisories flagging the weaker steps; a reproducible SHA-256 hash |
| **Cost** | High: formalize the statement and everything it depends on, in a dedicated language | Low: write the SymPy you would have written anyway |
| **Output** | A machine-checked proof term | A readable lemma chain, a named assumption set, a hash, and LaTeX |
| **Primary reader** | The checker, and experts in the tool | Designers, reviewers, auditors, stakeholders |
| **Neighbors** | Other formal libraries | numpy, scipy, simulation, notebooks |

Three properties follow from this positioning:

**Interpretable.** A proof is a short chain of named lemmas over a named set of axioms, which a reviewer can read without learning a new language. Every sealed bundle's advisories list the full assumption set (posited, inherited and external, with citations). [`examples/06_latex_export.py`](examples/06_latex_export.py) renders the same bundle as LaTeX for a design review or paper, with the hash in the footer.

**Builds intuition.** Failures teach you something. When `seal()` refuses a proof, it tells you *which* assumption carried the load: a symbol declared `positive=True` with no matching axiom, or a cited theorem whose preconditions you never declared. Proving things in symproof is a way to find out what your design depends on. The [conviction-voting notebook](examples/conviction_voting.ipynb) walks through this, including two failure-and-fix moments.

**Low friction and interoperable.** It is plain Python and plain SymPy. The expressions you prove things about are the same objects you simulate, so a proven claim and its axioms `lambdify` straight into numpy (requires `numpy`, which symproof itself does not depend on):

```python
import numpy as np

# Continuing the Quick Start below: same symbols, same axioms, same hypothesis
claim     = sympy.lambdify((x, y), h.expr, "numpy")
in_domain = sympy.lambdify((x, y), sympy.And(*(a.expr for a in axioms.axioms)), "numpy")

xs, ys = np.random.default_rng(0).normal(size=(2, 100_000))
assert claim(xs[in_domain(xs, ys)], ys[in_domain(xs, ys)]).all()  # holds wherever the axioms do
print((~claim(xs, ys)).mean())  # ≈ 0.5 — and fails outside them, as it should
```

The symbolic layer tells you *what* must hold and *under which assumptions*. The numerical layer stress-tests those assumptions against noise, finite precision and realistic parameter ranges. Because both use the same expressions, nothing gets lost in translating between them. The conviction-voting and NQG notebooks use the same pattern for parameter calibration.

### What "sealed" means (and what it doesn't)

A sealed `ProofBundle` means three things:

- every lemma passed SymPy's `simplify` / `ask` / `refine` (or another [verification strategy](#verification-strategies)) under the declared axioms;
- every `seal()` guard passed: foundation coverage, falsity, consistency and load-bearing assumptions;
- the result has a deterministic hash that anyone can reproduce.

It does **not** mean that a trusted kernel checked every inference. Computer algebra uses heuristics, and SymPy has bugs. symproof is upfront about this:

- Advisories flag steps that relied on weaker strategies: the `refine()` fallback, proof by contradiction, `.doit()` evaluation, or `ask()`'s assumption propagation.
- `INFERENCE` lemmas are checked only structurally: they must name their premises and a rule, but the rule's application is not verified.

Treat a sealed bundle as strong, reproducible, reviewable *evidence*, not as certainty.

### Working alongside proof assistants

symproof and proof assistants work well together in both directions:

- **Escalation.** Validate a design in symproof first: find the assumptions that carry the load, discard the wrong formulations, settle on the claims that matter. What you end up with is an explicit axiom set and lemma chain, which is exactly the statement worth formalizing. Promote the few results that really need certainty to a proof assistant such as Lean, and record the formal proof's location in a `Citation`.
- **Import.** A theorem already proved in a proof assistant (e.g. a Mathlib result) can enter a symproof proof as a cited external axiom, `Axiom(name="...", expr=sympy.S.true, citation=Citation(source="Mathlib: ..."))`. Its hypotheses enter as `inherited=True` axioms, so they stay visible and auditable in your setting instead of becoming hidden axioms (see [below](#hidden-axioms-the-silent-failure-mode)).

This is a workflow, not an integration: symproof does not generate or consume proof-assistant code. The division of labor is the point. Business-casual verification does the exploratory, interpretive work across the many claims that decide a design. Formal verification provides certainty for the few claims that require it.

The sections below explain why the validation question is the one to answer first.

## Verification vs. Validation

The most expensive failures in engineering happen when you **correctly implement the wrong thing**.

- Therac-25: software faithfully executed the control algorithm. The algorithm's concurrency model was flawed. Patients died.
- Mars Climate Orbiter: code correctly computed trajectory. The specification mixed imperial and metric units. $327M lost.
- Boeing 737 MAX MCAS: the flight control software correctly implemented the specified augmentation law. The specification's reliance on a single sensor was the design flaw. 346 deaths.

Mature fields (aerospace, medical devices, nuclear) solved this decades ago with an explicit split:

| | Question | Failure mode if skipped |
|---|---|---|
| **Verification** | Did we build the thing right? (code matches spec) | Implementation bugs |
| **Validation** | Did we build the right thing? (spec has the properties we need) | Correct code, wrong behavior |

Formal methods tools come in two kinds. Code-level formal verifiers (e.g. Dafny, CBMC) prove that code matches a specification. Interactive theorem provers (proof assistants such as Lean, Coq/Rocq and Isabelle) prove that a mathematical statement follows from its premises. Both are strong at what they do, and both take as given that the statement being checked is the right one. If the specification is flawed, correct code still fails. If the premises don't describe your system, a valid theorem still doesn't apply.

**sympy-proof is primarily a validation tool.** It works at the formula level, not the code level. "Does this control law actually stabilize the plant?" is a math question. "Does rounding error accumulate in the right direction across a pipeline?" is a math question. "Does this invariant hold under the claimed parameter range?" is a math question. These are questions about whether the *design* is correct — before any code is written.

### Why you need all three layers

Each layer of testing has blind spots the others cover. No single layer gives you a complete picture — together they give you a three-dimensional view of system correctness.

**Symbolic analysis** (sympy-proof) surfaces the assumptions your algorithms make about things the code cannot control — user behavior, input distributions, environmental conditions, parameter ranges. These assumptions live in the math, not in the code. A controller that's provably stable for J > 0 will fail if the moment of inertia estimate is wrong. A pricing-curve invariant that holds for 0 < fee < 1 breaks if the fee parameter is set to zero. Code review won't catch this because the code correctly implements the formula. Integration tests might miss it because they test the happy path. Only symbolic analysis forces you to enumerate what you're assuming and check whether those assumptions actually hold.

**Numerical simulation** catches what symbolic analysis can't: finite-precision effects, noise sensitivity, parameter uncertainty, edge cases at domain boundaries. Your formula might be symbolically correct but numerically unstable. Monte Carlo testing reveals the gap between the idealized model and the messy reality.

**Implementation verification** catches what both miss: did the code actually implement the formula it claims to? Typos, off-by-one errors, wrong function calls, concurrency bugs — these have nothing to do with the math and everything to do with the translation from specification to code.

| Layer | Blind spot | What it misses |
|---|---|---|
| **Symbolic** (sympy-proof) | Assumes exact arithmetic, idealized conditions | Floating-point errors, noise, real-world parameter variation |
| **Simulation** | Tests specific scenarios, not all of them | Edge cases outside the test distribution, systematic design flaws |
| **Verification** | Proves code matches spec — but the spec might be wrong | Mathematical errors in the design, wrong assumptions about the environment |

Each layer is necessary. None is sufficient. The expensive failures happen in the gaps between layers — a mathematically flawed design that passes code review, a numerically unstable formula that passes symbolic analysis, a correctly-implemented spec that nobody validated against reality.

### The three-layer architecture

| Layer | Role | Proves | Tool |
|---|---|---|---|
| **Validation** (sympy-proof) | Is the math right? | Formulas have the behavioral properties designers expect | SymPy + deterministic hashing |
| **Simulation** | Does it work in practice? | Properties hold under finite precision, noise, parameter variation | numpy, MATLAB, Monte Carlo, fuzzing |
| **Verification** | Is the code right? | Production code matches the validated model | Static analysis, formal verification, proof assistants, code review |

sympy-proof covers the first layer. It proves that the *formula* has the properties you think it has — not that the *code* implements the formula correctly, and not that the formula behaves well under conditions you haven't modeled. Crucially, it makes the assumptions explicit: every axiom in a proof bundle is a condition the design depends on. If those conditions don't hold in deployment, the proof is still valid — but the system will still fail.

The innovation is **binding all three layers via cryptographically traceable evidence trees.** Each sealed proof bundle gets a deterministic SHA-256 hash. That hash goes into a requirements traceability matrix alongside simulation results and code audit findings. Any reviewer can re-run the proof and get the identical hash — independent, reproducible evidence.

```mermaid
flowchart TD
    Spec[Design / Specification]
    Spec --> V[sympy-proof: symbolic validation<br/>SymPy + deterministic hashing]
    Spec --> S[Simulation<br/>numpy / MATLAB / Monte Carlo / fuzzing]
    Spec --> C[Code verification<br/>static analysis / formal methods / review]
    V -->|proof bundle SHA-256| RTM[Requirements Traceability Matrix]
    S -->|simulation result hash| RTM
    C -->|audit findings hash| RTM
    RTM --> Cred[Engineering credibility:<br/>independent, reproducible, auditable]
```

The [satellite ADCS example](symproof/library/examples/control/04_composition.py) demonstrates the full pattern: three independent proofs (controllability, observability, Lyapunov stability) composed into a single sealed bundle, with an explicit hash mapped to a stability requirement in the V&V matrix.

### What sympy-proof proves (validation)

- A Lyapunov function exists (the model is actually stable — under the stated assumptions)
- The characteristic polynomial is Hurwitz (all roots in the left half-plane)
- Rounding error is bounded AND accumulates in the correct direction
- Intermediate products don't overflow machine word sizes
- A boolean circuit's output entropy quantifies information leakage
- An LP solution satisfies optimality conditions (KKT / duality)
- A continuous function on a compact set attains its maximum (EVT)
- A market-mechanism invariant holds under the claimed fee structure

### What sympy-proof does NOT prove

- Production code matches the proven formula → **verification** (formal verification, code review)
- The formula behaves under parameter uncertainty → **simulation** (Monte Carlo, fuzzing)
- The system is robust to unmodeled dynamics → **testing** (hardware-in-the-loop, integration tests)
- Runtime inputs stay within the proven bounds → **monitoring** (runtime checks, assertions)
- The axioms actually hold in deployment → **domain expertise** (the proof is only as good as its assumptions)
- The result holds with kernel-checked certainty → **interactive theorem prover / proof assistant** (e.g. Lean, Coq/Rocq, Isabelle); see [Working alongside proof assistants](#working-alongside-proof-assistants)

These gaps are covered by the other layers. sympy-proof's proofs are **necessary but not sufficient** — they establish that the design is mathematically sound and its assumptions are explicit, before simulation tests it under stress and code analysis verifies the implementation.

### Hidden axioms: the silent failure mode

There is a failure mode more subtle than wrong code or flawed specifications: **citing a theorem without accounting for its assumptions**.

A controls engineer applies a stability theorem. The theorem requires Lipschitz continuity of the gradient. The engineer's system has discontinuities at saturation boundaries. The proof is correct; the application is not. A financial engineer uses a convergence result from stochastic optimization. The result requires bounded stochastic gradients. The engineer's model has heavy-tailed noise. The citation is valid; the conditions are violated.

This is the **hidden axiom problem**: when you invoke a result, you inherit all of its assumptions. If those assumptions are not explicitly declared and validated for your specific setting, your proof has a soundness gap that no amount of algebraic verification will catch.

Hidden axioms are a major source of failures in practice, especially among scientists and engineers who cite theorems without carefully interrogating their implicit conditions — or at minimum, confirming that those conditions are appropriate simplifications for their application. The theorem is correct. The axioms hold in the abstract. But the specific system violates a condition that was never checked because it was never surfaced.

sympy-proof addresses this with **foundation enforcement**: when a proof depends on an external theorem, `seal()` requires a foundation bundle that makes the theorem's assumptions explicit. Every assumption in the foundation must appear in the downstream proof's axiom set — either as a posited axiom (a modelling choice) or as an inherited axiom (a condition the proof chain forced). Missing assumptions are flagged as hidden axioms and `seal()` refuses to proceed.

```python
# This fails — foundation has axioms not declared in downstream
bundle = seal(axioms, hypothesis, script,
              foundations=[(convergence_proof, "convergence_theorem")])
# ValueError: Foundation has axioms not present in axiom set:
#   ['bounded_gradient', 'lipschitz_continuity']. These are hidden axioms.

# Fix: declare the inherited axioms explicitly
axioms = AxiomSet(name="system", axioms=(
    Axiom(name="my_constraint", expr=x > 0),                          # posited
    Axiom(name="convergence_theorem", expr=sympy.S.true),              # external
    Axiom(name="bounded_gradient", expr=gamma > 0, inherited=True),    # inherited
    Axiom(name="lipschitz_continuity", expr=L > 0, inherited=True),    # inherited
))
```

The `inherited=True` flag is semantically meaningful: it distinguishes conditions the proof author chose from conditions the proof chain forced. Both are required for soundness, but inherited axioms trace back to a specific external result rather than a design decision. This makes the full assumption set visible and auditable.

See the [DIP routing demonstration](symproof/library/examples/dip_routing/) for a worked example where this process revealed three hidden axioms in a published convergence proof.

### Why this matters

An engineer designs a controller. A programmer implements it. But nobody proves the engineer's math actually has the stability properties the design review claims. A protocol designer writes a mechanism. An auditor verifies the code. But nobody proves the designer's formulas actually preserve the invariants under adversarial conditions.

This is the gap where the most expensive failures live — and it's the gap sympy-proof fills.

The goal: an open-source verification and validation stack where symbolic proofs, simulation results, and code audit findings are all independently reproducible, cryptographically linked, and traceable to requirements.

## Features

- **Reproducible proofs** — Every proof is hashed. Share the hash as a receipt; anyone can re-verify.
- **Composable** — Import sealed proofs as building blocks. Prove `A`, prove `B`, then import both into a proof of `C`.
- **Hidden axiom detection** — When a proof depends on an external theorem, `seal(foundations=...)` enforces that all of the theorem's assumptions are declared. Missing assumptions are a hard error.
- **Inherited vs. posited axioms** — `Axiom(inherited=True)` marks conditions that came from a foundation proof, not from the proof author. The full assumption provenance is traceable.
- **Evaluation control** — `unevaluated()` preserves expression structure during construction; `evaluation()` gates when simplification actually happens. No hidden eager evaluation.
- **Citation tracking** — Inherited axioms require `Citation(source="...")` for provenance. The full assumption chain is traceable from proof to external source.
- **Falsity and consistency guards** — `seal()` rejects provably false axioms and contradictory axiom pairs. Load-bearing symbol assumptions without matching axioms are a hard error.
- **Advisory system** — Every sealed proof reports its full assumption set (posited, inherited, external) plus SymPy limitation flags for human review.
- **False-positive protection** — `seal()` rejects proofs where lemma assumptions contradict axioms. Axioms are authoritative.
- **Readable by humans** — Lemma chains with named steps, an enumerated assumption report, and LaTeX export (`symproof.export.latex_bundle`) for design reviews and papers.
- **Numerical interop** — Axioms and claims are plain SymPy expressions; `sympy.lambdify` turns them into numpy/scipy callables for simulation, calibration and dashboards.

## Install

```bash
uv add symproof
```

## Quick Start

```python
import sympy
from symproof import Axiom, AxiomSet, ProofBuilder, LemmaKind, seal

x, y = sympy.symbols("x y")

axioms = AxiomSet(name="positive_reals", axioms=(
    Axiom(name="x_positive", expr=x > 0),
    Axiom(name="y_positive", expr=y > 0),
))

h = axioms.hypothesis("product_positive", expr=x * y > 0)

script = (
    ProofBuilder(axioms, h.name, name="pos_product", claim="x*y > 0")
    .lemma("xy_positive", LemmaKind.QUERY,
           expr=sympy.Q.positive(x * y),
           assumptions={"x": {"positive": True}, "y": {"positive": True}})
    .build()
)

bundle = seal(axioms, h, script)
print(bundle.bundle_hash)  # deterministic 64-char SHA-256
```

What `seal()` actually produces:

```mermaid
flowchart TD
    AS["AxiomSet<br/>posited axioms + inherited axioms + external citations"]
    H["Hypothesis<br/>(carries axiom_set_hash)"]
    PS["ProofScript<br/>chain of Lemmas, each typed by LemmaKind:<br/>EQUALITY / BOOLEAN / QUERY / PROPERTY / INFERENCE / COORDINATE_TRANSFORM"]
    F["Optional: Foundations<br/>cited external bundles<br/>(their axioms must be covered by AS)"]
    AS --> Checks{seal checks}
    H --> Checks
    PS --> Checks
    F -.-> Checks
    Checks -->|all guards pass| B["ProofBundle<br/>bundle_hash: SHA-256<br/>advisories: full assumption set"]
    Checks -->|guards fail| Err[ValueError:<br/>hidden axiom / falsity /<br/>load-bearing assumption / inconsistency]
```

The guards (`seal()` rejects if any fail):
- **Foundation coverage** — every axiom of every cited foundation appears in the downstream `AxiomSet` (as posited or inherited)
- **Falsity check** — no axiom whose `simplify(expr)` is `False`
- **Pairwise consistency** — no axiom pair whose conjunction simplifies to `False`
- **Load-bearing accounting** — symbol-level assumptions (`positive=True`, etc.) that affect verification must appear as named axioms

## Examples

Graduated examples in [`examples/`](examples/), each self-contained and runnable:

| File | What it teaches |
|------|----------------|
| [`01_first_proof.py`](examples/01_first_proof.py) | Simplest proof: Euler's identity e^(ipi)+1=0 |
| [`02_series_and_sums.py`](examples/02_series_and_sums.py) | Infinite series, closed-form sums, advisory system |
| [`03_multi_lemma_proof.py`](examples/03_multi_lemma_proof.py) | Decomposing AM-GM into a chain of lemmas |
| [`04_using_the_library.py`](examples/04_using_the_library.py) | Importing pre-built proofs, composition |
| [`05_control_engineering.py`](examples/05_control_engineering.py) | Plant + controller stability, Lyapunov construction |
| [`06_latex_export.py`](examples/06_latex_export.py) | LaTeX views of proofs — pipe to file for compilable .tex |
| [`conviction_voting.ipynb`](examples/conviction_voting.ipynb) / [`.py`](examples/conviction_voting.py) | Storyboard walkthrough on a continuous-aggregation governance mechanism: framing axioms, hidden-assumption hunting, two failure-and-fix moments |

Run any example:

```bash
uv run python examples/01_first_proof.py
```

### Tutorial notebook

[`examples/conviction_voting.ipynb`](examples/conviction_voting.ipynb) is a guided walkthrough: how to apply sympy-proof to an unfamiliar domain, how `seal()`'s load-bearing checks surface hidden assumptions, and how to recover from proof-construction failures. Read this if "what does sympy-proof feel like in practice?" is your question.

Install notebook deps and open in JupyterLab:

```bash
uv sync --group notebooks
uv run jupyter lab examples/conviction_voting.ipynb
```

## Proof Library

Pre-built, reusable proof bundles organized by domain. Import them into your proofs via `ProofBuilder.import_bundle()`.

### Core (`symproof.library.core`)

| Function | Proves |
|----------|--------|
| `max_ge_first(ax, a, b)` | Max(a, b) >= a |
| `piecewise_collapse(ax, expr, cond, fb)` | Piecewise collapses to active branch |

### Envelope Theorem (`symproof.library.envelope`)

| Function | Proves |
|----------|--------|
| `envelope_theorem(ax, f, x, theta)` | Danskin's envelope theorem: dV/dtheta = df/dtheta at the maximiser |

### Control Systems (`symproof.library.control`)

| Function | Proves |
|----------|--------|
| `hurwitz_second_order(ax, a2, a1, a0)` | 2nd-order polynomial is Hurwitz stable |
| `hurwitz_third_order(ax, a3, a2, a1, a0)` | 3rd-order Routh-Hurwitz |
| `closed_loop_stability(ax, G_n, G_d, C_n, C_d, s)` | Plant + controller closed-loop is stable |
| `lyapunov_stability(ax, A, P, Q)` | Verify Lyapunov equation A^T P + PA + Q = 0 |
| `lyapunov_from_system(ax, A)` | **Construct** P and prove stability |
| `gain_margin(ax, coeffs, K, s)` | Gain below critical => stable |
| `controllability_rank(ax, A, B)` | System (A,B) is controllable |
| `observability_rank(ax, A, C)` | System (A,C) is observable |
| `quadratic_invariant(ax, states, dots, V)` | dV/dt = 0 along trajectories |

### Fixed-Point Numerics (`symproof.library.defi`)

Fixed-point arithmetic primitives with explicit rounding direction. Useful for any setting where finite-precision rounding behavior matters — smart-contract audits, embedded systems, monetary calculations, signal-processing pipelines.

| Function / Class | Proves |
|------------------|--------|
| `mul_down`, `mul_up`, `div_down`, `div_up` | Floor/ceil fixed-point ops with explicit rounding direction |
| `rounding_bias_lemma(a, b, s)` | ceil >= floor (UP always >= DOWN) |
| `rounding_gap_lemma(a, b, s)` | ceil - floor <= 1 (max 1 unit extraction per op) |
| `directional_chain_error(steps)` | Per-step sign + net flow direction across a pipeline |
| `chain_error_bound(exact, trunc)` | Cumulative rounding error < N over N operations |
| `phantom_overflow_check(a, b, d)` | a*b overflows uint256 (mulDiv required) |
| `no_phantom_overflow_check(a, b)` | a*b fits in uint256 (naive path safe) |
| `DecimalAwarePool(rx, ry, dec_x, dec_y)` | Cross-decimal normalization (e.g., USDC/6 ↔ WETH/18) |
| `fee_complement_positive(ax, fee)` | 1 - fee > 0 from 0 < fee < 1 |
| `amm_output_positive(ax, Rx, Ry, fee, dx)` | Constant-product market output > 0 |
| `amm_product_nondecreasing(ax, Rx, Ry, fee, dx)` | Product invariant grows with fees |

Run the walkthrough: `uv run python -m symproof.library.examples.defi.01_amm_swap_audit`

### Convex Optimization (`symproof.library.convex`)

| Function | Proves |
|----------|--------|
| `convex_scalar(ax, f, x)` | f''(x) >= 0 (scalar convexity) |
| `convex_hessian(ax, f, vars)` | Hessian PSD via Sylvester's criterion |
| `strongly_convex(ax, f, vars, m)` | Hessian eigenvalues >= m > 0 |
| `unique_minimizer(ax, f, vars, m)` | Strong convexity implies unique minimum |
| `conjugate_function(ax, f, x, y)` | Fenchel conjugate f* and its convexity |
| `convex_composition(ax, f, g_list)` | DCP composition rules |

### Physics (`symproof.library.physics`)

| Function | Proves |
|----------|--------|
| `constant_acceleration(ax, x0, v0, a, t)` | v = dx/dt, a = dv/dt from x(t) |
| `shm_solution_verify(ax, A, omega, phi, t)` | x(t) satisfies x'' + omega^2 x = 0 |
| `shm_energy_conservation(ax, m, k, A, omega, phi, t)` | dE/dt = 0 for SHM |
| `work_energy_theorem(ax, F, m, v0, a, t)` | W = delta(KE) |
| `gravitational_potential_from_force(ax, G, M, m, r)` | F = -dU/dr |

### Linear Optimization (`symproof.library.linopt`)

| Function | Proves |
|----------|--------|
| `feasible_point(ax, A, b, x)` | Ax = b, x >= 0 |
| `dual_feasible(ax, A, c, y, z)` | A^T y + z = c, z >= 0 |
| `strong_duality(ax, c, b, x, y)` | c^T x = b^T y |
| `lp_optimal(ax, c, A, b, x, y, z)` | Composed: primal + dual + duality => optimal |
| `integer_feasible(ax, A, b, x)` | Ax = b, x >= 0, x integer |

### Point-Set Topology (`symproof.library.topology`)

| Function | Proves |
|----------|--------|
| `verify_open(ax, S)` | Set is open |
| `verify_closed(ax, S)` | Set is closed (complement open) |
| `verify_compact(ax, S)` | Heine-Borel: closed + bounded => compact |
| `continuous_at_point(ax, f, x, a)` | lim f(x) = f(a) as x -> a |
| `intermediate_value(ax, f, x, a, b, target)` | IVT: sign change implies root |
| `extreme_value(ax, f, x, a, b)` | EVT: max and min on closed interval |

### Boolean Circuits (`symproof.library.circuits`)

| Function | Proves |
|----------|--------|
| `gate_truth_table(ax, expr, vars, expected)` | Gate matches truth table |
| `circuit_equivalence(ax, A, B, vars)` | Two circuits compute same function |
| `r1cs_witness_check(ax, A, B, C, witness)` | Witness satisfies R1CS constraints (ZK) |
| `boolean_entropy(ax, expr, vars)` | Output entropy of boolean function |

### Shannon Information Theory (`symproof.library.information`)

| Function | Proves |
|----------|--------|
| `entropy(ax, probs)` | H(X) = -sum p_i log2(p_i) |
| `mutual_information(ax, joint_probs)` | I(X;Y) = H(X) + H(Y) - H(X,Y) |
| `kl_divergence(ax, p, q)` | D(P\|\|Q) with Gibbs' inequality |
| `binary_symmetric_channel(ax, p)` | BSC capacity C = 1 - H(p) |

## Verification Strategies

sympy-proof dispatches on `LemmaKind`:

| Kind | How it verifies | Use when |
|------|----------------|----------|
| `EQUALITY` | `simplify(expr - expected) == 0` | Algebraic identities, series |
| `BOOLEAN` | `simplify(expr) is True`, with `refine()` fallbacks | Implications, inequalities |
| `QUERY` | `sympy.ask(expr, context)` | Positivity, type queries |
| `PROPERTY` | `getattr(expr, property_name)` is truthy | Topological/structural properties |
| `INFERENCE` | Non-empty `depends_on` + non-empty `rule` | Logical conclusions from premises |
| `COORDINATE_TRANSFORM` | Round-trip + transform + simplify | Polar/hyperbolic coordinate proofs |

These strategies rely on SymPy's computer algebra, not on a trusted proof kernel. Advisories flag the weaker paths. See [What "sealed" means](#what-sealed-means-and-what-it-doesnt).

## Development

```bash
uv sync
uv run python -m pytest tests/ -v
uv run ruff check symproof/
```

## Engineering principles encoded in this tool

Six commitments shape sympy-proof's design. They are distilled from observing how high-consequence systems actually fail in industrial practice, and they generalize beyond formal-methods tooling to any V&V practice that aspires to engineered accountability.

**Validation precedes verification.** The most expensive engineering failures happen not when code mismatches its specification, but when the specification itself is wrong. Most formal-methods tooling addresses the former. sympy-proof addresses the latter. Verification operates on the code after it is written; validation operates on the math before any code exists. A practice that emphasizes only verification will reliably ship correct implementations of flawed designs — exactly the failure mode that characterizes Therac-25, the Mars Climate Orbiter loss, and the Boeing 737 MAX MCAS incidents. sympy-proof's foundational design choice is to make validation the explicit, separately-tooled layer that those failure modes demand.

**Assumptions must be explicit to be auditable.** Every proof holds under a set of conditions. When those conditions are unstated, downstream readers cannot tell whether the proof's conclusions apply to their setting. The `Axiom` type makes assumptions structural: every assumption is named, typed, and tracked. The `inherited=True` flag distinguishes assumptions the proof author chose (modelling commitments) from assumptions the proof chain forced (preconditions of cited results) — both are required for soundness, but they have different review implications. The design conviction: an unaudited assumption is a soundness gap that no amount of algebraic verification will catch.

**Hidden axioms are the dominant failure mode in practice.** The recurring failure pattern in engineering papers and industrial proofs is not algebraic error — it is citing a theorem without confirming its preconditions in the new setting. A controls engineer applies a stability result that requires Lipschitz continuity to a system with saturation discontinuities. A financial engineer invokes a convergence theorem requiring bounded stochastic gradients on a model with heavy-tailed noise. Both citations are correct in the abstract and wrong in the application. The `foundations=[...]` mechanism in `seal()` enforces that every assumption of every cited theorem is explicitly inherited or re-justified, making this class of failure surface at proof-construction time rather than at deployment.

**Accountability is structural, not reputational.** Every sealed proof carries a deterministic SHA-256 hash. Two independent reviewers running the same proof under the same axiom set produce the same hash. That hash goes into a requirements traceability matrix alongside simulation evidence and code-audit evidence. Accountability is then *locatable*: a specific hash, traceable to specific axioms, traceable to specific human approvers. This is meaningfully different from "the team reviewed the proof." The structural form makes the accountability chain auditable by anyone — including the team's future selves at the moment of an incident review.

**Rigor should be proportionate to the decision.** Not every claim needs a kernel-checked proof, and few design claims get one in practice, so the real choice is usually between lightweight checking and none. sympy-proof chooses lightweight checking that is honest about its trust basis. Use business-casual verification broadly, across the many claims that shape a design, so that assumptions surface early and cheaply. Escalate to a proof assistant for the few claims where certainty is the deliverable. Always state which standard a given result meets. A sealed bundle is reproducible evidence from a computer algebra system, its advisories say where that evidence is weaker, and it does not present itself as anything more.

**Three layers of evidence are necessary; none alone is sufficient.** Symbolic proofs, numerical simulation, and code-level verification each catch failure modes the others miss. Symbolic analysis assumes exact arithmetic and idealized conditions — misses floating-point error, noise, parameter variation. Simulation tests specific scenarios — misses systematic design flaws outside the test distribution. Code verification proves code matches spec — misses errors in the spec itself. Each layer is necessary; none alone is sufficient. The cryptographically-traceable evidence chain that *links* the three layers is what produces engineering credibility, not any single layer's strength taken in isolation.

These design commitments reflect DSG's broader posture on V&V for high-consequence systems: a preference for restraint-first, audit-first tooling that surfaces uncertainty rather than concealing it, and that makes the chain of human accountability visible at the structural level rather than relying on institutional trust.

## Related work at DSG

sympy-proof is the symbolic validation layer in the toolchain Dynamical Systems Group uses for V&V:

- **SysML v2 on [OpenMBEE](https://www.openmbee.org/)**: the specification layer. System models and requirements live here, and sealed proof-bundle hashes are the kind of evidence a requirement can trace to.
- **Scientific Python**: the simulation layer. numpy and scipy handle numerical work, and Python tooling handles discrete-event simulation. Because sympy-proof's axioms and claims are plain SymPy expressions, they carry over via `lambdify` (see [Why symproof](#why-symproof-business-casual-verification)).
- [tradespace](https://github.com/DynamicalSystemsGroup/tradespace): an unsupervised learning method that fits a posynomial invariant form (a sum of terms, each a product of powers of the metrics) to learn the shape of a trade space from evaluated designs.
- [gds-core](https://github.com/DynamicalSystemsGroup/gds-core): Generalized Dynamical Systems, typed compositional specifications for complex systems.

## License

Licensed under the [Apache License 2.0](LICENSE).
