# Engine Handoff — TreeSPICE (acutesim_engine; formerly Karam)

*Since 2026-10-13 TreeSPICE (then named Karam) is a standalone repository. OpenVLSI (formerly CuteApp) consumes it as the submodule `acutesim_engine/`.*

*Written 2026-10-12 at the end of the engine-review session. Read this first, then `CLAUDE.md`,
then the two Roadmap sections it points to. Everything below was verified by running it.*

## 0. Where things stand

- **Branch:** `main` (PR #1 merged 2026-10-12 by Cline: `engine/spice-correctness` → `main`,
  merge commit `43003d5`; the branch was deleted after merge). New engine work starts on
  `main` or a fresh branch off it. Stale leftover: `engine/tensor-mna` (8 months old, superseded).
- **Update 2026-10-12 (third session):** Task 1 and **all of Phase 2** are done; the legacy
  solver stack is deleted (~40k lines). **Next:** (a) junction gmin (see §6, fixes `aac_10_bridge`),
  (b) golden datasets: IBM power-grid benchmarks (solver scale) + Xyce regression subset (devices),
  (c) GUI Verilog-A transport (PULSE + AC magnitude), (d) Roadmap Phase 3.
- **Update 2026-10-12 (fourth session, committed by Cline):** the third session's uncommitted stretch is now
  committed and verified: stricter parser (unknown dot-cards/model params/behavioural sources are hard
  errors, `.global`, `R=0`, auto `.tran 0 <stop>` step, first-order step after waveform corners), Verilog-A
  transport round-trips PULSE/SIN/AC mag+phase, IBM power-grid datasets downloaded to `datasets/`
  (git-ignored by design) with new harnesses `tests/ibmpg_diff.py` + `tests/xyce_diff.py`.
  Verified: clean build; ngspice harness 82/83 (only the known `aac_10_bridge`); full ctest 28/32 —
  `test_gpu_parity`, `test_kernel_dispatch`, `test_numerical_intelligence`, `test_grpc_orchestrator`
  fail **identically at the committed baseline** (pre-existing, not from this stretch).
  Trap: `tests/` is in `.gitignore` ("Local Project Exclusions") — **new** test files are silently
  untracked; `git add -f` them. Cross-agent protocol: `.clinerules/01-collab-handoff.md`.
- **Update 2026-10-12 (fifth session, Cline):** **junction gmin DONE** — the engine now puts
  the 1e-12 S gmin across each PN junction (diode/BJT/zener models + SoA kernels, both audits)
  instead of node-to-ground, matching ngspice; the node gmin is dropped at convergence.
  **`aac_10_bridge` passes** — ngspice harness 84 PASS / 0 FAIL (cpu+gpu). Full ctest 28/32,
  the 4 pre-existing failures unchanged. **Next:** (a) wire the golden datasets
  (`tests/ibmpg_diff.py`, `tests/xyce_diff.py`) into regular verification, (b) Roadmap Phase 3.
  (The "two queued GUI issues" turned out to be already fixed: the Verilog-A transport gap by
  `c7faeb0`, the two failing GUI tests by `b1d9fd2` — `test_hierarchy_gui` and
  `test_virtuoso_parity` both verified passing 2026-10-12, offscreen Qt env; Roadmap row updated.)
- **Update 2026-10-12 (sixth session, Claude Code — review of `7332f62`):** junction gmin kept;
  review fixes: (1) BJT SoA kernels (generic + NEON vector/tail) counted GMIN twice in the
  linear-continuation region and kept `max(g, GMIN)` floors — now exactly `diode_model_pair`
  (slope g_base, + GMIN·v; no floors); one `PhysicsConstants::JUNCTION_GMIN`. (2) The contraction
  solver left a root front's pivot-less rows at x = 0 and reported success, so floating nodes
  "converged" (series caps → V=0, undriven gate → −5 V): now singular, and DC fails with
  "Singular matrix: check node N" exactly like ngspice. A node no element touches (X pin to an
  unused port) is not a circuit node and is pinned to 0 V (ngspice drops it). (3) Ladder end by
  step index (no float compare); `gminSteppingUsed` true only if the ladder ran; sensitivity Jacobian
  without node gmin; `addDiagonalConditioning` has no default gmin. (4) `test_std_cells` Darlington
  check was vacuous (read the internal node; VCC on node 10 left nodes 3–9 floating) — now β = 10 200.
  Noise shot current keeps the junction-gmin term (ngspice's DIOcurrent includes it).
  Verified: all 19 suites; ngspice 84/84; Xyce 0 FAIL / 78 PASS (V–L loops at DC are XYCE-DIALECT:
  ngspice `.op` is singular too); IBM 6/6 (ibmpg6 37 s). **Next:** golden datasets into regular
  verification, Roadmap Phase 3.
- **Update 2026-10-12 (seventh session, Claude Code):** Phase 3 started under the dev/QA split
  (`.clinerules/06-dev-qa-split.md`). PR #2 `phase3/mos1`: complete level-1 MOSFET DC (S/D swap, body
  effect, bulk junctions, M, LD, SPICE defaults) as one `mos1_currents()` + Dual-Jacobian `stampMos1()`;
  SIMD MOSFET kernels deleted; awaiting Cline QA. Next increments: MOS1 capacitances → diode RS/CJO/TT/BV
  → Gummel–Poon BJT + caps → `.lib`/`.include` + corners → BSIM4 (the Verilog-A compiler the Roadmap
  planned to use was deleted as unused; BSIM4 needs its own route, decide at that increment).
- **Update 2026-10-12 (eighth session, Claude Code):** PR #3 is on `phase3/mos1-caps` (`70318fd`, stacked on
  PR #2). MOS1 charges follow ngspice:
  - Meyer gate (TOX), overlap, and bulk-junction depletion caps.
  - One `mos1_charges()` feeds the stamp, audit, history, LTE and AC.
  - Each card is resolved once by the parser (`Mosfet::card`); `MosfetTensor` is deleted.
- **Update 2026-10-12 (QA session, Cline):** Phase 3.1 **PASSED** and Phase 3.2 **PASSED with BUG-1
  filed** — full verdicts, the three BUG entries (BUG-1 uic/MOS-charge init from 3.2; BUG-2 depth-2
  `.subckt` wrong DC, pre-existing; BUG-3 coarse-tstep LTE, pre-existing) and the 25 committed
  adversarial/reproducer netlists are in `memory-bank/qa-queue.md`. Process repair: PR #3's stack was
  merged into its base before the base merged, orphaning 3.2 from main — corrective PR #4 opened by QA
  and merged (`6bdf3ee`); stacked PRs must merge bottom-up from now on. Full matrix on `70318fd`:
  ngspice 144 PASS (only the 5 expected-to-fail reproducers fail), Xyce 78/0, IBM 6/6, ctest 28/32
  (pre-existing only), GUI path unchanged. **Next (dev):** BUG-1 fix → FIXED–RETEST; the ≥100-stage
  `.op` singular issue; then BUG-2/BUG-3 (both pre-existing, in the queue).

  Verified: 19 suites; ngspice 104/104 (AC caps rel 3e-9, ring oscillator 1.4 %); Xyce 0 FAIL; ibmpg2 PASS.
  READY FOR QA. **Found (pre-existing on main):** `.op` on an inverter chain of 100 or more stages fails with
  "Singular matrix"; ngspice converges with dynamic gmin stepping.

  **Next:** DC homotopy for long digital chains, then diode RS/CJO/TT/BV.
- **Update 2026-10-13 (Claude Code, took over Cline's unfinished `fix/qa-bugs`):** BUG-1/2/3 were
  reference-resolution artifacts of the ngspice harness, not engine bugs (BUG-3: the unchanged engine is
  within 4.6 mV of a dense ngspice run; the `tmax = tstep/10` reference was 114 mV off). Harness:
  reference `tmax` also capped at 1/20 of the shortest source edge, and an engine value at a switching
  jump is judged against the reference cell's bracket. Engine: ngspice **dynamic gmin stepping** replaces
  the fixed ladder, so 10–500-stage inverter chains `.op` like ngspice. Cline's engine LTE limiter and
  root-pivot fallback were dropped (no wrong answer fixed; 180× steps). Verified: 17 suites, ngspice
  160/0, Xyce 78/0 (1 pre-existing TIMEOUT), ibmpg2. Also: `acutesim_engine/README.md` (PR #5) is the
  Karam README via the weekly subtree sync. **Next:** QA retest (`qa-queue.md`), then diode RS/CJO/TT/BV.
- **Update 2026-10-14 (Claude Code, Phase 3 devices):** SPICE diode (RS, CJO/VJ/M/FC, TT, BV/IBV, AREA/M) and
  Gummel–Poon BJT (NF/NR, VAF/VAR, IKF/IKR, ISE/NE, ISC/NC, RB/RC/RE, CJE/CJC/XCJC, CJS + ISS substrate
  junction, TF/XTF/VTF/ITF, TR, AREA, substrate node). One path: `diodeModel`/`bjtModel` →
  `junctionCurrents` → `stampJunction` (Dual), audits, history, LTE, AC, noise; series-resistance internal
  nodes are unknowns after the branch currents (`BranchSlot::dev`). Junction limiting is ngspice's,
  device-local (DEVpnjlim exactly, MODEINITJCT start). Deleted: Ebers–Moll, SoA diode/BJT tensors, all SIMD
  kernels + KernelDispatcher. Convergence fixes: no "KCL < 1 nA ⇒ converged" shortcut, damping only when the
  residual worsens. Verified: ctest 3/3, ngspice 190/0 (+15 netlists), Xyce 92 PASS / 0 FAIL (+14 newly
  reachable), ibmpg2 PASS; OpenVLSI integration suites pass. Testing cadence (owner): Claude tests once per
  phase, no Cline hand-off for now.
- **Update 2026-10-14 (Claude Code, Phase 3 completion, branch `phase3/osdi`):** BSIM4 / BSIM-CMG through
  OSDI (`osdi/`, ngspice's `N` element and `.osdi`; one `osdiCurrents()` for stamp, audits, history, AC,
  noise, LTE); `.include` and `.lib <file> <section>`; DC source stepping (ngspice gillespie_src) and
  `.options gminsteps`. QA ran in parallel (Sonnet agent, worktree `TreeSPICE-qa`, report there in
  `tests/QA_PHASE3_REPORT.md`): fixed BJT SUBS (lateral PNP substrate on B', the ngspice default), parameter
  bounds (PHI=0 crawl, VAF<0), D/Q OFF/IC fail closed, clearer errors; 49 QA netlists imported. OSDI models are
  built with `OPENVAF_DIR=... tests/build_osdi.sh` into git-ignored `datasets/osdi` (the harness SKIPs without
  them). Open: `.param` arithmetic expressions and subckt `params:` (PDK libraries need both); OSDI models
  with state/`$limit`.
- **Update 2026-10-15 (Claude Code, Phase 3 close-out, branch `phase3/pdk`):** PR #7 merged (owner). This
  stretch: ngspice parameter front end (`netlist/numparam`: .param expressions, parameterized subcircuits,
  .if, per-instance local models), real PDKs (IHP SG13G2 through its PSP103 OSDI; sky130 native BSIM4
  level-54 cards bridged to the OSDI BSIM4 with binning and `.option scale`), the Phase 3 gate
  (`tests/char_cells.py`: IHP inv/nand2/nor2/xor2/dfrbp and sky130 inv/nand2/nor2 within 0.09 % of
  ngspice on every delay, slew and supply energy), transient OP when DC is singular (ngspice 47), DC
  sweep continuation, no residual damping in Newton, the condition-number survey
  (`bench/cond-2026-10-15.md`) and per-front dirty flags (`ContractionCache`). Bugs found on the way, all
  pre-existing: VSS/GROUND were ground (every cell with a VSS port was wrong), the scheduler audited
  same-shaped subcircuits with the first one's values. QA rounds 2 and 3 ran as Sonnet agents in
  `TreeSPICE-qa` (reports on `qa/phase3-round2` / `qa/phase3-round3`). PDK files are in git-ignored
  `datasets/pdk/{ihp,sky130}` (owner-approved sparse downloads; sky130 only nfet_01v8, pfet_01v8,
  pfet_01v8_hvt cells, hence `tests/ngspice_diff/netlists/lib/sky130_tt_min.lib`). Per-folder `flow.md`
  and the app's `context.md` are deleted: build code context with graphify (`graphify query ...`).
  **Next:** Phase 4 (GPU). Precision plan from the survey: FP32 fronts + FP64 refinement for about half of
  real circuit matrices, GMRES-based refinement or FP64 fronts for the rest.
- **Update 2026-10-15 (Claude Code, QA round 3 fixed, branch `phase3/pdk`):** all ten findings of
  `tests/QA_PHASE3_ROUND3_REPORT.md` are resolved (its "Resolution" section has the detail). The ones that
  change results everywhere: (1) Vt is kT/q at 300.15 K (was 25.85 mV = 299.98 K) and the ngspice harness
  runs at 27 C (it ran ngspice at 26.83 C to hide the difference); (2) DC starts from zeros like ngspice (the
  heuristic seed is deleted: it put latches on their metastable point); (3) transient steps follow ngspice
  (first step min(tstep, tstop/100)/100, cap min(tstep, tstop/50)); (4) `tests/build_osdi.sh` patches three
  wrong defaults in Cogenda's `bsim4.va` (wk2, wgamma1, TNOM) — rebuild `datasets/osdi` after pulling;
  (5) the transient comparison allows a timing tolerance of tstep/10. Binning follows ngspice's probed rule;
  R `r=`/TC, model capacitors, `temper`, `.params`, `PARAMS:` are supported; `.param` arithmetic matches
  ngspice; parse errors show the user's names. Verified: see the commit message.
- **Update 2026-10-15 (Claude Code, Phase 4, branch `phase4/gpu`, draft PR #9):** the KLU gap is closed
  (`bench/results-2026-10-15.md`). The planner now also orders by approximate minimum degree (quotient graph,
  degree buckets, element absorption, fundamental supernodes + CHOLMOD-rule relaxed amalgamation) and keeps the
  cheaper of that and nested dissection (cost = flops + 1e4 per front; `TREESPICE_ORDERING=nd|md` forces one).
  Per Newton iteration TreeSPICE is within 1.1-3x of KLU on the small circuit matrices and 1.5-2x faster on the
  largest (rajat15, ASIC_100k, G2_circuit, scircuit); every SuiteSparse circuit matrix finishes (9 did not). A
  persistent worker pool replaces per-level thread spawning. GPU: `math/gpu_front_lu.cpp` (dense FP32 LU of
  fronts >= 512, FP64 refinement, CPU continues from a failed pivot) makes G2_circuit 7.2x and ASIC_100k 3.9x
  faster than KLU and the 1e6 grid 2.5x faster than the CPU. A whole-tree GPU solver (one dispatch per level,
  superposition as a gather) was correct but 1.5-10x slower than the CPU on every matrix (per-pivot barrier
  latency on small fronts) and was deleted; the results file has the numbers. Verified: ctest, ngspice
  544/0, Xyce 109/0, ibmpg 6/6, char_cells 0.087 %, IHP cells 74/77 (unchanged).
- **Update 2026-10-16 (Claude Code, Phase 4 continued, branch `phase4/gpu`):** device evaluation and scale.
  - **OSDI evaluation:** parallel on the worker pool (`math/worker_pool.h`). The KCL audit's evaluation is
    reused by the next stamp. The device list is cached. Device bypass uses ngspice's voltage criterion
    (`TREESPICE_BYPASS=0` turns it off). CSR assembly sorts only when the stamp pattern changes. A
    1000-stage BSIM4 chain transient goes from 18.7 s to 4.9 s.
  - **Scale:** delayed pivots no longer snowball. At most 8 rows per front are delayed (`kMaxDelayed`);
    past that the largest fully-summed entry pivots, and a zero there is reported singular. Front buffers
    that grew in a near-singular iterate give the excess back. A 1e5-stage chain (2e5 BSIM4 devices, 5e5
    unknowns) used to die at a 133 GB peak footprint; it now runs a transient in 349 s at 2.65 GB.
  - **New parser and solver features:**
    - PWL sources, with TD= and R= as in ngspice (at a repeat boundary the waveform holds the last value).
    - ngspice's step rule after a corner: at most 0.1 × min(the intended step, the gap to the next
      corner).
    - `.osdi` paths resolve against the netlist directory.
  - **Scale-ladder gate** (`tests/scale_ladder.py`, BSIM4 chains against ngspice on the same OSDI):
    - 1e3 stages: 1.9x ngspice, 50 % crossing 1.1 ps from ngspice's.
    - 1e4 stages: 28 s; ngspice fails ("Timestep too small; initial timepoint").
    - 1e5 stages: 349 s vs ngspice 3024 s (8.7x), 50 % crossing 1.1 ps from ngspice's.
  - **QA (2026-10-16):** Gemini's Phase 4 pass (branch `qa/phase4`, 18 `qa4_*` netlists, merged into
    `phase4/gpu` by Claude Code) found BUG-4: a subcircuit whose parameters are body `.param`s (sky130
    devices) kept its plain name for every instance size, so two sizes emitted its models twice. Fixed in
    `netlist/numparam.cpp` (only a parameterless key keeps the plain name).
    Round 2 (`qa/phase4-r2`) found BUG-5: equal PWL times, ngspice's step, were rejected. They are
    now accepted, and the step instant holds the earlier value, as in ngspice. Sonnet's solver QA
    found two silent wrong answers on singular DC systems; round 3 (Gemini, `qa/phase4-r3`)
    reopened both, and they ended as:
    - BUG-6: a DC solution factored through a pivot at or below ngspice's PIVTOL (1e-13) is
      singular (a current forced into a floating chain, star or grid "converged" at 1e15 V). The
      check is on the final factorization only: Newton may cross near-singular iterates (a
      100-stage RTL chain's source-stepping start has 1e-92 pivots). Bounds relative to a
      pivot's own A entry or row broke gmin stepping (3e10 S diagonal) and BJT iterates.
    - BUG-7: not a bug. ngspice 47's transient OP also takes the 10 us value as the operating
      point (1 mA into 1 uF is 0.01 V there too). The real defect was that the KCL audit missed
      the transient OP's node gmin, so a floating node behind a slow RC (a node at volts) never
      converged at t = 0.
    Not fixed:
    - "check node N" uses the internal node number, not the netlist name.
    - A 1 pF capacitor-only node still takes 6.5 s (the 10 us transient) before it reports singular.
  - **Phase 4 Roadmap items not done:**
    - Device evaluation on the GPU: OSDI models are host machine code, so evaluation stays on CPU threads.
    - Isomorphism reuse beyond what bypass gives.
    - Multirate integration.
- **Update 2026-10-24 (Claude Code, scale track S1, branch `mac/scale`, PR #21 stacked on #20 → #19):** memory
  per device, measured by `bench/scale_probe <netlist> [tran <step> <stop>]` (live heap per device; tran samples
  the peak, `SCALE_PROBE_PAUSE=<s>` holds it for `malloc_history -callTree`). 6T SRAM arrays:
  - **OSDI setup sharing:** identical devices (model, instance parameters, terminal count) share one
    `osdi::Setup`. BSIM4's module block is 4.3 KB; each evaluation runs on a per-thread copy. Per device:
    charge history plus, for bypass, a compact copy of the last evaluation. `.options bypass=0` (or
    `TREESPICE_BYPASS=0`) is memory mode, with no copy. BSIM4 netlist: 7.5 → 1.0 KB/device (0.49 KB).
  - **Contraction singles:** diagonal-only variables (BSIM4's collapsed zero-volt body branches, 2 per device)
    are solved as b/a outside the tree. A BSIM4 SRAM had 112k fronts for 112k unknowns; now 16k.
  - **CSR slot lookup:** binary search, not a hash map (60 B/entry, a lookup per stamp). OSDI solver caches
    are flat.
  - **Outputs:** `.save` narrows what a run stores (ngspice: the vectors `.save`, `.print`, `.meas` name).
    `treespice -r` streams a `.tran` with every vector to the raw file (`TransientConfigDTO::keepPoints`).
    Stored waveforms (nodes × steps) dominated long runs.
  - **Results:** BSIM4 transient peak ~13 → 3.5 KB/device; MOS1 1.5 KB/device (1.26 with `.save`). BSIM4 op
    0.34 → 0.15 s at 48k devices. run_diff identical except one AC case at 1e-16. Scale ladder (BSIM4
    chains, `tests/scale_ladder.py`): 1e3 stages 1.46 s (3.5x faster than ngspice; was 1.9x), 1e4 stages
    13.0 s (was 28 s; ngspice fails), the 50 % crossing 1.1 ps from ngspice's as before.
  - **Next:** stamp triplets as slot-indexed values (~0.4 KB/device BSIM4); per-iteration CSR pattern copies;
    then **S3** (1e9 arrays): a hierarchical contraction plan per cell type, factors shared across identical
    cell inputs, class-compressed instance state (copy-on-write). At 1e9, any per-instance record is too much.
- **Update 2026-10-24 (Claude Code, scale track S3.0–S3.2, branch `mac/s3`):** 1e9-cell arrays, design in
  `docs/scale-s3.md` (owner: exact equivalence only, metastable = warning). `.options hier` (or
  `SPICEParser::setFlatten(false)`) keeps the instance tree (`TensorNetlist::hier`) and solves the **quotient
  circuit** of the coarsest equitable partition (`netlist/hier_partition.h`): one node per net class, one element
  per element class scaled by its members (R ÷ m, C × m, MOS/diode/OSDI `m`, V-source `m`), KCL rows ÷ class size.
  - **Gate met:** `bench/s3_sram.py --banks 1000 --rows 1024 --cols 1024 --hier` (1.05e9 6T cells, write then
    read of one word): 36 unknowns, 2.2 s, 498 MB peak (the parser's). 8k cells: worst 4e-17 V against flat,
    same steps, 0.03 s vs 19.3 s. Results table in the doc.
  - **Refinement:** memoised per (definition, pin colors). A child meets its parent's net through its refined pin
    color, so symmetric columns merge. Final colors are tagged by context (a local fixed point's raw ids alias
    across contexts: the S3.2 transient test fails without it).
  - **Also:** numparam memoises a definition's body `.param` scan (the 1e9 parse was 57 s → 1.9 s).
  - **Next (S3.3):** AC/noise/sens/tf/pz on the quotient; I/L/Q/J classes with more than one member; `.ic` on a
    hierarchical path; parser peak memory (line copies, ~18× the text); auto mode.
- **Update 2026-10-24 (Claude Code, S3.3, branch `mac/s3.3`; #23 merged by the owner):** `.options hier` also runs
  `.ac`, `.noise` and `.tf`. Details and the refused list in `docs/scale-s3.md` (S3.3 as built).
  - **AC/noise:** the reactive/delayed/f(w) entries, AC= and the excitation take G's per-net row scale
    (`CircuitSim::netScale`). Noise scales the adjoint by it. A noise or `.tf` output must be a class of one net
    (`hierNet` in engine_impl refuses others); `.pz` and `.sens` stay refused.
  - **Classes:** `CurrentSource::m`, `Inductor::m`, `BJT::rep`/`JFET::rep` (AREA and M × members, GMIN × rep).
  - **`.ic`/`.nodeset` by path:** `Hierarchy::pathSeeds`, carried in the refiner's context key.
  - **Metastable warning:** only for nets one element/child couples in different roles (a latch built from two
    identical inverters); bit lines no longer warn.
  - **Parser memory:** no port names stored for X cards on the hierarchical path, and lines move through
    includes/FREQ/numparam. 1e9 gate: 2.2 s, 498 → 328 MB.
  - **Not done:** an automatic hierarchical mode (it changes what a run without `.save` stores: owner's call).
- **Update 2026-10-24 (Claude Code, codebase review, TreeSPICE PR #25 `mac/review` + OpenVLSI PR #22):** seven
  read-only agents reviewed both repos; every finding verified, every "unused" checked in both (OpenVLSI consumes
  much of this API: the registry, `corner_config.h`, `portable_rng.h`, the builders in `circuit.h`).
  - **Fixed here:** singular solves returned zeros callers took for results (now no solution); DC Newton zeroed
    NaN; `applyCorner` ran every process corner as TT (now `[[nodiscard]]` reason); Monte Carlo cancel was
    success (one `finish()` for all entry points); `TransientConfigDTO` defaults overrode `.tran`; the failure
    audit missed MOSFET/OSDI/C; ~1,150 dead lines.
  - **Datasets:** `datasets/` here is a symlink to `Coding Projects/CuteApp/datasets` (git-ignored, downloaded).
  - **Next:** delete the engine headers only OpenVLSI tests use (`statistical_engine.h`, `sensitivity_analysis.h`,
    `fpu_control.h`, `emulated_f64.h`, `graph_utils.h`, `netlist_diff.h`) with those tests; benchmark
    `assembleFast` vs `createCsr`; then the bump of OpenVLSI to the merge commit.
- **Update 2026-10-29 (Claude Code, branch `mac/refcheck`): exact-arithmetic reference checks.**
  `tests/refcheck/refcheck.py` checks TreeSPICE against references built independently in SymPy and mpmath:
  - **DAEs:** exact-rational MNA for DC, AC (with K) and PZ; noise against 4kTR/(1+(wRC)^2); transient
    replayed at 50 digits on the engine's own time points (BE cold start and after corners, else trapezoidal).
  - **Contraction solver:** `solve_triplets` against the exact LU; Oettli-Prager backward error <= 4u and the
    forward error within Skeel's bound; a V-source loop must be refused.
  - **Devices:** diode, MOS1 (cut/lin/sat) and BJT currents and derivatives, from SymPy derivatives of SPICE's
    equations. `[info]` lines give the gap to the papers' laws (GMIN, the reverse cubic law, the substrate junction).
  - **Result:** 36 of 36 pass, 9 s. Bounds are condition-number based (row-equilibrated), not fixed tolerances.
  - Also: `acutesim_engine_dump` prints 17 significant digits (it printed 9); run_diff's AC frequency and DC sweep
    grid checks now allow ngspice's own 9-digit `wrdata` rounding (5e-9; at 1e-9 every AC deck failed).
  - **Findings, not fixed:** the CLI does not report the transient-OP fallback; `subcircuit_validator.h` and
    `extractSubCircuit` are dead; graph_canonical's "Weisfeiler-Lehman" comment describes BFS+FNV code.
  - **Gear (same branch):** `.options method=gear` ran trapezoidal with a warning, and GEAR_2 had constant-step
    coefficients. Now every charge (C, L, MOSFET Meyer, diode/BJT/JFET junctions, OSDI) integrates through
    `IIntegrationMethod::rate`/`coef`: variable-step BDF2 (ngspice NIcomCof order 2), the history one charge deeper
    (`DeviceCharge::q2`; OSDI `qPrev2`, allocated only in a Gear run), the last accepted step in `hPrev`.
    - Checks: refcheck replays rc/rlc/cv_loop under Gear at 50 digits (err ~1e-14); the error falls 4x per step
      halving (second order, as trap); 6 `gear_*` decks in run_diff (charge-storing D, Q, MOS1, BSIM3, OSDI) pass against ngspice's gear.
    - An unknown method is now an error. Gear runs at order 2 at most (ponytail: ngspice raises to MAXORD).
    - Note: tightening reltol does not refine TreeSPICE's steps when tstep caps them (max step = tstep; ngspice
      uses tstop/50), so a convergence study must refine tstep.
- **Update 2026-10-30 (Claude Code, branch `mac/hb`; PR #31 `mac/refcheck` merged by the owner): harmonic balance.**
  `.hb f1 [f2 ...]` with Xyce's `.options hbint numfreq=k1[,k2 ...] [selectharms=box|diamond] [intmodmax=n]` (its
  solver knobs tahb, startupperiods, saveicdata, numtpts, voltlim, loadtimesources, method warn as ignored).
  - **Method (`CircuitSim::solveHb`):** Newton on the phasors at the kept mixes; the Jacobian is PAC's conversion
    matrix (`lptv`, now with per-sideband frequencies `om` and a kept set), so HB and PAC share one linearisation.
    Several tones fold into one artificial period (the frequency map: box or diamond). Each tick's residual comes
    from `acSystem`'s stamp with the sources off (`f`) and its charges (`q`, new: capacitors, inductor flux,
    junctions, OSDI's `Qout`). Sources' spectra: one tone samples any waveform that repeats at 1/f1; several take DC
    and undamped SIN. A step is scaled to move no node more than 1 V; failing that, the sources' AC part ramps in.
  - **Output:** the raw file's "HB Spectrum" (peak phasors, one-sided, equal-frequency mixes summed) and, for one
    tone, "HB Time" over its 2K+1 ticks.
  - **Checks:**
    - `tests/xyce_diff.py` now runs every Xyce `.HB.FD.prn` gold: 12 PASS (BJT common emitter, a PULSE-driven
      RTL inverter, diode circuits, the RC) to 2.3e-5 of each column's peak.
    - The refused ones: invert_hb* (MOS level 2 Meyer charges), gilbert_cell_hb (BJT excess phase), Xyce's diode
      LEVEL 2.
    - `test_engine_fixes`: the RC exact; a rectifier's harmonics 0..5 against its PSS (1.2e-4 V at 40 harmonics,
      4.5e-7 at 80); two tones 10k + 11k against one tone at their 1 kHz GCD (1.7e-7 V at 7 harmonics each,
      1e-9 at 13).
  - **Refused (explicit):** Meyer MOS (levels 1-3: no charge function), BJT excess phase, diode VP and
    self-heating, transmission lines, XSPICE, time-dependent B sources, switch hysteresis.
  - **ponytail:** dense DFTs and a direct solve (dense blocks per nonlinear entry). Two tones of 13 harmonics on
    8 unknowns take 11 s; FFT plus GMRES preconditioned by the block diagonal is the upgrade. No oscillator HB.
  - **Also:** ngspice's `V1 a 0 sin 0 1 1meg AC 1` (AC/DC after a parenthesis-less waveform) failed the parse; DC/AC
    now move ahead of the waveform.
  - **Matrix:** run_diff 1270 PASS / 0 FAIL / 8 ENGINE-UNSUPPORTED (cpu + "gpu"). This build has
    `TREESPICE_GPU=OFF`, so "gpu" runs the CPU fallback: no Dawn exists on this machine.
- **Update 2026-10-30 (Claude Code, branch `mac/mos1-limit`; PR #32 `mac/hb` merged by the owner): MOS limiting
  and the gmin ladder's KCL.** A scale baseline (memory `scale-assessment-2026-10-30`) found every MOS1 inverter
  chain of 9500 stages or more failing its `.op`; ngspice solves them.
  - **MOS limiting (`CircuitSim::mosLimit`):** ngspice mos1load's, for levels 1, 2, 3 and 6. vgs (vgd when reversed)
    by DEVfetlim about the last iteration's threshold, vds by DEVlimvds, the forward bulk junction by DEVpnjlim, each
    against the last iteration's limited values (`DeviceCharge::jv`). A solve starts at vgs = VTO, vds = 0,
    vbs = -1 (MODEINITJCT). The stamp is the companion at the limited point, as for diodes and BJTs. The limit state
    follows the junctions' (sync, reset, OFF held at 0 V); `mos_von_vdsat` (from mos1_charges) gives the threshold.
  - **KCL at every gmin step:** the audit now carries gmin stepping's node gmin (`stepGmin_`, device-internal nodes
    too), so a step must meet KCL like the final one. Relaxed to 1 A, steps were accepted short of their solutions
    and the ladder stalled at the chain's critical node gmin (~1.06 mS, where a period-2 pattern sets in down the
    chain).
  - **Checks:**
    - `test_engine_fixes`: fetlim and limvds against ngspice's by hand, plus a 9500-stage chain's `.op`, which fails
      without either change.
    - Sweep of chain lengths (`.op`): 9000-9500 and 10500-20000 converge in 2-6 s (ngspice 3-35 s). 9800, 10000 and
      50000 still fail at the critical gmin, where ngspice gets through (by its gmin ladder at <= 12000 stages,
      by source stepping above). There a step's outcome hangs on roundoff-level differences in the accepted
      points. ngspice's source stepping alone also stalls at 10000 (33.3357 %, ours at the same point).
  - **Tried and dropped:** ngspice's gillespie retry (re-solve at the last factor, 1 % cap) did not change these
    lengths. ITL2 for source steps (ngspice's) broke `qa2_ss_dc60` (our Newton needs more than 50 iterations there).
    A transient-OP start for a final Newton: this repo's transient stops after 1000 steps below 1e-11 s, and a 10000-stage
    chain's switching wave needs ps steps for ~20 ns.
  - **Found, not changed:** ngspice 4.7's DEVpnjlim compresses forward steps as vold + vt (2 + log(arg - 2)) and limits
    forward falls too; `pnjlim` here is SPICE3's vold + vt log(1 + arg). Changing it moves every diode/BJT deck.
  - **Matrix:** run_diff 1270 PASS / 0 FAIL / 8 ENGINE-UNSUPPORTED; Xyce 208 PASS / 0 FAIL (2 TIMEOUT, LTRA square-wave
    decks with 0.1 ps steps, no MOSFET); refcheck 39/39; cli_check 29/29; ctest 4/4.
- **Update 2026-11-01 (Claude Code, branch `mac/match`; PR #33 merged by the owner, #34 `mac/parallel` open): the
  diagonal matching on a supply rail.** A 1e5-stage BSIM4 chain spent 67 s of its DC in one `matchLargeDiagonal`
  (the plan's static pivoting, a Dijkstra per column). Each internal node beside the rail had its largest entry twice,
  in its own row and in the rail's, and on the tie the rail's row (index 0, matched) was popped first: the search then
  relaxed the rail's column (one entry per device) for every such node. The queue now orders (distance, matched,
  row): a free row first at equal distance. Any minimum-distance order keeps the matching maximum-product; on ties it
  may pick another one of equal product than before.
  - **Check:** `test_contraction_solver`: a 2e5-node rail (every node tied to node 0 by g alone) plans and solves in
    0.37 s; with the old order 282 s.
- **Update 2026-10-30 (Claude Code, branch `mac/parallel`; PR #33 `mac/mos1-limit` merged by the owner): the flat
  transient's serial passes.** The scale baseline (memory `scale-assessment-2026-10-30`) found 1 thread 15.0 s,
  14 threads 13.2 s on a 10000-stage BSIM4 chain, the workers idle most of the time. Profiled line by line
  (`-O3 -g`, `sample`): device bypass leaves the model ~3 % of the time; the rest was bookkeeping.
  - **WorkerPool:** claims chunks of n / (16 threads) indices; one atomic per index made 10 threads contend on one
    cache line, 2-3 ms an OSDI pass of 20k devices (12.0 -> 8.7 s alone).
  - **OSDI:** `BlockState::osdiInternals` counted once by instantiateOsdi (branchSlots summed it every call, 9 %);
    a bypassed device keeps its J (G + coef C) while its coef is the same (`osdiJCoef_`); `stampOsdi` stamps every
    device as one `MatrixConstructor::addRun` (fixed rows, columns and osdiJ_ indices, a per-entry non-zero mask so
    the pattern is the old one: the model's declared entries that stay 0 doubled the solve) and computes the right-hand
    sides in parallel, added in device order. LTE reads `osdiRefs_` instead of rebuilding the list.
  - **Contraction solver:** solveWithFactors' per-front rhs vectors and the solve's r, dx are per-thread buffers
    (malloc/free was a tenth of the solves).
  - **Results:** bit-identical to `main` (raw data) at 1 and 10 threads. 10000-stage BSIM4 chain (2e4 transistors),
    1 / 4 / 10 threads: 12.3 / 7.95 / 7.0 s (main 14.5 / 13.1 / 12.3; CPU time 20 s vs 51 s at 10). 100000 stages
    at 10 threads: 119 s (main 179 s), 5.4e5 transistor-steps/s, RSS unchanged (927 MiB).
  - **Tried and dropped:** pointer-hoisted compact G/C reads (no change: the cost is the cache misses), a parallel
    ordered gather in createCsr (no faster than the serial scatter).
  - **Next:** at 10 threads the linear solve is ~36 % of the main thread, half of it the refinement step (a second
    triangular solve and two residuals); then createCsr's serial scatter and the OSDI pass's cache misses (each
    instance's state is its own heap block).
  - **Checks:** `test_engine_fixes` "stamp runs": a run (one entry off, rows scaled) builds the same matrix as its
    stamps added one by one through createCsr, its cached pattern and assembleFast (fails with the mask ignored);
    parallelFor visits every index once. Matrix: run_diff 1270 PASS / 0 FAIL; Xyce 208 PASS / 0 FAIL (2 TIMEOUT,
    the LTRA square-wave decks, as on main); refcheck 39/39; cli_check 29/29; ctest 4/4.
- **Update 2026-11-01 (Claude Code, branch `mac/dc-assembly`; PRs #34 `mac/parallel` and #35 `mac/match` merged by
  the owner): the DC's matrix assembly.** After #35 a 1e5-stage BSIM4 chain's DC (and one step) took 32 s, a quarter
  of it in `assembleFast`: a binary search in the frozen pattern for every stamp, every Newton iteration.
  - `assembleFast` keeps each stamp's slot while the stamp sequence and the pattern are the same (patterns carry an
    id from `buildPattern`); a run's non-zero mask is read as it scatters (it flips as devices change region, and
    keying the slots on it missed most of the time). Both scatters (createCsr, assembleFast) walk the stamps in order
    as three plain loops (`forEachStamp`) instead of per-stamp branches.
  - **Results:** bit-identical. The 1e5-stage DC and one step: 31.9 -> 24.3 s. The 1e4-stage transient: unchanged.
  - **Check:** `test_engine_fixes` "stamp runs" now assembles through assembleFast's cached slots as the mask changes,
    and with a stamp outside the pattern; it fails if the scatter ignores the mask.
  - **Next in the DC:** the linear solve (~40 %: refinement, and a new plan whenever gmin stepping changes the
    pattern) and the OSDI evaluations.
- **Update 2026-11-04 (Claude Code, branch `mac/refine`; PR #36 merged by the owner): refinement in Newton.**
  A solve refined whenever its componentwise backward error was above 4 eps. That error grows with the circuit (first
  solves ~1e-16 at 60 stages, 1e-14 to 1e-13 at 1e4), so nearly every solve paid a second substitution and residual.
  It cost less than the earlier estimate: 0.93 s of a 15.5 s 1e4-stage transient on one thread.
  - `solveContraction` takes `refineAbove` (default 4 eps, unchanged for direct solves, AC, sensitivity and refcheck's
    2 eps bound). Plain Newton (transient, and the DC's first attempt) passes `kNewtonRefine` = KCL_RELTOL / 100 =
    1e-12. A poor solve is still refined: random test circuits' first solves reach 8e-6.
  - **Homotopy keeps full refinement:** once gmin or source stepping starts, solves refine to 4 eps. Relaxed there, the
    9500-stage MOS1 chain failed again (the critical-gmin edge). So hard DCs, such as a 1e5-stage BSIM4 chain's, gain
    nothing here.
  - **Tried and dropped:** 64 eps (the FP32 bound) skipped only 12 % of the refinement steps at 1e4 stages.
  - **Results (noisy machine; repeated, alternating):** 2e4 transistors, 1 thread 15.1-16.1 -> 14.4-14.8 s, 10 threads
    7.9-8.1 -> 7.2-7.8 s; 2e5 transistors, 10 threads 88-101 -> 82-84 s. Waveforms move by at most 1.4e-12 V and
    3e-9 A. The `.op` sweep over chain lengths passes and fails at the same lengths as main.
  - **Check:** `test_contraction_solver`: at 1e-12 a first solve at 1e-14 is left alone, the default refines it, and one
    at 1e-7 is still refined to within the bound (fails if refineAbove is ignored). Matrix: run_diff 1270 PASS / 0 FAIL;
    Xyce 208 PASS / 0 FAIL (2 TIMEOUT, the LTRA decks, as on main); refcheck 39/39; cli_check 29/29; ctest 4/4.
- **Update 2026-11-05 (Claude Code, branch `mac/osdi-layout`; PR #37 merged by the owner): a bypassed OSDI device's
  arithmetic.** The owner asked for the OSDI pass's memory layout. Measured, layout is not its cost: the instances and
  their states in one arena, in device order, gave identical results and ran 4 % slower on one thread, so the arena was
  dropped (sequential allocation already leaves them nearly contiguous).
  - **The cost:** the extrapolation f, q += G, C dv was a fifth of a one-thread BSIM4 transient, a dense L x L loop with
    a slot lookup and a branch per entry. It now walks only the model's declared entries (`Setup::entries`, by row then
    column), with dv computed once and each row's sums in registers (a variable `f[e.r] +=` was slower than the dense
    loop: a load and a store per entry). The working buffers are on the stack (L <= 32; a thread_local access costs more
    than a bypassed device's arithmetic), as are stampOsdi's terminal voltages.
  - **Results:** raw data bit-identical to main. 10000-stage BSIM4 chain, 1 / 4 / 10 threads: 13.2 / 7.7 / 6.7 s (main
    14.65 / 9.2 / 7.1). Matrix: run_diff 1270 PASS / 0 FAIL; Xyce 208 PASS / 0 FAIL (2 TIMEOUT, the LTRA decks, as on
    main); refcheck 39/39; cli_check 29/29; ctest 4/4.
- **Status of the plan:** Roadmap Phase 1 (Foundations) is done. See `Roadmap.md` →
  "⚙️ ENGINE FEATURE LIST & VERIFIED SUPPORT STATUS" (what works, by device/analysis, with ✅/⚠️/❌/🚫/❓)
  and "🎯 END-TO-END GOAL & ENGINE SCALE PLAN" (phases and gates).

```
0bce71c perf(engine): run independent contraction fronts on worker threads
a90e4af fix(engine): apply MOSFET channel-length modulation in the linear region
0b90505 feat(engine): MNA branch currents for V sources, inductors, E/F/H and K
a200bd7 feat(engine): tensor-contraction direct solver as the default linear solver
04d4b95 test: ngspice differential harness and engine waveform dump tool
1b7b760 fix(engine): working subcircuits — local node scoping and instance-aware solver
2d858fa docs(roadmap): add end-to-end SoC goal and phased engine scale plan
cada846 docs(roadmap): add verified engine feature list and support status
4e16c99 fix(engine): SPICE correctness — fail-closed convergence, parser, waveforms, E/G/J
fe2c077 chore: ignore graphify-out code-graph artifacts
```
`git log 97a0735..HEAD` has the full messages.
- **Update 2026-12-26 (Claude Code, branch `mac/sky130`, PR #41): what SkyWater 130's own files need.** `$` after a space or a comma starts a comment; `.options wnflag=1` picks a binned MOSFET's card
  by W/NF. **Deliberate divergence:** BSIM4's stress effect on mobility (`KU0` with `SA`, `SB`). ngspice 47 computes it and then writes the unstressed value over it (`b4*temp.c`, "low field mobility
  multiplier", in each of its BSIM4s), so there `SA` and `SB` move the threshold and the saturation velocity alone. Ours is Berkeley's equation (`test_engine_fixes`, against a hand calculation), and SkyWater's
  Liberty agrees with it: its inverter is within 3 % with it, 17 % off without. Do not compare decks with `SA` and `SB` against ngspice where `KU0` is not 0.

## 1. The owner's direction (do not drift from this)

- **Goal:** one application to design an SoC, connect RAM, run firmware on it and see the program's
  output, covering every step from schematic/RTL to sign-off.
- **Core bet: tensor contraction.** Simulating up to 10⁹ transistors on a local GPU via contraction
  and the parallelism superposition gives. Superposition holds *inside each Newton step* (the
  linearised system): child fronts contract independently and their Schur complements **add** into the
  parent. It does **not** parallelise across Newton iterations or timesteps.
- **Physics reality (measured):** M4 Pro, 26 GB unified memory. Flat SPICE-accurate 10⁹ devices does
  not fit (>150 GB). Billion-scale needs FastSPICE techniques on top of contraction: identical cells
  share tensors (isomorphism reuse), activity bypass, GPU-batched fronts. Firmware runs on RTL/gate
  models; SPICE is for the blocks that need it, co-simulated.
- The owner likes delegating focused, well-specified tasks to **Sonnet subagents**, and wants
  verification by **running** things (the ngspice harness), not by reading checklists.

## 2. Engine architecture as of now

```
SPICE text ──► SPICEParser (netlist/spice_parser.*) ──► TensorNetlist (netlist/circuit.h)
                 • local node scoping in .subckt, X expanded after parse (recursive)
                 • .model/.param/F-H control names resolved after the whole file
                 • unknown/unsupported cards = hard parse error (never silently dropped)
TensorNetlist ─► CircuitSim::solveDC / runTransient / solveAC / solveNoise (solvers/circuitsim_solver.cpp)
                 unknowns x = [N node voltages | B branch currents]   (systemSize())
                 per Newton iteration:
                   stampAllElements (physics/circuitsim.h)
                     ├─ SoA path (default): stampSoABlock = R, I, C, D, M, Q tensors
                     │    + stampUncovered = G (VCCS), J (JFET) from the netlist
                     ├─ AoS path (LEGACY_AOS, used by ai_api speculative runner)
                     └─ stampBranchSystem = V, L(+K), E, F, H  ◄─ ONE function for both paths
                   solveLinear(A, b) ─► contraction solver (math/contraction_solver.*)
                   kclExcess(...)   ─► audit residual beyond KCL_RELTOL·(|A||x|) (scale-aware)
                   checkConvergence (fail-closed on NaN)
Session API: engine_impl.cpp (ISimulationEngine): .op/.dc/.tran/.ac/.noise from the netlist cards
            (or DCConfigDTO / ACConfigDTO / TransientConfigDTO::uic)
GUI path:   compute/orchestration/driver/local_worker_driver.cpp → the same CircuitSim entry points
            (string parameters: stopTime, stepHint, uic, fStart/fStop/points, inputSource, outputNode)
AC/noise:   Y(jw) = G + jwC; G = the DC Jacobian at the OP without node gmin, C = capacitors + L/M on
            the branch rows; real 2N system [[G,-wC],[wC,G]] through the contraction solver; noise uses
            one adjoint solve per frequency (R^T, own plan) + ngspice Nintegrate for totals
```

Key invariants (each was a real bug when broken):
- **Stamps and the KCL audit must use the same formulas.** Branch elements guarantee it by construction
  (`buildBranchSystem` feeds both). Other devices: if you change a stamp, change
  `calculatePhysicalResiduals` (global AND instance sections) too.
- **Branch order:** all V sources, then inductors, then E, then H; each over the global block, then
  instances in `tensorizeNetlist` order (`branchSlots()`). History updates walk the same order.
- **Outputs are node voltages only:** `SolverStep::nodeVoltages` is truncated to N. The full x lives in
  `CircuitSim::lastSolution_` (seeds transient Newton and sensitivity).
- **Waveforms:** a single `waveformValue()` (netlist/circuit.h) is used by parser, stamps and audit.
- **Junction exponent cap:** `PhysicsConstants::JUNCTION_EXP_ARG_MAX = 50`, shared by every diode/BJT
  kernel and `pnjlim` (keep them in sync).
- **Device parameters:** `mosfetModel()` (circuit.h) and `mosfetKernelParams()/bjtKernelParams()`
  (circuitsim.h) are the one definition for tensorize, both KCL audits and noise.
- **Responses fail closed:** `SimulationResponseDTO::success/converged` default to false.
- **Contraction solver:** plan once per sparsity pattern (MC64-style matching → hubs to root → nested
  dissection → fronts grouped in levels); factor every iteration (assemble from CSR, add children,
  threshold partial pivoting u = 0.01, delayed pivots to parent); solve + iterative refinement. Levels run
  on `std::thread` workers (deterministic). It is the only linear solver.

## 3. How to build and verify (run all of these after any engine change)

TreeSPICE is its own repository (Seshak-code/TreeSPICE). OpenVLSI mounts it as the git submodule
`acutesim_engine/`. Engine work happens here: commit and push in TreeSPICE, then bump the submodule
pointer in OpenVLSI and run its integration suites there.

```bash
cmake -S . -B build && cmake --build build -j10
ctest --test-dir build      # test_engine_fixes, test_contraction_solver, test_convergence_engine, test_transient_session
python3 tests/ngspice_diff/run_diff.py   # ~2 min; needs ngspice (brew install ngspice)
python3 tests/cli_check.py              # the treespice CLI
python3 tests/xyce_diff.py              # 0 FAIL expected; needs datasets/xyce
python3 tests/ibmpg_diff.py -k ibmpg2   # needs datasets/ibmpg
~/eda/venv-refcheck/bin/python tests/refcheck/refcheck.py --build build   # SymPy/mpmath exact references; [dae solver device]
```
Integration suites that need the app layers stay in OpenVLSI: run them there with the submodule at the
new commit. They include test_regression (the CI gate, run from the CuteApp root),
test_engine_parity, test_hierarchy_headless, test_std_cells, test_soa_bridge, test_physics_kernels,
test_headless_orchestrator, test_analysis_registry, test_determinism_xclient, test_veriloga_roundtrip,
test_parallel_monte_carlo, test_driver_swap, test_flow and test_simulation.

- `tests/test_engine_fixes.cpp` = one regression check per fix (analytic/hand-derived references,
  CPU and GPU modes). Add a check there for every engine fix.
- `build/acutesim_engine_dump <netlist> <cpu|gpu> <dc|tran|ac|noise|pz|sens|tf> [step stop]` prints
  machine-readable waveforms (node order = first appearance, subckt bodies excluded).
- **Golden DB updates:** never accept `--update` wholesale. Run it in a scratch copy, splice only the
  entries whose change you have derived physically, and say why in the commit (see commits
  `4e16c99`-series diode entry and `0b90505`).

## 4. Task 1 — GUI large-design performance (`NetlistCompiler::compile`)

**What is known (verified):**
- `NetlistCompiler::compile()` (`acutesim_engine/infrastructure/netlist_compiler.cpp`, ctx overload in
  `netlist_compiler_ctx.cpp`) runs: tensorize → GraphPartitioner → FactorGraph → **TreewidthAnalyzer
  (Min-Fill, hash-set elimination, ~quadratic: 100+ s at 10⁴ nodes)** → TNCompiler. The WebGPU upload
  used to call it on every solve; that call was replaced by `tensorizeNetlist()` (commit `a200bd7`).
- Since `0b90505` the solver no longer reads `tnAnalysis` / `tnProgram` / `partitions`. The only
  remaining reader is `WebGPUSolver`'s legacy contraction path (`renderGraph`), itself unused by `solveDC`.
- Callers of `compile()`: `compute/orchestration/batch_runner.cpp` (once per sweep point),
  `tests/test_hierarchy_headless.cpp`, `tests/test_hierarchy_gui.cpp`, `tests/test_virtuoso_parity.cpp`.
- **Correction to the previous session's summary:** the GUI's normal path
  (`LocalWorkerDriver` → `BatchExecutionEngine` → `CircuitSim::solveDC/stepTransient`) does **not**
  call `compile()`. `gui/analysis/parametric_sweep_dialog.h` includes `batch_runner.h` but no GUI code
  was found instantiating `BatchRunner`. So the "GUI compile slowdown" may not be what users hit.

**Do this:**
1. Measure first. Drive the real app path headlessly with a generated 10⁴–10⁵-node netlist (grids:
   see `Roadmap` measurements; generator = a few lines of Python) through `LocalWorkerDriver` and profile
   (`sample <pid>` on macOS). Find where time actually goes (schematic→netlist conversion, design DB,
   `BatchExecutionEngine`, Dawn/GPU context start-up ~0.5–1 s even in CPU mode, …). Fix what dominates.
2. Make `compile()` cheap regardless: drop or lazily compute the stages nobody consumes
   (factor graph, Min-Fill, TN compile, partitioning). Check each consumer with grep before removing;
   keep `tensors`, metadata, `structural_`, interface pins. Expected: `test_hierarchy_headless` (97) still
   passes; compile of a 10⁴-node netlist drops from minutes to ~ms.
3. Decide (ask the owner) whether to delete the now-dead legacy stack: `sparse_lu.cpp` (dense),
   `contraction_executor`, `schur_solver`, `mpo_builder`, `tn_compiler`, `treewidth_analyzer`,
   `factor_graph`, the WebGPU hybrid NR loop. They have tests of their own; deletion is a scope call.
- **Gate:** a 10⁴-node design runs DC end-to-end through the app path in < 1 s; batch sweeps do not
  re-run quadratic analysis per point.
- **Done (measured, 100×100 / 316×316 resistor grids through `LocalWorkerDriver`):** the GUI path never
  called `compile()`; the real cost was `TensorBlock::computeTopologyHash` (std::map BFS, run in the
  parser AND in `solveDC`: ~1.5 s of a 2 s solve at 10⁵ nodes). `canonicalRelabel` is now linear and
  bit-identical (20k random graphs + pinned value in `test_engine_fixes`). `compile()` no longer runs
  partitioner / FactorGraph / Min-Fill / TN compile (no readers): minutes → 0.5 ms at 10⁴, 7 ms at 10⁵.
  10⁴ DC job 419 → 213 ms; 10⁵ 4.95 → 2.1 s (generate 1.0 s + parse 1.4 s remain; `build/` is a **Debug**
  build, so orchestration/compute code is -O0 — only the engine forces -O3). The Verilog-A preview dock
  (highlighted, GUI thread, 0.6 s per 2.5 MB) now shows the first 256 KB only.
  Found + fixed on the way: the CSR pattern cache was keyed on the canonical hash (ignores sources and
  node numbering) and `assembleFast` silently dropped stamps outside the pattern — a reused `CircuitSim`
  returned 0 V for a moved source. The pattern now self-validates.
  Step 3 done (owner: "no tech debt"): deleted sparse_lu, Schur, MPO/TN compiler/executor, treewidth,
  factor graph, partitioner, contraction tree/render graph, bond-dimension profiler, Metal/WebGPU
  solvers + shaders, NetlistCompiler/CompiledTensorBlock/BatchRunner (GUI keeps `SweepParameter`),
  SuperpositionSolver, StagedDispatcher, QuickAnalysis, the unused engine Verilog-A compiler, orphan
  headers, stale generated protobuf copies, dead CircuitSim members, and their tests.

## 5. Task 2 — Roadmap Phase 2 (Analysis parity)

From `Roadmap.md` Phase 2, with pointers:
1. **DC operating point as transient initial state.** Today transient always starts from zero state even
   without `uic` (`engine_impl.cpp` solves DC only as a gate; `stepTransient` history starts empty).
   Seed capacitor voltages / inductor currents from the DC solution unless `uic`; honour `.ic`.
   Add `uic`/IC to the DTO (`engine_api/simulation_dto.h`) so the GUI path can request it.
2. **Breakpoints** at PULSE corners (and SIN start/delay): the step controller must land on them
   (`waveformValue` has a `ponytail:` note). Square-wave integrator (#17) converges only first-order now.
3. **`.dc` sweeps** in the parser/session (the ngspice harness emulates them today).
4. **AC + noise through `ISimulationEngine`.** `SessionImpl::runAC` currently returns a DC result
   labelled AC 🚫; `runNoise` aliases it. The GUI path has a real `ACSolver::solveAC`
   (`solvers/ac_solver.h`, unverified). It is voltage-only (Norton sources): it must get the same MNA
   branch-current treatment, then be wired to the session and checked against ngspice (`.ac` netlists
   `aac_05..09` already in the harness, currently SKIPPED).
5. **One transient loop** shared by `SessionImpl::dispatch_tran_internal` and
   `LocalWorkerDriver` (the latter has fixed step, stops at first failure, no UIC).
- **Gate:** every analysis in the feature list ✅ against ngspice (extend `run_diff.py` to `.ac`).
- **Done:** items 1, 2, 5. `CircuitSim::runTransient` is the one loop (session, `LocalWorkerDriver`, Fourier):
  DC bias seeds C/L history (`seedReactiveHistory`) unless UIC; `.ic V(n)=v` is forced through 1e10 S
  during the bias (SPICE3) or is the initial state with UIC; C/L `IC=` honoured with UIC (inductor junk
  params are now an error); `TransientConfigDTO::uic`; GUI honours `stepHint`. Steps land on PULSE corners
  and SIN delay (`nextBreakpoint()` beside `waveformValue()`). Removed the automatic TRAP→GEAR_2 "ringing"
  switch: every GEAR_2 formula is constant-step BDF2 and the switch fired while h changed, injecting jumps
  (`ponytail:` note at the old site). Harness: x_rc_pulse 51.7 → 0.36 mV, hier_rc_ladder_pulse 82.8 → 1.3 mV,
  aac_17 square integrator 3.7 → 0.08 mV; new netlists x_rc_dcop_step, x_rl_dcop_step, x_elem_ic_uic,
  x_dotic_bias. Item 4 note: `ACSolver` reuses the DC pattern via `assembleFast` — pass the `complete`
  flag there too, or AC-only stamps are dropped silently. (Moot now: the old ACSolver was deleted.)
- **Done:** items 3 and 4. `.dc` native (parser + `DCConfigDTO`, harness no longer emulates it).
  AC/noise as in §2, `.ac`/`.noise` cards, `ACConfigDTO`, `NoiseResultDTO`; the GUI driver's AC (which
  never excited the circuit and ignored the corner) and NOISE (an AC alias) now use the same solver.
  The old ACSolver (its own device physics, hard-coded MOSFET params, Norton sources, no E/F/G/H/K or
  subcircuits) and PZ (fabricated poles) were deleted; TF rebuilt on `solveAC`. Harness gained 5 AC +
  4 noise comparisons (aac_05..09 had a SPICE2 stray `sin`, removed).
- **Also fixed on the way:** fail-open response defaults; LocalWorkerDriver simulating an empty netlist
  for non-Verilog-A sources; GUI Monte Carlo always running 10 samples (`numRuns` vs `sampleCount`);
  UIC unreachable on batch runs; instance KCL audit using hard-coded MOSFET params / unclamped diodes;
  three tests that passed vacuously (JSON netlists, overwritten payload, a race).

## 6. Known issues / backlog (not yet fixed)

- ~~Junction gmin~~ **FIXED 2026-10-12 (Cline):** gmin now sits across each junction
  (device models + SoA kernels, both audits) instead of node-to-ground; the node gmin
  is dropped at convergence. `aac_10_bridge` passes. Details: `ENGINE_HANDOFF.md` §0.
- ~~Temperature~~ **FIXED 2026-10-15:** Vt is kT/q at 300.15 K (`V_THERMAL_NOM`, scaled by T/300.15);
  OSDI gets the ambient temperature; the harness no longer runs ngspice at 26.83 °C.
- Session Monte Carlo: `mcSeed` never applied (every run identical) 🚫; the driver path works. `test_headless_orchestrator` has 3
  pre-existing failures (DTO default `success`, two MC result counts) — verified identical at baseline.
- Hard nonlinear DC: plain-Newton-first costs extra iterations (Darlington 35 → ~115); consider a lower
  iteration cap on the direct attempt.
- BJT: bias-dependent base resistance (IRB, RBM != RB), excess phase (PTF), flicker noise (KF), temperature
  coefficients away from TNOM: explicit errors or no effect. JFET AREA, EXP/PWL/SFFM/AM, T lines: explicit errors.
- `.options`: only `gminsteps` and `scale` are read (`temp`/`tnom` are errors), the rest ignored; `.temp` is an
  error (the circuit always runs at 27 C); `m=` on a subcircuit instance is an
  error (ngspice scales every device inside). Errors inside `.lib` files carry the `.lib` card's line.
- Junction-cap shortcut and other simplifications are marked `ponytail:` in code (grep for it).
- `treespice` (cli/engine_cli_main.cpp): `.print`/`.save`/`.probe` select columns; `.plot` is still ignored. `.meas` (tran/dc/ac;
  infrastructure/measure.cpp) prints `name = value` and fills `SimulationResponseDTO::measures`; the engine's transient
  has no t=0 point, so FIND AT=0 fails. `.step` (param, temp, V/I/R; ngspice 47 has none) reruns the analysis per value
  via `SimulationRequestDTO::stepValues`, one block/raw plot per step; model-parameter steps and `.step` with `.noise` are
  errors. Device terminal currents (`i(r1)`, `@m1[id]`) are errors. Raw output of `.noise` and `.four` is not supported.

## 7. Gotchas learned the hard way

- **Qt macros:** never name engine identifiers `slots`, `signals`, `emit`, `foreach` — engine headers are
  compiled into Qt targets (`test_std_cells` broke on a local `slots`).
- **Stale binaries:** `cmake --build build --target <x>` before trusting a result; a stale CLI once
  showed the pre-fix dense solver. New targets need `cmake -S . -B build -DFETCHCONTENT_UPDATES_DISCONNECTED=ON`.
- **macOS `sed` has no `\b`:** use `perl -pi -e`.
- **SPICE line 1 is the title** — test netlists need a title line or the first element vanishes.
- **No `-ffast-math`** (it deletes NaN checks; CLAUDE.md requires `-fno-fast-math`).
- **Absolute tolerances lie at stiff nodes:** use the scale-aware metrics (`kclExcess`, backward error),
  and justify any tolerance change in the commit.
- `graphify-out/` (code graph: `graphify update .`) is git-ignored; regenerate as needed.
- Commits: conventional prefix, explain *why*, end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
