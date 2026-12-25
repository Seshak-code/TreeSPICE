/**
 * circuitsim_solver.cpp
 *
 * Implementation of CircuitSim solver methods:
 * - solveDC: DC Operating Point Analysis (Newton-Raphson)
 * - stepTransient: Transient Analysis (Adaptive Time-Stepping)
 *
 * Extracted from circuitsim.h for modularity.
 *
 * Phase 1 Hardening: Refactored for NASA-style safety.
 */

#include <sstream>

#include "../math/pole_zero.h"
#include "../physics/circuitsim.h"
#include "../physics/device_physics.h"
#include "../physics/physics_constants.h"
#include "../solvers/convergence_engine.h"
#if !defined(__EMSCRIPTEN__) && defined(ACUTESIM_HAS_DAWN_NATIVE)
#include "gpu_context_manager.h"
#endif

// Matches SPICE3's dt_init = tstep/100: divides the first transient step into
// 100 internal Backward Euler micro-steps for cold-start accuracy.
static constexpr int COLD_START_SUBSTEPS = 100;

// =============================================================================
// MAIN SOLVER METHODS
// =============================================================================

static std::string lower(std::string s) {
  for (auto &c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

SolverStep CircuitSim::solveDC(TensorNetlist &netlist) {
  if (netlist.numGlobalNodes == 0)
    return {0.0, {}, {0, 0.0, true}, 0};
  forEachSwitch(netlist, [&](const SwitchRef &w, const std::array<int, 2> &) { *w.on = *w.prev; });

  // GPU mode currently solves on the CPU path: the former WebGPU "hybrid" loop
  // stamped and solved on the CPU anyway with its own copy of the device
  // physics (voltage-only, no branch currents). Phase 4 replaces it with GPU
  // device evaluation + batched front contraction.

  // .nodeset (ngspice): a first solve holds the nodes at their values (1e10 S, as .ic does), then the
  // circuit is solved from that point with them released. Only a cold start: a .dc sweep's later points
  // continue from the previous one.
  if (!netlist.nodeSets.empty() && prevVoltages_.empty()) {
    TensorNetlist held = netlist;
    held.nodeSets.clear();
    for (const auto &[n, v] : netlist.nodeSets) {
      held.addResistor(n, 0, 1e-10);
      held.addCurrentSource(0, n, v * 1e10);
    }
    if (solveDC(held).stats.converged) prevVoltages_ = lastSolution_;
  }
  // OFF devices (D, Q, J; ngspice INITFIX): a first solve holds their junctions at 0 V, then the circuit is solved
  // from there with them released from 0 V (INITFLOAT), which decides a latch's state. Only a cold start.
  // ngspice 47 gets there only when its first Newton converges: on a latch it often fails and its gmin stepping,
  // which ignores OFF, settles where the circuit's asymmetry leans (or on the metastable point).
  bool offReleased = false;
  if (!offHold_ && prevVoltages_.empty()) {
    bool anyOff = false;
    forEachJunction(netlist, [&](const Junction &j) { anyOff |= j.d ? j.d->off : j.f ? j.f->off : j.q->off; });
    forEachMosfet(netlist, [&](const Mosfet &m, const std::array<int, 4> &, const BlockState::DeviceCharge *) { anyOff |= m.off; });
    if (anyOff) {
      struct Hold { bool &f; ~Hold() { f = false; } } hold{offHold_};
      offHold_ = true;
      if (solveDC(netlist).stats.converged) { prevVoltages_ = lastSolution_; offReleased = true; }
    }
  }

  struct RestoreSources { double &f; ~RestoreSources() { f = 1.0; } } restoreSources{srcFact_};
  osdiFatal_.clear();
  osdiNonFinite_.clear();

  // Ensure topology hash is fresh
  netlist.globalBlock.computeTopologyHash();

  // Initialize SoA Block for this solve
  soaBlock = tensorizeNetlist(netlist);

  // Unknowns: node voltages then MNA branch currents (V, L, E, H)
  const int nTot = systemSize(netlist);
  std::vector<double> voltageEstimate(nTot, 0.0);

  // Start: the last converged operating point when there is one (a .dc sweep's
  // previous point; ngspice continues from it with its junction-limiting state),
  // else all zeros, as ngspice. A heuristic seed (sources' values on their nodes,
  // 0.6 V anodes, mid-rail current-source nodes, Vbe ladders) put cross-coupled
  // latches on their metastable midpoint (QA3 BUG-5; 7 more IHP flip-flops matched
  // ngspice without it, and nothing needed it).
  const std::vector<double> coldSeed(nTot, 0.0);
  const bool warm = !prevVoltages_.empty() && prevVoltages_.size() == voltageEstimate.size();
  voltageEstimate = warm ? prevVoltages_ : coldSeed;
  if (warm) syncJunctionLimits(netlist, voltageEstimate);
  else resetJunctionLimits(netlist);  // first iteration: junctions at vcrit (ngspice MODEINITJCT)
  if (offReleased)  // limiting continues from the held 0 V, not from the node voltages
    forEachJunction(netlist, [&](const Junction &j) {
      if (j.st && (j.d ? j.d->off : j.f ? j.f->off : j.q->off)) j.st->jv[0] = j.st->jv[1] = 0.0;
    });
  if (offReleased)
    forEachMosfet(netlist, [&](const Mosfet &m, const std::array<int, 4> &, const BlockState::DeviceCharge *st) {
      if (auto *s = const_cast<BlockState::DeviceCharge *>(st); s && m.off) std::fill(s->jv, s->jv + 3, 0.0);
    });

  bool converged = false;
  int total_iterations = 0;
  double final_kcl_error = 0.0;
  bool singularMatrixDetected = false;
  int singularRow = -1;  // unknown with no pivot (ngspice: "singular matrix: check node N")
  std::vector<ConvergenceStep> convergenceHistory;
  // Phase 2.9: Numerical Intelligence state
  bool stagnationDetected = false;
  bool divergenceDetected = false;
  bool rankDeficientDetected = false;
  int rankDeficientRow = -1;
  double smallestPivotOverall = 1e300;
  RegularizationInfo regulInfo;

  // SPICE order: plain Newton with NO node gmin first (junction GMIN in the
  // device models keeps floating junction nodes referenced, like ngspice — a
  // node-to-ground leak settles them differently: aac_10_bridge). Only if that
  // fails, ngspice's dynamic gmin stepping (cktop.c dynamic_gmin): node gmin from
  // 1e-3 down to 1e-12, the step factor grown after easy steps and shrunk after
  // hard ones, and a failed step restarts from the last good solution with a
  // smaller decrement; then a final plain Newton at gmin = 0. The fixed ladder it
  // replaces gave up at the first failed step, so long inverter chains (>= 50
  // stages), which ngspice solves this way, never converged.
  applyOptions(netlist.environment);
  const int ITL1 = itl1_;                 // ngspice: plain/final DC Newton limit
  const int ITL2 = itl2_;                 // ngspice: per gmin step (50)
  constexpr double GMIN_FACTOR = 10.0;
  const double GMIN_TARGET = gmin_ > 0.0 ? gmin_ : 1e-12;  // the ladder's end; gmin=0 still ends it
  double gmin_factor = 0.0;               // current node gmin (0 = plain Newton)
  double stepFactor = GMIN_FACTOR, oldGmin = 1e-2;
  bool finalStep = true, gminSteppingUsed = false;
  // Source stepping (ngspice gillespie_src), when gmin stepping fails too: all
  // independent sources scaled by srcFact_ from 0 up to 1, the increment grown
  // after easy steps, cut tenfold after a failed one (from the last good point).
  bool sourceSteppingUsed = false;
  // A node with no DC path (a floating gate, a capacitor-only node) leaves the
  // final gmin = 0 solve singular. ngspice 47 then runs its transient OP: from all
  // nodes at 0 V and every capacitor uncharged, sources applied, to steady state,
  // so such a node keeps zero net charge (a capacitive divider decides it).
  bool finalSingular = false, floatingNodes = false;
  double lastPivot = std::numeric_limits<double>::infinity();  // of the latest solve
  int lastPivotRow = -1;
  double srcConv = 0.0, srcRaise = 1e-3;
  const std::vector<double> &seededGuess = coldSeed;  // gmin stepping restarts cold
  std::vector<double> lastGood;
  for (int si = 0; si < 1000; ++si) {  // ponytail: hard cap; ngspice has none (factor -> 1 ends it)
    bool gmin_converged = false;

    // Phase 2.9: Track regularization
    if (gmin_factor > 0.0) {
      regulInfo.applied = true;
      regulInfo.gminValue = gmin_factor;
      regulInfo.injections = static_cast<uint32_t>(netlist.numGlobalNodes);
    }

    int iteration = 0; // Declare outside loop for scope access
    for (; iteration < (finalStep ? ITL1 : ITL2); ++iteration) {
      // Unified Stamping (Phase 1: Structural Abstraction)
      scheduler.schedule(netlist);
      matrixBuilder.clear();
      matrixBuilder.setDimensions(nTot, nTot);
      rhsVector.assign(nTot, 0.0);

      swForce_ = cmFresh_ = iteration == 0;
      stepGmin_ = gmin_factor;
      stampAllElements(netlist, 0.0, voltageEstimate, 0.0);
      swForce_ = false;
      cmFresh_ = true;
      addDiagonalConditioning(netlist.numGlobalNodes, gmin_factor);
      if (gmin_factor > 0.0) {  // device-internal nodes are nodes too (ngspice CKTdiagGmin)
        int totalRows = 0;
        for (const auto &sl : branchSlots(netlist, totalRows))
          for (int r = sl.dev, e = sl.dev + deviceInternals(*sl.blk, *sl.st); r < e; ++r)
            matrixBuilder.add(r, r, gmin_factor);
      }

      // Sparse Merge (D5): Use cached pattern for O(N) assembly on iterations >
      // 0
      Csr_matrix matrix;
      bool patternValid = false;
      if (cachedPattern_ && cachedPattern_->rows == nTot)
        matrix = matrixBuilder.assembleFast(*cachedPattern_, &patternValid);
      if (!patternValid) {
        cachedPattern_ =
            std::make_unique<CachedCsrPattern>(matrixBuilder.buildPattern());
        matrix = matrixBuilder.createCsr();

        // Topology changed: drop history tied to the old unknown vector
        prevVoltages_.clear();
      }

      // Plain Newton as a transient's; the homotopy keeps full refinement: a chain's ladder near its critical gmin,
      // where the Jacobian is nearly singular, lands elsewhere without it (9500 MOS1 stages then failed)
      SolverResult result = gminSteppingUsed || sourceSteppingUsed ? solveLinear(matrix, rhsVector)
                                                                   : solveLinear(matrix, rhsVector, kNewtonRefine);
      lastPivot = result.smallestPivot;
      lastPivotRow = result.rankDeficientRow;
      // Phase 2.9: Capture pivot diagnostics from LU
      if (result.smallestPivot < smallestPivotOverall) {
        smallestPivotOverall = result.smallestPivot;
        rankDeficientRow = result.rankDeficientRow;
      }
      if (result.rankDeficient) rankDeficientDetected = true;

      if (!result.converged) {
        // Matrix is singular - circuit topology error or floating node (reported
        // in error_detail if the solve fails; homotopy steps may hit it and recover)
        final_kcl_error = 1e9; // Flag as bad residual
        singularMatrixDetected = true;
        singularRow = result.rankDeficientRow;
        if (finalStep && gminSteppingUsed && !sourceSteppingUsed) finalSingular = true;
        // If singular, retrying with same Jacobian won't help. Abort this GMIN
        // step.
        total_iterations += iteration + 1;
        break;
      }

      std::vector<double> v_new = result.solution;
      if (!std::all_of(v_new.begin(), v_new.end(), [](double v) { return std::isfinite(v); })) {
        final_kcl_error = 1e9;  // a non-finite update is a failed step, never zeroed into a "solution"
        total_iterations += iteration + 1;
        break;
      }


      // Check 1 + 2: Voltage Convergence AND Physical KCL Accuracy
      double kcl_error = kclExcess(netlist, v_new, matrix);

      // No residual-based damping (ngspice has none): the residual is measured at
      // the raw node voltages, where junction exponentials are not limited, so
      // damping on it fought the device-local junction limiting. Without it a cold
      // 60-stage RTL chain converges in 37 iterations instead of 131.
      // Record convergence step for diagnostics
      {
        ConvergenceStep cs;
        cs.iteration = iteration;
        cs.residualNorm = kcl_error;
        cs.dampingFactor = 1.0;  // full Newton steps
        cs.linearSolverResidual = result.finalResidual; // Phase 2.9

        // Compute max voltage delta
        double maxDelta = 0.0;
        for (size_t i = 0; i < v_new.size(); ++i) {
          double d = std::abs(v_new[i] - voltageEstimate[i]);
          if (d > maxDelta)
            maxDelta = d;
        }
        cs.maxVoltageDelta = maxDelta;
        cs.worstNode = ConvergenceEngine::findWorstNode(std::vector<double>(
            v_new.size(), kcl_error)); // Simplified; worst node from residual
        convergenceHistory.push_back(cs);
      }

      // Phase 2.9: Stagnation and divergence detection
      {
        // Stagnation: residual plateaued but not converged
        if (iteration > 0 && std::abs(final_kcl_error - kcl_error) < 1e-15 &&
            kcl_error > abstol_) {
          stagnationDetected = true;
        }
        // Divergence: last 3 iterations show monotonic increase
        size_t sz = convergenceHistory.size();
        if (sz >= 3) {
          if (convergenceHistory[sz - 1].residualNorm >
                  convergenceHistory[sz - 2].residualNorm &&
              convergenceHistory[sz - 2].residualNorm >
                  convergenceHistory[sz - 3].residualNorm) {
            divergenceDetected = true;
          }
        }
      }

      final_kcl_error = kcl_error; // Store for next iteration comparison

      // KCL holds at every gmin step too (the audit carries the step's gmin): like ngspice's
      // device convergence tests, a step is not converged on a small update alone. Relaxed
      // (to 1 A), a 9500-stage MOS1 chain's steps were accepted short of their solutions and
      // the ladder stalled at the chain's critical gmin.
      if (checkConvergence(v_new, voltageEstimate, kcl_error, abstol_)) {
        voltageEstimate = v_new;
        gmin_converged = true;
        total_iterations += iteration + 1;
        break;
      }

      voltageEstimate = v_new;
    }

    if (!osdiFatal_.empty()) break;  // a fatal model error does not go away with homotopy
    // If we finished the loop without converging, accumulate iterations
    if (!gmin_converged) {
      total_iterations += iteration + 1;
    }

    if (sourceSteppingUsed) {
      if (gmin_converged) {
        lastGood = voltageEstimate;
        srcConv = srcFact_;
        if (srcConv >= 1.0) { converged = true; break; }
        if (iteration + 1 <= ITL2 / 4) srcRaise *= 1.5;
        if (iteration + 1 > 3 * ITL2 / 4) srcRaise *= 0.5;
      } else {
        if (srcFact_ == 0.0 || srcRaise < 1e-7) break;  // zero sources fail, or the ramp stalled
        srcRaise /= 10.0;
        voltageEstimate = lastGood;
        syncJunctionLimits(netlist, voltageEstimate);
      }
      srcFact_ = std::min(1.0, srcConv + srcRaise);
      continue;
    }
    // Only a gmin = 0 solve marks the simulation as converged
    if (finalStep && gmin_converged) {
      converged = true;
      break;
    }
    if (finalStep && (gminSteppingUsed || !netlist.environment.gmin_stepping)) {  // gmin stepping failed (or off): sources from zero
      sourceSteppingUsed = true;
      std::cerr << "Note: starting source stepping\n";  // as ngspice
      srcFact_ = 0.0;
      voltageEstimate = lastGood = std::vector<double>(nTot, 0.0);
      resetJunctionLimits(netlist);
      stagnationDetected = divergenceDetected = false;
      continue;
    }

    if (!gminSteppingUsed) {  // direct attempt failed: start from the seed
      gminSteppingUsed = true;
      voltageEstimate = lastGood = seededGuess;
      resetJunctionLimits(netlist);  // ngspice dynamic_gmin starts in MODEINITJCT
      stagnationDetected = divergenceDetected = false;
      gmin_factor = oldGmin / stepFactor;
    } else if (gmin_converged) {
      const int iters = iteration + 1;
      lastGood = voltageEstimate;
      if (gmin_factor <= GMIN_TARGET) {
        gmin_factor = 0.0;
      } else {
        if (iters <= ITL2 / 4) stepFactor = std::min(stepFactor * std::sqrt(stepFactor), GMIN_FACTOR);
        if (iters > 3 * ITL2 / 4) stepFactor = std::sqrt(stepFactor);
        oldGmin = gmin_factor;
        if (gmin_factor < stepFactor * GMIN_TARGET) {
          stepFactor = gmin_factor / GMIN_TARGET;
          gmin_factor = GMIN_TARGET;
        } else {
          gmin_factor /= stepFactor;
        }
      }
    } else if (stepFactor < 1.00005) {
      gmin_factor = 0.0;  // ladder failed: ngspice still tries the final solve
    } else {              // back off: smaller decrement from the last good point
      stepFactor = std::sqrt(std::sqrt(stepFactor));
      gmin_factor = oldGmin / stepFactor;
      voltageEstimate = lastGood;
      syncJunctionLimits(netlist, voltageEstimate);
    }
    finalStep = gmin_factor == 0.0;
  } // End GMIN stepping loop
  stepGmin_ = 0.0;  // the audits below and the transient OP's carry no stepping gmin

  // A DC solution needs a sound final factorization. Newton may cross near-singular
  // iterates (a 100-stage RTL chain's source-stepping start has 1e-92 pivots and converges),
  // but an answer factored through a pivot at or below ngspice's PIVTOL is no solution: a
  // floating network with a current forced into it, split over fronts, left a 1e-18
  // rounding residue and "converged" at 1e15 V (BUG-6: chains, stars, grids).
  if (converged && !(lastPivot > PhysicsConstants::PIVTOL)) {
    converged = false;
    singularMatrixDetected = true;
    singularRow = lastPivotRow;
  }

  bool anySwitch = false;
  forEachSwitch(netlist, [&](const SwitchRef &, const std::array<int, 2> &) { anySwitch = true; });
  if (!converged && (finalSingular || anySwitch)) {  // ngspice: a switch circuit without a DC state falls back to its transient OP
    // ngspice's defaults: 100 ns steps to 10 us (optran ... 100n 10u)
    srcFact_ = 1.0;  // source stepping may have left the sources scaled down
    TensorNetlist pseudo = netlist;
    // ngspice keeps a node gmin during its transient OP: a node with no capacitance
    // either (an isolated MOS1 gate) would leave even the transient singular.
    struct GminOn { double &g; ~GminOn() { g = 0.0; } } gminOn{ptranGmin_};
    ptranGmin_ = gmin_;
    if (runTransient(pseudo, 100e-9, 10e-6, /*uic=*/true, [](const SolverStep &) { return true; }).empty()) {
      voltageEstimate = lastSolution_;
      voltageEstimate.resize(nTot, 0.0);
      // As ngspice 47: the 10 us value is the operating point, settled or not (1 mA into a
      // 1 uF cap-only node gives I*10us/C = 0.01 V there too; a floating node behind a 1 ms
      // RC is mid-charge). BUG-7 asked for "singular" here; ngspice does not say that.
      converged = floatingNodes = true;
    }
  }

  // Phase 2.9: Final per-node residual for RMS + worst-node tracking
  std::vector<double> perNodeResiduals;
  final_kcl_error =
      calculatePhysicalResiduals(netlist, voltageEstimate, perNodeResiduals);
  perNodeResiduals.resize(netlist.numGlobalNodes);  // worst NODE (not branch row)

  // Compute RMS and worst node
  double rmsResidual = 0.0;
  uint32_t worstNodeIndex = 0;
  double worstNodeVoltage = 0.0;
  if (!perNodeResiduals.empty()) {
    double sumSq = 0.0;
    double maxAbs = 0.0;
    for (size_t i = 0; i < perNodeResiduals.size(); ++i) {
      double v = std::abs(perNodeResiduals[i]);
      sumSq += v * v;
      if (v > maxAbs) {
        maxAbs = v;
        worstNodeIndex = static_cast<uint32_t>(i + 1); // 1-based
        worstNodeVoltage =
            (i < voltageEstimate.size()) ? voltageEstimate[i] : 0.0;
      }
    }
    rmsResidual =
        std::sqrt(sumSq / static_cast<double>(perNodeResiduals.size()));
  }

  std::string details;
  if (final_kcl_error > 1.0 || !converged) {
    details = auditPhysicalResiduals(netlist, voltageEstimate);
  }

  // NR Convergence Diagnostics
  ConvergenceFailureType failureType = ConvergenceEngine::classifyFailure(
      convergenceHistory, singularMatrixDetected);

  std::vector<ResidualContribution> worstDevices;
  int worstNode = 0;
  if (!converged) {
    calculatePhysicalResidualsDetailed(netlist, voltageEstimate, worstDevices,
                                       worstNode);
  }

  std::string justification = ConvergenceEngine::generateJustification(
      failureType, convergenceHistory, worstDevices);

  // Phase 1.7.9 + Phase 2.9: Build trust-enriched SolverStats
  SolverStats stats;
  stats.iterations = total_iterations;
  stats.residual = final_kcl_error;
  stats.converged = converged;
  if (!converged && singularRow >= 0) {
    std::string what;
    if (singularRow < netlist.numGlobalNodes) {
      const std::string &nm = singularRow + 1 < (int)netlist.nodeNames.size() ? netlist.nodeNames[singularRow + 1] : "";
      what = "Singular matrix: check node " + (nm.empty() ? std::to_string(singularRow + 1) : "'" + lower(nm) + "'") +
             " (no DC path to ground?)";
    } else {  // a branch row: name its element
      int total = 0;
      std::string who = std::to_string(singularRow - netlist.numGlobalNodes + 1);
      for (const auto &sl : branchSlots(netlist, total)) {
        auto hit = [&](int first, const auto &v) { return singularRow >= first && singularRow < first + (int)v.size() ? v[singularRow - first].name : std::string(); };
        auto lineHit = [&] { const int k = (singularRow - sl.tl) / 2; return singularRow >= sl.tl && k < (int)sl.blk->transmissionLines.size() ? sl.blk->transmissionLines[k].name : std::string(); };
        std::string nm = hit(sl.vs, sl.blk->voltageSources);
        if (nm.empty()) nm = hit(sl.ind, sl.blk->inductors);
        if (nm.empty()) nm = lineHit();
        if (!nm.empty()) { who = lower(nm) + (sl.blk->name == "GLOBAL" ? "" : " in " + lower(sl.blk->name)); break; }
      }
      what = "Singular matrix: check branch " + who + " (a loop of voltage sources, inductors or 0-ohm resistors?)";
    }
    details = what + (details.empty() ? "" : "\n" + details);
  }
  if (!converged && !osdiFatal_.empty()) details = "OSDI model error: " + osdiFatal_;
  else if (!converged && !osdiNonFinite_.empty()) details = "OSDI model error: " + osdiNonFinite_ + (details.empty() ? "" : "\n" + details);
  if (!converged && details.empty())
    details = std::string("DC operating point did not converge (Newton") +
              (gminSteppingUsed ? ", gmin stepping" : "") + (sourceSteppingUsed ? ", source stepping" : "") + " failed)";
  stats.error_detail = details;
  stats.method = "Newton-Raphson";
  stats.integrationMethod = ""; // DC has no integration
  stats.gminSteppingUsed = gminSteppingUsed;  // the direct attempt failed: ladder walked
  stats.sourceSteppingUsed = sourceSteppingUsed;
  stats.failureType = failureType;
  stats.convergenceHistory = std::move(convergenceHistory);
  stats.worstDevices = std::move(worstDevices);
  stats.convergenceJustification = floatingNodes
      ? std::string("Operating point has nodes without a DC path (singular matrix): taken from a transient "
                    "from zero to 10 us, as ngspice's transient OP")
      : justification;
  stats.convergenceTolerance = 1e-6;
  // Phase 2.9: Numerical Intelligence fields
  stats.rmsResidual = rmsResidual;
  stats.worstNodeIndex = worstNodeIndex;
  stats.worstNodeVoltage = worstNodeVoltage;
  stats.stagnationDetected = stagnationDetected;
  stats.divergenceDetected = divergenceDetected;
  stats.rankDeficient = rankDeficientDetected || singularMatrixDetected;
  stats.rankDeficientRow = rankDeficientRow;
  stats.smallestPivot = smallestPivotOverall;
  stats.regularization = regulInfo;

  // Gap 3: Save converged voltages for next solve's adaptive precision routing
  // Gap 4: Record solution in neural seeder history
  if (converged) {
    acceptSwitches(netlist);
    prevVoltages_ = voltageEstimate;
  }

  lastSolution_ = voltageEstimate;  // full x (incl. branch currents) seeds transient
  std::vector<double> branches(voltageEstimate.begin() + std::min<size_t>(netlist.numGlobalNodes, voltageEstimate.size()),
                               voltageEstimate.begin() + std::min<size_t>(netlist.numGlobalNodes + branchCount(netlist), voltageEstimate.size()));
  voltageEstimate.resize(netlist.numGlobalNodes);  // API returns node voltages
  return {0.0, voltageEstimate, stats, netlist.globalBlock.topologyHash, std::move(branches)};
}

// =============================================================================
// COLD-START MICRO-STEPPING (SPICE3 dt_init = tstep/100)
// =============================================================================

// Re-tensorize and carry the AoS companion-model history (global block AND
// subcircuit instances, in tensorizeNetlist()'s flattening order) into the SoA
// arrays. Previously only global devices were synced, so capacitors inside
// subcircuits restarted from zero history every step.
void CircuitSim::loadSoAFromNetlist(const TensorNetlist &netlist) {
  soaBlock = tensorizeNetlist(netlist);
  size_t kc = 0;
  auto sync = [&](const TensorBlock &blk, const BlockState &st) {
    for (size_t i = 0; i < blk.capacitors.size(); ++i, ++kc) {
      if (i >= st.capacitorState.size() || kc >= soaBlock.capacitors.size()) continue;
      const auto &hist = st.capacitorState[i];
      if (!hist.v.empty()) soaBlock.capacitors.v_prev[kc] = hist.v[0];
      if (hist.v.size() > 1) soaBlock.capacitors.v_prev2[kc] = hist.v[1];
      if (!hist.i.empty()) soaBlock.capacitors.i_prev[kc] = hist.i[0];
    }
  };
  sync(netlist.globalBlock, netlist.globalState);
  for (size_t k = 0; k < netlist.instances.size(); ++k) {
    auto it = netlist.blockDefinitions.find(netlist.instances[k].blockName);
    if (it != netlist.blockDefinitions.end() && k < netlist.instanceStates.size())
      sync(it->second, netlist.instanceStates[k]);
  }
}

// Reactive-element history after an accepted step, for the global block AND
// every subcircuit instance. Capacitors use exactly the formulas of
// stampSoABlock() and the KCL audit; inductors record their SOLVED branch
// current (previously inductor history was never written back at all, so any
// transient with an inductor failed to converge).
void CircuitSim::updateReactiveHistory(TensorNetlist &netlist, const std::vector<double> &v,
                                        double h, double t) {
  auto getV = [&](int n) { return (n > 0 && n <= (int)v.size()) ? v[n - 1] : 0.0; };
  int total = 0;
  const auto branchList = branchSlots(netlist, total);  // same block order as below
  size_t slot = 0;
  auto update = [&](const TensorBlock &blk, BlockState &st, const std::function<int(int)> &mapNode) {
    const auto *sl = slot < branchList.size() ? &branchList[slot++] : nullptr;
    const int indBase = sl ? sl->ind : -1;
    for (size_t a = 0; a < blk.inductors.size() && a < st.inductorState.size() && indBase >= 0; ++a) {
      auto &hist = st.inductorState[a];
      if (hist.v.empty()) hist.resize(3);
      const auto &L = blk.inductors[a];
      const int b = indBase + (int)a;
      integrator->updateHistory(hist.v, hist.i,
                                getV(mapNode(L.nodeCoil1)) - getV(mapNode(L.nodeCoil2)),
                                b < (int)v.size() ? v[b] : 0.0);
    }
    for (size_t i = 0; i < blk.capacitors.size() && i < st.capacitorState.size(); ++i) {
      const auto &c = blk.capacitors[i];
      auto &hist = st.capacitorState[i];
      if (hist.v.empty()) hist.resize(3);
      double v_curr = getV(mapNode(c.nodePlate1)) - getV(mapNode(c.nodePlate2));
      const double C = c.capacitance_farads;
      const double i_curr = integrator->rate(C * v_curr, C * hist.v[0], C * hist.v[hist.v.size() > 1], hist.i[0], h);
      integrator->updateHistory(hist.v, hist.i, v_curr, i_curr);
    }
    for (size_t k = 0; sl && k < blk.transmissionLines.size() && k < st.lineState.size(); ++k) {
      const auto &t = blk.transmissionLines[k];
      const int b = sl->tl + 2 * (int)k;
      const double z0 = t.characteristicImpedance_Z0_ohms;
      pushLine(st.lineState[k], h,
               getV(mapNode(t.nodePort1Pos)) - getV(mapNode(t.nodePort1Neg)) + z0 * (b < (int)v.size() ? v[b] : 0.0),
               getV(mapNode(t.nodePort2Pos)) - getV(mapNode(t.nodePort2Neg)) + z0 * (b + 1 < (int)v.size() ? v[b + 1] : 0.0),
               t.propagationDelay_Td_s);
    }
    for (size_t k = 0; sl && k < blk.lossyLines.size() && k < st.ltraState.size(); ++k) {  // LTRAaccept
      const auto &o = blk.lossyLines[k];
      if (o.m.kase == ltra::Case::RG) continue;
      const int b = sl->lt + 2 * (int)k;
      auto &hs = st.ltraState[k];
      hs.t.push_back(t);
      hs.v1.push_back(getV(mapNode(o.p1)) - getV(mapNode(o.n1)));
      hs.v2.push_back(getV(mapNode(o.p2)) - getV(mapNode(o.n2)));
      hs.i1.push_back(b < (int)v.size() ? v[b] : 0.0);
      hs.i2.push_back(b + 1 < (int)v.size() ? v[b + 1] : 0.0);
      if (o.m.kase != ltra::Case::RC) ltra::acceptBreaks(o.m, hs, reltol_, abstol_, vntol_);
    }
  };
  update(netlist.globalBlock, netlist.globalState, [](int n) { return n; });
  // MOSFET charges: the state mosCurrents() integrated at v (netlist is non-const here)
  forEachMosfet(netlist, [&](const Mosfet &m, const std::array<int, 4> &n, const BlockState::DeviceCharge *st) {
    if (st) mosCurrents<double>({getV(n[0]), getV(n[1]), getV(n[2]), getV(n[3])}, mos1Params(m, gmin_), st, h,
                                const_cast<BlockState::DeviceCharge *>(st));
  });
  acceptSwitches(netlist);
  // Diode / BJT charges, likewise (junctionCurrents with next = st)
  forEachJunction(netlist, [&](const Junction &j) {
    if (!j.st) return;
    std::array<double, kJT> x{};
    for (int k = 0; k < j.terms; ++k) x[k] = getV(j.n[k]);
    junctionCurrents(j, x, h, j.st);
    if (j.q && j.q->card.rco > 0.0) j.st->qsOn = (j.q->isNPN ? 1.0 : -1.0) * (x[7] - x[4]) > 0.0;  // quasi-saturation side
  });
  // OSDI charges, likewise (osdiCurrents with accept)
  osdiAll(netlist, v, h, false, true);
  acceptBehav(netlist, v, h, t);  // XSPICE int, d_dt, s_xfer, slew, hyst, oscillators
  for (size_t k = 0; k < netlist.instances.size() && k < netlist.instanceStates.size(); ++k) {
    const auto &inst = netlist.instances[k];
    auto it = netlist.blockDefinitions.find(inst.blockName);
    if (it == netlist.blockDefinitions.end()) continue;
    update(it->second, netlist.instanceStates[k], [&](int n) {
      return (n <= 0 || n > (int)inst.nodeMapping.size()) ? 0 : inst.nodeMapping[n - 1];
    });
  }
  integrator->hPrev = h;  // after every history above used this step's coefficients
}

void CircuitSim::pushLine(BlockState::LineHistory &h, double dt, double w1, double w2, double td) {
  const size_t n = h.t.size();
  const double t = (n ? h.t.back() : 0.0) + dt;
  // A kink: the slope changes by more than half, by more than reltol*|w| + vntol over this step.
  // Smooth curvature stays below that; corners land on step boundaries, so the break is at t[n-1].
  for (auto [y, w] : {std::pair{&h.w1, w1}, std::pair{&h.w2, w2}}) {
    if (n < 2) break;
    const double s1 = ((*y)[n - 1] - (*y)[n - 2]) / (h.t[n - 1] - h.t[n - 2]), s2 = (w - (*y)[n - 1]) / dt;
    if (std::abs(s2 - s1) * dt > 1e-3 * std::max(std::abs(w), std::abs((*y)[n - 1])) + 1e-6 &&
        std::abs(s2 - s1) > 0.5 * std::max(std::abs(s1), std::abs(s2)))
      h.breaks.insert(h.t[n - 1] + td);
  }
  h.t.push_back(t); h.w1.push_back(w1); h.w2.push_back(w2);
  while (h.t.size() > 3 && h.t[1] <= t - 2.0 * td) {  // only t - TD onwards is read again
    h.t.erase(h.t.begin()); h.w1.erase(h.w1.begin()); h.w2.erase(h.w2.begin());
  }
  h.breaks.erase(h.breaks.begin(), h.breaks.upper_bound(t));
}

// t = 0 reactive state from x (DC operating point, or the UIC node voltages):
// capacitors hold their voltage at zero current, inductors their current at
// zero voltage, so the first step starts in equilibrium. With UIC an element's
// own IC= wins (SPICE3: unspecified nodes are 0 V, inductor currents 0 A).
void CircuitSim::seedReactiveHistory(TensorNetlist &netlist, const std::vector<double> &x,
                                     bool uic) {
  auto getV = [&](int n) { return (n > 0 && n <= (int)x.size()) ? x[n - 1] : 0.0; };
  int total = 0;
  const auto branchList = branchSlots(netlist, total);  // same block order as below
  size_t slot = 0;
  auto seed = [&](const TensorBlock &blk, BlockState &st, const std::function<int(int)> &mapNode) {
    const auto *sl = slot < branchList.size() ? &branchList[slot++] : nullptr;
    const int indBase = sl ? sl->ind : -1;
    for (size_t a = 0; a < blk.inductors.size() && a < st.inductorState.size(); ++a) {
      const auto &L = blk.inductors[a];
      const int b = indBase + (int)a;
      const double i0 = uic ? (L.icGiven ? L.ic_A : 0.0)
                            : (indBase >= 0 && b < (int)x.size() ? x[b] : 0.0);
      st.inductorState[a].v.assign(3, 0.0);
      st.inductorState[a].i.assign(3, i0);
    }
    for (size_t i = 0; i < blk.capacitors.size() && i < st.capacitorState.size(); ++i) {
      const auto &c = blk.capacitors[i];
      const double v0 = (uic && c.icGiven) ? c.ic_V
                                           : getV(mapNode(c.nodePlate1)) - getV(mapNode(c.nodePlate2));
      st.capacitorState[i].v.assign(3, v0);
      st.capacitorState[i].i.assign(3, 0.0);
    }
    // Lines: the waves at t = 0 (held before it); the line's first kink, the start of the drive, reaches the far end at TD
    for (size_t k = 0; sl && k < blk.transmissionLines.size() && k < st.lineState.size(); ++k) {
      const auto &t = blk.transmissionLines[k];
      const int b = sl->tl + 2 * (int)k;
      const double z0 = t.characteristicImpedance_Z0_ohms;
      auto &h = st.lineState[k];
      h = {};
      if (uic && t.icGiven) h.w1 = {t.ic[0] + z0 * t.ic[1]}, h.w2 = {t.ic[2] + z0 * t.ic[3]};
      else h.w1 = {getV(mapNode(t.nodePort1Pos)) - getV(mapNode(t.nodePort1Neg)) + z0 * (b < (int)x.size() ? x[b] : 0.0)},
           h.w2 = {getV(mapNode(t.nodePort2Pos)) - getV(mapNode(t.nodePort2Neg)) + z0 * (b + 1 < (int)x.size() ? x[b + 1] : 0.0)};
      h.t = {0.0};
      h.breaks = {t.propagationDelay_Td_s};
    }
    // Lossy lines: the history starts at the operating point (ngspice MODEINITTRAN), the initial state from it
    // (UIC: from IC=, else 0)
    for (size_t k = 0; sl && k < blk.lossyLines.size() && k < st.ltraState.size(); ++k) {
      const auto &o = blk.lossyLines[k];
      const int b = sl->lt + 2 * (int)k;
      auto &hs = st.ltraState[k];
      hs = {};
      const double v1 = getV(mapNode(o.p1)) - getV(mapNode(o.n1)), v2 = getV(mapNode(o.p2)) - getV(mapNode(o.n2));
      const double i1 = b < (int)x.size() ? x[b] : 0.0, i2 = b + 1 < (int)x.size() ? x[b + 1] : 0.0;
      if (uic) { hs.iv1 = o.ic[0]; hs.ii1 = o.ic[1]; hs.iv2 = o.ic[2]; hs.ii2 = o.ic[3]; }
      else { hs.iv1 = v1; hs.ii1 = i1; hs.iv2 = v2; hs.ii2 = i2; }
      hs.t = {0.0}; hs.v1 = {v1}; hs.v2 = {v2}; hs.i1 = {i1}; hs.i2 = {i2};
    }
  };
  seed(netlist.globalBlock, netlist.globalState, [](int n) { return n; });
  // MOSFET charges at x, zero current (Meyer charges count from here: only their change matters). Under UIC an
  // IC=vds,vgs,vbs device starts there (ngspice MODEINITJCT with TRANOP|UIC); a value not given from the nodes.
  forEachMosfet(netlist, [&](const Mosfet &m, const std::array<int, 4> &n, const BlockState::DeviceCharge *st) {
    if (!st) return;
    const double zero[5] = {};
    const double vs = getV(n[2]);
    auto at = [&](int k, int node) { return uic && !std::isnan(m.ic[k]) ? vs + m.ic[k] : getV(node); };
    const auto c = mos1_charges(at(0, n[0]), at(1, n[1]), vs, at(2, n[3]), mos1Params(m, gmin_), zero, zero, zero);
    auto *s = const_cast<BlockState::DeviceCharge *>(st);  // netlist is non-const here
    *s = {};
    for (auto &vh : s->v) std::copy(c.v, c.v + 5, vh);
    std::copy(c.q, c.q + 5, s->q);
    std::copy(c.q, c.q + 5, s->q2);
    std::copy(c.half, c.half + 3, s->half);
  });
  // Diode / BJT charges at x, zero current. Under UIC a junction starts from its device IC= instead (ngspice
  // MODEINITJCT with TRANOP|UIC): diode vd; BJT vbe, vbc = vbe - vce = vbx, vsub 0; JFET vgs, vgd = vgs - vds; a value
  // not given comes from the node voltages, as ngspice's getic takes it from .ic. The charges then hold the nodes
  // there at first (ngspice's BJT and JFET do; its diode drops its IC).
  forEachJunction(netlist, [&](const Junction &j) {
    if (!j.st) return;
    std::array<double, kJT> xv{};
    for (int k = 0; k < j.terms; ++k) xv[k] = getV(j.n[k]);
    double v[5], q[5];
    const int K = junctionCharges(j, xv, v, q, nullptr, false);
    auto given = [](const double *ic, int n) { for (int k = 0; k < n; ++k) if (!std::isnan(ic[k])) return true; return false; };
    auto or_ = [](double ic, double node) { return std::isnan(ic) ? node : ic; };
    const bool fromIc = uic && (j.d ? given(j.d->ic, 1) : j.f ? given(j.f->ic, 2) : given(j.q->ic, 2));
    if (uic && j.d && given(j.d->ic, 1)) { auto xi = xv; xi[2] = xi[4] = xi[1] + j.d->ic[0]; junctionCharges(j, xi, v, q, nullptr, false); }
    else if (uic && j.f && given(j.f->ic, 2)) {  // node vds, vgs: D - S, G - S
      const double t = jfetType(*j.f), vgs = or_(j.f->ic[1], xv[1] - xv[2]), vds = or_(j.f->ic[0], xv[0] - xv[2]);
      v[0] = t * vgs; v[1] = t * (vgs - vds);
      const auto c = jfet_charges(v[0], v[1], jfetModel(*j.f, gmin_));
      q[0] = c[0]; q[1] = c[1];
    } else if (uic && j.q && given(j.q->ic, 2)) {  // node vbe, vce: B - E, C - E (external)
      const auto p = bjtModel(*j.q, gmin_);
      const double vbe = or_(j.q->ic[0], xv[1] - xv[2]), vce = or_(j.q->ic[1], xv[0] - xv[2]);
      v[0] = p.type * vbe; v[1] = v[2] = p.type * (vbe - vce); v[3] = 0.0;
      const auto e = bjt_gp(v[0], v[1], v[2], v[3], p);
      for (int k = 0; k < 4; ++k) q[k] = e.q[k];
    }
    *j.st = {};
    if (j.q && j.q->card.rco > 0.0) j.st->qsOn = (j.q->isNPN ? 1.0 : -1.0) * (xv[7] - xv[4]) > 0.0;
    for (auto &vh : j.st->v) std::copy(v, v + K, vh);
    std::copy(q, q + K, j.st->q);
    std::copy(q, q + K, j.st->q2);
    if (fromIc) { j.st->jv[0] = v[0]; j.st->jv[1] = j.d ? 0.0 : v[1]; j.st->jvState = 1; }  // limiting from there
    if (j.q) {  // excess phase starts from the operating point's transfer current (ngspice MODEINITTRAN)
      const auto p = bjtModel(*j.q, gmin_);
      if (p.td > 0.0) j.st->xf[0] = j.st->xf[1] = bjt_gp(v[0], v[1], v[2], v[3], p).xf;
    }
  });
  acceptBehav(netlist, x, 0.0);  // XSPICE int starts at out_ic, d_dt from its input
  // OSDI charges at x, zero current
  forEachOsdi(netlist, [&](const OsdiRef &r) {
    std::vector<double> I(r.n.size());
    osdiCurrents(r, x, 0.0, I.data(), nullptr, true);
    if (tranMethod_ == IntegrationType::GEAR_2) std::copy(r.in->qPrev(), r.in->qPrev() + r.n.size(), r.in->qPrev2());
    std::copy(r.in->vHist(0), r.in->vHist(0) + r.n.size(), r.in->vHist(1));
    std::copy(r.in->vHist(0), r.in->vHist(0) + r.n.size(), r.in->vHist(2));
  });
  osdiAtValid_ = false;  // the charge history moved
  integrator->hPrev = 0.0;  // no step yet: Gear 2 starts as backward Euler
  for (size_t k = 0; k < netlist.instances.size() && k < netlist.instanceStates.size(); ++k) {
    const auto &inst = netlist.instances[k];
    auto it = netlist.blockDefinitions.find(inst.blockName);
    if (it == netlist.blockDefinitions.end()) continue;
    seed(it->second, netlist.instanceStates[k], [&](int n) {
      return (n <= 0 || n > (int)inst.nodeMapping.size()) ? 0 : inst.nodeMapping[n - 1];
    });
  }
}

std::string CircuitSim::runTransient(TensorNetlist &netlist, double step, double stop, bool uic,
                                     const std::function<bool(const SolverStep &)> &onPoint) {
  if (step == 0.0) step = stop / 50.0;  // .tran 0 tstop: ngspice's default TMAX
  if (!(step > 0.0) || !(stop > 0.0)) return "Transient needs step >= 0 and stop time > 0.";
  if (const std::string err = beginTransient(netlist, step, uic, stop); !err.empty()) return err;
  // t = 0, ngspice's first point: the transient operating point, or the UIC values
  const std::vector<double> &x = lastSolution_;
  const size_t nn = std::min<size_t>(netlist.numGlobalNodes, x.size()), nb = std::min<size_t>(nn + branchCount(netlist), x.size());
  const SolverStep s0{0.0, {x.begin(), x.begin() + nn}, {0, 0.0, true}, netlist.globalBlock.topologyHash, {x.begin() + nn, x.begin() + nb}};
  if (onPoint && !onPoint(s0)) return "Cancelled.";
  return advanceTo(netlist, stop, onPoint);
}

// Waveform sources whose corners the steps must land on (SPICE breakpoints).
// ponytail: scans every waveform source per step; a merged corner queue is
// the upgrade if designs carry thousands of PULSE sources.
void CircuitSim::tranCorners(const TensorNetlist &netlist) {
  auto &corners = tran_.corners;
  corners.clear();
  auto addCorners = [&](const TensorBlock &b) {
    for (const auto &v : b.voltageSources)
      if (v.type == "PULSE" || v.type == "SINE" || v.type == "PWL" || v.type == "EXP" || v.type == "AM") corners.push_back([&v](double x) { return nextBreakpoint(v, x); });
    for (const auto &i : b.currentSources)
      if (i.type == "PULSE" || i.type == "SINE" || i.type == "PWL" || i.type == "EXP" || i.type == "AM") corners.push_back([&i](double x) { return nextBreakpoint(i, x); });
  };
  addCorners(netlist.globalBlock);
  for (const auto &[name, blk] : netlist.blockDefinitions) addCorners(blk);
  auto addLines = [&](const BlockState &st) {
    for (const auto &l : st.lineState)
      corners.push_back([&b = l.breaks](double x) {
        const auto it = b.upper_bound(x);
        return it == b.end() ? std::numeric_limits<double>::infinity() : *it;
      });
    for (const auto &l : st.ltraState)  // LTRAaccept's breakpoints (sorted)
      corners.push_back([&b = l.breaks](double x) {
        const auto it = std::upper_bound(b.begin(), b.end(), x);
        return it == b.end() ? std::numeric_limits<double>::infinity() : *it;
      });
  };
  addLines(netlist.globalState);
  for (const auto &st : netlist.instanceStates) addLines(st);
  if (xsim_) corners.push_back([this](double x) { return xsim_->next(x); });  // digital events
  // XSPICE oscillators: the breakpoints their last accepted step set (cm_analog_set_temp_bkpt)
  forEachBehav(netlist, [&](const Behavioural &b, const BranchSlot &, int) {
    if (b.cm && !b.cm->bkpts.empty())  // pwlts: its fixed breakpoints
      corners.push_back([cm = b.cm](double x) {
        const auto it = std::upper_bound(cm->bkpts.begin(), cm->bkpts.end(), x);
        return it == cm->bkpts.end() ? std::numeric_limits<double>::infinity() : *it;
      });
    // oneshot: its pulse's corners t1 .. t4 (cm_analog_set_perm_bkpt)
    if (!b.cm || !b.cmState || !(xspice::oscillator(b.cm->kind) || b.cm->kind == xspice::AKind::ONESHOT)) return;
    const size_t k0 = b.cm->kind == xspice::AKind::ONESHOT ? 0 : 5, k1 = b.cm->kind == xspice::AKind::ONESHOT ? 4 : SIZE_MAX;
    corners.push_back([st = b.cmState, k0, k1](double x) {
      double best = std::numeric_limits<double>::infinity();
      for (size_t k = k0; k < std::min(k1, st->v.size()); ++k) if (st->v[k] > x && st->v[k] < best) best = st->v[k];
      return best;
    });
  });
}

bool CircuitSim::settleDigital(TensorNetlist &netlist, const std::vector<double> &x) {
  auto v = [&](int n) { return n > 0 && n <= (int)x.size() ? x[n - 1] : 0.0; };
  const bool changed = xsim_->adcChanged(v) || xsim_->log().empty();
  for (const auto &[vs, val] : xsim_->settle(v)) {
    auto &src = netlist.globalBlock.voltageSources[vs];
    src.type.clear();
    src.voltage_V = val;
  }
  return changed;
}

std::string CircuitSim::beginTransient(TensorNetlist &netlist, double step, bool uic, double stop) {
  if (!(step > 0.0)) return "Transient needs step > 0.";
  std::string noTran;  // ngspice's xfer warns in a transient and gives its DC gain: an error here
  forEachBehav(netlist, [&](const Behavioural &b, const BranchSlot &, int) {
    if (b.cm && b.cm->kind == xspice::AKind::XFER) noTran = b.name + ": the xfer code model has no transient (AC and DC only)";
  });
  if (!noTran.empty()) return noTran;
  osdiFatal_.clear();
  osdiNonFinite_.clear();
  applyOptions(netlist.environment);
  setIntegrationMethod(tranMethod_);
  forEachSwitch(netlist, [&](const SwitchRef &w, const std::array<int, 2> &) { *w.on = *w.prev = w.s->init; });
  xsim_.reset();
  adcPrev_.clear();
  if (netlist.digital) {
    xsim_ = std::make_unique<xspice::Sim>(netlist.digital);
    lteController_.setTRTOL(std::min(netlist.environment.trtol, 1.0));  // ngspice: "Reducing trtol to 1 for xspice 'A' devices"
  }
  const int nTot = systemSize(netlist);
  std::vector<double> x0(nTot, 0.0);
  if (uic) {
    for (const auto &[n, v] : netlist.nodeICs)
      if (n > 0 && n <= netlist.numGlobalNodes) x0[n - 1] = v;
    try { if (xsim_) settleDigital(netlist, x0); }
    catch (const std::exception &e) { return e.what(); }  // a code model's runtime error (d_osc out of its table)
  } else {
    // DC bias. SPICE3 forces .ic nodes during it through 1e10 S to the value
    // (Norton: 1e-10 ohm to ground plus v*1e10 A in). UIC skips it, which an
    // op-amp integrator without DC feedback needs (its OP is the open-loop rail).
    TensorNetlist forced;
    if (!netlist.nodeICs.empty()) {
      forced = netlist;
      for (const auto &[n, v] : netlist.nodeICs) {
        forced.addResistor(n, 0, 1e-10);
        forced.addCurrentSource(0, n, v * 1e10);
      }
    }
    // With A devices the operating point alternates digital settles and analog solves until the
    // adc_bridges agree (ngspice: "operating point analog/event alternations")
    struct TranOp { bool &f; ~TranOp() { f = false; } } tranOp{tranOpSources_};
    tranOpSources_ = true;
    for (int pass = 0;; ++pass) {
      SolverStep dc = solveDC(netlist.nodeICs.empty() ? netlist : forced);
      if (!dc.stats.converged)
        return "DC bias failed." + (dc.stats.error_detail.empty() ? "" : " " + dc.stats.error_detail);
      x0 = lastSolution_;
      x0.resize(nTot, 0.0);
      try { if (!xsim_ || !settleDigital(netlist, x0)) break; }
      catch (const std::exception &e) { return e.what(); }
      if (!netlist.nodeICs.empty())
        for (size_t i = 0; i < netlist.globalBlock.voltageSources.size(); ++i)
          forced.globalBlock.voltageSources[i].voltage_V = netlist.globalBlock.voltageSources[i].voltage_V;
      if (pass == 20) return "DC bias failed: the digital and analog parts do not agree after 20 alternations.";
    }
  }
  startTransient(netlist, x0, uic, step, stop, 0.0);
  return "";
}

void CircuitSim::startTransient(TensorNetlist &netlist, const std::vector<double> &x0, bool uic, double step, double stop, double t0) {
  arbiterInitialized = false;  // this run's cold start (the DC bias may itself have run a transient OP)
  lteHold_ = 0;
  seedReactiveHistory(netlist, x0, uic);
  lastSolution_ = x0;  // seeds the first Newton iteration

  // A failed step returns converged=false at the SAME time: shrink h and
  // retry, give up below dtMin, regrow toward the user step.
  tran_ = {};
  tran_.step = step;
  tran_.dtMin = step * 1e-9;
  tran_.endTol = step * 1e-9;  // absorb FP drift at the final step
  // The step after a corner uses backward Euler (SPICE: order 1 after a
  // breakpoint): trapezoidal rings +-dv across a derivative jump (an L driven
  // by a ramp that stops) and LTE rejection then shrinks h until it gives up.
  // Step size as ngspice dctran: never above min(tstep, tstop/50), first step
  // min(tstep, tstop/100)/100, then doubling under LTE rejection. Starting at tstep
  // sampled a 100 MHz sine only at its zeros and stepped an LC tank one period at a
  // time; LTE has no history to reject the first steps (QA3 BUG-6).
  tran_.hMax = tranMaxStep > 0.0 ? tranMaxStep : stop > 0.0 ? std::min(step, stop / 50.0) : step;  // ngspice: TMAX when given
  tran_.h = (stop > 0.0 ? std::min(step, stop / 100.0) : step) / 100.0;
  tranCorners(netlist);
  // A line is read TD back: a step longer than TD would need the value it is solving for
  auto capByDelay = [&](const TensorBlock &b) {
    for (const auto &t : b.transmissionLines) tran_.hMax = std::min(tran_.hMax, t.propagationDelay_Td_s);
    for (const auto &o : b.lossyLines) {  // LTRAtrunc: TD (steplimit, the default) and the RLC line's maxSafeStep
      if (o.m.kase != ltra::Case::LC && o.m.kase != ltra::Case::RLC) continue;
      if (o.m.stepLimit) tran_.hMax = std::min(tran_.hMax, o.m.td);
      if (o.m.kase == ltra::Case::RLC && !o.m.truncDontCut) tran_.hMax = std::min(tran_.hMax, o.m.maxSafeStep);
    }
  };
  capByDelay(netlist.globalBlock);
  for (const auto &[name, blk] : netlist.blockDefinitions) capByDelay(blk);
  tran_.h = std::min(tran_.h, tran_.hMax);
  tran_.t = tran_.lastCorner = t0;
}

std::string CircuitSim::advanceTo(TensorNetlist &netlist, double stop,
                                  const std::function<bool(const SolverStep &)> &onPoint) {
  auto &[step, dtMin, endTol, hMax, h, t, landedOnCorner, lastCorner, tinySteps, accepted, corners] = tran_;
  // A corner (or digital event) this close counts as reached, as ngspice's CKTminBreak (5e-5 maxStep): an adc_bridge
  // crossing and an event a delay after an earlier one landed 5e-19 s apart, a step below stepTransient's floor.
  const double minBreak = std::max(endTol, 5e-5 * hMax);
  const double apart = netlist.environment.minbreak;
  const auto ahead = [&](const auto &next) { return next(std::max(t + minBreak, apart > 0.0 ? lastCorner + apart : t)); };
  while (stop - t > endTol) {
    // A step that would leave less than minBreak before the stop takes the stop instead (ngspice's delmin): ticks
    // h apart drift short by ulps until the remainder is a 1e-19 s sliver no step survives
    const bool endClip = stop - t < h + minBreak;
    double hTry = endClip ? stop - t : h;
    const double intended = hTry;  // before clipping to a corner (ngspice's CKTsaveDelta)
    std::vector<double> vAtT;  // the solution at t, before this step replaces it
    if (xsim_) vAtT.assign(lastSolution_.begin(), lastSolution_.begin() + std::min<size_t>(lastSolution_.size(), netlist.numGlobalNodes));
    if (xsim_ && !adcPrev_.empty() && t > adcPrevT_) {
      // An adc_bridge reads its input at accepted points: aim the step just past a threshold its input is heading
      // for (linear extrapolation, 5 % over so curvature cannot stall it short of the crossing). Without this a
      // 0.1 ns step crossed a 20 mV band late and a ring oscillator's loop added the lateness up.
      for (const auto &x : xsim_->net().insts) {
        if (x.kind != xspice::Kind::ADC) continue;
        for (int n : x.analog) {
          if (n <= 0 || n > (int)lastSolution_.size() || n > (int)adcPrev_.size()) continue;
          const double v = lastSolution_[n - 1], slope = (v - adcPrev_[n - 1]) / (t - adcPrevT_);
          for (double thr : {x.lo, x.hi})
            if ((thr - v) * slope > 0.0) {
              const double dtc = (thr - v) / slope * 1.05;
              if (dtc < hTry && dtc > step * 1e-6) hTry = dtc;
            }
        }
      }
    }
    bool toCorner = false;
    for (const auto &next : corners)
      if (const double at = ahead(next); at - t <= hTry) { hTry = at - t; toCorner = true; }
    // The second step is backward Euler too (ngspice stays at order 1 until LTE allows 2): the
    // first step's i history is the start inrush, and a trapezoid step on it rings +-dI forever
    // (OSDI devices at a UIC start, +-0.1 A on i(vdd)); BE stores the relaxed current instead.
    const bool euler = landedOnCorner || accepted == 1;
    if (accepted == 1) lteHold_ = std::max(lteHold_, 1);
    if (euler) setIntegrationMethod(IntegrationType::GEAR_1_EULER);
    SolverStep s = stepTransient(netlist, hTry, t);
    if (euler) setIntegrationMethod(tranMethod_);
    if (!osdiFatal_.empty()) return "OSDI model error at t=" + std::to_string(t) + " s: " + osdiFatal_;
    if (!s.stats.converged || !(s.time > t)) {
      h = hTry * 0.25;
      if (h < dtMin) {
        std::ostringstream msg;  // default float format: 1e-14, not 0.000000
        msg << "Transient step failed to converge at t=" << t << " s (timestep below " << dtMin
            << " s).";
        return msg.str();
      }
      continue;
    }
    const double taken = s.time - t;
    const bool tickEnd = endClip && taken >= hTry * (1.0 - 1e-9);  // the tick, not the step size, ended this step
    // Stalled: a run of accepted steps far below the user step (an ill-posed model
    // that converges only at femtosecond steps) would take millions of them.
    // ponytail: 1000 consecutive steps below step*1e-4 is a heuristic bound.
    if (!tickEnd) tinySteps = taken < step * 1e-4 ? tinySteps + 1 : 0;
    if (tinySteps > 1000) {
      std::ostringstream msg;
      msg << "Transient stalled at t=" << t << " s: 1000 steps below " << step * 1e-4 << " s (timestep too small).";
      return msg.str();
    }
    if (taken < dtMin) {  // accepted, but LTE control cut it below dtMin: no progress (ngspice: delmin)
      std::ostringstream msg;
      msg << "Transient timestep too small at t=" << t << " s (" << taken << " s < " << dtMin << " s).";
      return msg.str();
    }
    landedOnCorner = toCorner && taken >= hTry * (1.0 - 1e-9);
    if (xsim_) { adcPrev_ = std::move(vAtT); adcPrevT_ = t; }
    t = s.time;
    ++accepted;
    if (onPoint && !onPoint(s)) return "Cancelled.";
    const double hKept = h;
    h = std::min(hMax, taken * 2.0);
    if (tickEnd && !toCorner) h = std::max(h, hKept);  // a clipped tick says nothing about the step size
    // After a corner, as ngspice dctran: at most 0.1 * min(the step that was intended
    // before it was clipped to the corner, the gap to the next corner). A source jump (a
    // PWL repeat) taken with one 4.5 ns backward-Euler step left an RC 13 mV low against
    // the exact response. The clipped step itself can be femtoseconds, and 0.1 of it made
    // Newton fail on roundoff (an inverter's PWL input, Xyce tranInverterBinning).
    if (lteHold_ > 0) --lteHold_;
    if (xsim_) {  // the digital events up to t, the adc_bridges at t; a dac_bridge ramp starts at its event
      auto v = [&](int n) { return n > 0 && n <= (int)s.nodeVoltages.size() ? s.nodeVoltages[n - 1] : 0.0; };
      std::vector<xspice::Sim::Ramp> ramps;
      try { ramps = xsim_->advance(t, minBreak, v); }
      catch (const std::exception &e) { return e.what(); }
      for (const auto &r : ramps) {
        auto &src = netlist.globalBlock.voltageSources[r.vsrc];
        const double now = waveformValue(src, src.voltage_V, r.t);
        if (now == r.target) continue;
        const double dur = std::abs(r.target - now) / (r.target > now ? r.riseSlope : r.fallSlope);
        src.type = "PWL";
        src.pwl_t = {r.t, r.t + dur};
        src.pwl_v = {now, r.target};
        src.pwl_td = 0.0;
        src.pwl_r = -1.0;
      }
      if (!ramps.empty()) tranCorners(netlist);
    }
    if (landedOnCorner) {
      lastCorner = t;
      lteHold_ = 3;
      double gap = std::numeric_limits<double>::infinity();
      for (const auto &next : corners) gap = std::min(gap, ahead(next) - t);
      h = std::min(h, 0.1 * std::min(intended, gap));
    }
  }
  return "";
}

bool CircuitSim::setSource(TensorNetlist &netlist, const std::string &name, double volts, double rampS) {
  std::string key = name;
  for (auto &c : key) c = (char)std::toupper((unsigned char)c);
  const double t = tran_.t;
  auto drive = [&](auto &srcs, auto dc) {  // V: voltage_V, I: current_A
    for (auto &src : srcs) {
      if (src.name != key) continue;
      const double now = waveformValue(src, dc(src), t);
      src.type = "PWL";
      src.pwl_t = {t, t + std::max(rampS, 0.0)};
      src.pwl_v = {now, volts};
      src.pwl_td = 0.0;
      src.pwl_r = -1.0;
      return true;
    }
    return false;
  };
  auto &g = netlist.globalBlock;  // ponytail: top level only; sources inside a .subckt are not reachable by name
  if (!drive(g.voltageSources, [](auto &v) { return v.voltage_V; }) &&
      !drive(g.currentSources, [](auto &i) { return i.current_A; }))
    return false;
  tranCorners(netlist);
  // The jump is a corner: the next step is backward Euler and short, as after any breakpoint
  tran_.landedOnCorner = true;
  lteHold_ = 3;
  tran_.h = std::min(tran_.h, 0.1 * tran_.hMax);
  return true;
}

bool CircuitSim::acSystem(TensorNetlist &netlist, ACSystem &sys, bool switchesAsSolved, std::vector<double> *f, std::vector<double> *q) {
  sys = {};
  sys.n = systemSize(netlist);
  if ((int)lastSolution_.size() != sys.n) return false;
  // G: the DC Newton Jacobian at the operating point (same stamps as solveDC),
  // without the node-to-ground gmin: like ngspice, a 1e-12 S leak on every node
  // would load 1e10-ohm references by 1 % (aac_09 transformer secondaries).
  matrixBuilder.clear();
  matrixBuilder.setDimensions(sys.n, sys.n);
  rhsVector.assign(sys.n, 0.0);
  applyOptions(netlist.environment);
  limitJunctions_ = false;  // the Jacobian at the operating point itself
  swAcOff_ = !switchesAsSolved;
  acLines_ = true;
  if (f) srcFact_ = 0.0;
  stampAllElements(netlist, 0.0, lastSolution_, 0.0);
  srcFact_ = 1.0;
  acLines_ = false;
  swAcOff_ = false;
  addDiagonalConditioning(netlist.numGlobalNodes, 0.0);  // rshunt only
  limitJunctions_ = true;
  if (f) {  // the stamp is A x = rhs, linearised at x itself: its residual A x - rhs is the devices' currents
    const Csr_matrix A = matrixBuilder.createCsr();
    f->assign(sys.n, 0.0);
    for (int r = 0; r < sys.n; ++r) {
      double s = -rhsVector[r];
      for (int p = A.row_pointer[r]; p < A.row_pointer[r + 1]; ++p) s += A.values[p] * lastSolution_[A.col_indices[p]];
      (*f)[r] = s;
    }
  }
  if (q) q->assign(sys.n, 0.0);
  auto addQ = [&](int r, double v) { if (q && r >= 0) (*q)[r] += v; };
  int rtotal = 0;
  for (const auto &sl : branchSlots(netlist, rtotal))  // AC=: the resistance .ac sees instead of R
    for (const auto &r : sl.blk->resistors) {
      if (std::isnan(r.ac_ohms)) continue;
      const double dg = 1.0 / r.ac_ohms - 1.0 / r.resistance_ohms;
      const int a = sl.map(r.nodeTerminal1), b = sl.map(r.nodeTerminal2);
      const double ga = dg * netScale(netlist, a - 1), gb = dg * netScale(netlist, b - 1);
      if (a > 0) matrixBuilder.add(a - 1, a - 1, ga);
      if (b > 0) matrixBuilder.add(b - 1, b - 1, gb);
      if (a > 0 && b > 0) { matrixBuilder.add(a - 1, b - 1, -ga); matrixBuilder.add(b - 1, a - 1, -gb); }
    }
  // BJT excess phase (ngspice bjtacld): the forward transfer conductance g = d((cbe - cbc)/qb)/dvbe' turns by
  // exp(-jw TD); it moves from G to a delayed entry
  forEachJunction(netlist, [&](const Junction &j) {
    if (!j.q) return;
    const auto p = bjtModel(*j.q, gmin_);
    if (!(p.td > 0.0)) return;
    auto V = [&](int k) { return j.n[k] > 0 ? lastSolution_[j.n[k] - 1] : 0.0; };
    const double vbc = p.type * (V(5) - V(4));
    const auto e = bjt_gp(Dual<double>(p.type * (V(5) - V(6)), 1.0), Dual<double>(vbc), Dual<double>(p.type * (V(1) - V(4))),
                          Dual<double>(p.type * j.subSign * (V(3) - V(j.sub))), p);
    const double cbc = spice_junction(vbc, p.isbc, p.vtr);
    const double g = e.xf.grad + cbc * e.qb.grad / (e.qb.val * e.qb.val);  // d(cbe/qb)/dvbe - cbc d(1/qb)/dvbe
    const int c = j.n[4] - 1, b = j.n[5] - 1, em = j.n[6] - 1;
    auto move = [&](int r, int col, double v) {
      if (r < 0 || col < 0) return;
      matrixBuilder.add(r, col, -v * netScale(netlist, r));  // (the delayed entry is scaled with the rest below)
      sys.dr.push_back(r); sys.dc.push_back(col); sys.dv.push_back(v); sys.dtd.push_back(p.td);
    };
    move(c, b, g); move(c, em, -g); move(em, b, -g); move(em, em, g);
  });
  // XSPICE int / d_dt: their small-signal gain gain/jw, gain jw from each input (as stampBehav places a gain)
  forEachBehav(netlist, [&](const Behavioural &b, const BranchSlot &sl, int row) {
    if (!b.cm || !xspice::acFunction(b.cm->kind)) return;
    const auto cm = b.cm;
    const int np = sl.map(b.outPos) - 1, nn = sl.map(b.outNeg) - 1;
    for (size_t k = 0; k < b.refs.size(); ++k) {
      const auto &r = b.refs[k];
      if (!xspice::acInput(*cm, k)) continue;
      const int ca = r.kind == 0 ? sl.map(r.a) - 1 : r.kind == 1 ? sl.vs + r.a : r.kind == 2 ? sl.ind + r.a : sl.bv + r.a;
      const int cb = r.kind == 0 ? sl.map(r.b) - 1 : -1;
      auto put = [&](int rr, int cc, double sign) {
        if (rr < 0 || cc < 0) return;
        sys.fr.push_back(rr); sys.fc.push_back(cc);
        sys.fv.push_back([cm, sign](double w) { return sign * xspice::analogAcGain(*cm, w); });
      };
      if (b.voltage) { put(row, ca, -1.0); put(row, cb, 1.0); }
      else { put(np, ca, 1.0); put(np, cb, -1.0); put(nn, ca, -1.0); put(nn, cb, 1.0); }
    }
  });
  sys.G = matrixBuilder.createCsr();
  auto addC = [&](int r, int c, double v) {
    if (r >= 0 && c >= 0) { sys.cr.push_back(r); sys.cc.push_back(c); sys.cv.push_back(v); }
  };
  int total = 0;
  for (const auto &sl : branchSlots(netlist, total)) {
    auto node = [&](int local) { return sl.map(local) - 1; };  // ground -> -1
    for (const auto &c : sl.blk->capacitors) {
      const int a = node(c.nodePlate1), b = node(c.nodePlate2);
      const double C = c.capacitance_farads;
      addC(a, a, C); addC(b, b, C); addC(a, b, -C); addC(b, a, -C);
      const double Q = C * ((a >= 0 ? lastSolution_[a] : 0.0) - (b >= 0 ? lastSolution_[b] : 0.0));
      addQ(a, Q); addQ(b, -Q);
    }
    for (size_t k = 0; k < sl.blk->transmissionLines.size(); ++k) {  // row b1: ... - e^(-jw TD) (v2 + Z0 i2), row b2 likewise
      const auto &t = sl.blk->transmissionLines[k];
      const int b1 = sl.tl + 2 * (int)k, b2 = b1 + 1;
      auto addD = [&](int r, int c, double v) {
        if (r >= 0 && c >= 0) { sys.dr.push_back(r); sys.dc.push_back(c); sys.dv.push_back(v); sys.dtd.push_back(t.propagationDelay_Td_s); }
      };
      const double Z = t.characteristicImpedance_Z0_ohms;
      addD(b1, node(t.nodePort2Pos), -1.0); addD(b1, node(t.nodePort2Neg), 1.0); addD(b1, b2, -Z);
      addD(b2, node(t.nodePort1Pos), -1.0); addD(b2, node(t.nodePort1Neg), 1.0); addD(b2, b1, -Z);
    }
    for (size_t k = 0; k < sl.blk->lossyLines.size(); ++k) {  // LTRA (ltraacld): Y0 and exp(-lambda LEN) at w
      const auto &o = sl.blk->lossyLines[k];
      if (o.m.kase == ltra::Case::RG) continue;  // its DC two-port, already in G
      const int b1 = sl.lt + 2 * (int)k, b2 = b1 + 1;
      const auto m = o.m;
      auto put = [&](int r, int c, int which, double sign) {
        if (r < 0 || c < 0) return;
        sys.fr.push_back(r); sys.fc.push_back(c);
        sys.fv.push_back([m, which, sign](double w) {
          const auto a = ltra::acTerms(m, w);
          return sign * (which == 0 ? a.y0 : which == 1 ? a.e : a.y0e);
        });
      };
      const int p1 = node(o.p1), n1 = node(o.n1), p2 = node(o.p2), n2 = node(o.n2);
      put(b1, p1, 0, 1.0); put(b1, n1, 0, -1.0); put(b1, p2, 2, -1.0); put(b1, n2, 2, 1.0); put(b1, b2, 1, -1.0);
      put(b2, p2, 0, 1.0); put(b2, n2, 0, -1.0); put(b2, p1, 2, -1.0); put(b2, n1, 2, 1.0); put(b2, b1, 1, -1.0);
    }
    const auto flux = fluxLinks(*sl.blk);  // inductor row: v1 - v2 - jw*sum L_aj i_j = 0
    for (size_t a = 0; a < flux.size(); ++a)
      for (auto [j, Laj] : flux[a]) addC(sl.ind + (int)a, sl.ind + j, -Laj), addQ(sl.ind + (int)a, -Laj * lastSolution_[sl.ind + j]);
  }
  // MOSFETs: C_tu = dQ_t/dV_u of the terminal charges at the operating point
  // (Meyer 2*half + overlap, junction dq/dv: ngspice mos1acld), from Dual.
  forEachMosfet(netlist, [&](const Mosfet &m, const std::array<int, 4> &n, const BlockState::DeviceCharge *) {
    const auto p = mos1Params(m, gmin_);
    if (!p.caps) return;
    auto V = [&](int k) { return n[k] > 0 ? lastSolution_[n[k] - 1] : 0.0; };
    const double zero[5] = {};
    const auto op = mos1_charges(V(0), V(1), V(2), V(3), p, zero, zero, zero);
    for (int u = 0; u < 4; ++u) {
      std::array<Dual<double>, 4> x;
      for (int k = 0; k < 4; ++k) x[k] = Dual<double>(V(k), k == u ? 1.0 : 0.0);
      const auto c = mos1_charges(x[0], x[1], x[2], x[3], p, op.v, zero, op.half);
      double Q[4] = {};
      for (int k = 0; k < 5; ++k) {
        Q[mosFrom[k]] += p.polarity * c.q[k].grad;
        Q[mosTo[k]] -= p.polarity * c.q[k].grad;
      }
      for (int t = 0; t < 4; ++t) if (Q[t] != 0.0) addC(n[t] - 1, n[u] - 1, Q[t]);
    }
  });
  // Diodes / BJTs: C_tu = dQ_t/dV_u of the junction charges (depletion + transit
  // time, XTF/VTF cross terms included) at the operating point, from Dual.
  forEachJunction(netlist, [&](const Junction &j) {
    if (!junctionHasCharge(j)) return;
    auto V = [&](int k) { return j.n[k] > 0 ? lastSolution_[j.n[k] - 1] : 0.0; };
    const int *from = j.d ? diodeFrom : j.f ? jfetFrom : bjtFrom, *to = j.d ? diodeTo : j.f ? jfetTo : bjtTo;
    const double type = j.q ? (j.q->isNPN ? 1.0 : -1.0) : j.f ? jfetType(*j.f) : 1.0;
    if (q) {  // the charges' values, placed as their derivatives are below
      std::array<Dual<double>, kJT> x;
      for (int k = 0; k < kJT; ++k) x[k] = Dual<double>(V(k), 0.0);
      Dual<double> v[5], qj[5];
      const int K = junctionCharges(j, x, v, qj, nullptr, false);
      for (int k = 0; k < K; ++k) {
        const double s = (j.q && k == 3 ? j.subSign : 1.0) * type;
        addQ(j.n[from[k]] - 1, s * qj[k].val);
        addQ(j.n[j.q && k == 3 ? j.sub : to[k]] - 1, -s * qj[k].val);
      }
    }
    for (int u = 0; u < j.terms; ++u) {
      if (j.n[u] <= 0) continue;
      bool seen = false;
      for (int w = 0; w < u; ++w) seen = seen || j.n[w] == j.n[u];
      if (seen) continue;
      std::array<Dual<double>, kJT> x;
      for (int k = 0; k < kJT; ++k) x[k] = Dual<double>(V(k), k < j.terms && j.n[k] == j.n[u] ? 1.0 : 0.0);
      Dual<double> v[5], qj[5];
      const int K = junctionCharges(j, x, v, qj, nullptr, false);
      double Q[kJT] = {};
      for (int k = 0; k < K; ++k) {
        const double s = (j.q && k == 3 ? j.subSign : 1.0) * type;  // substrate: to Junction::sub
        Q[from[k]] += s * qj[k].grad;
        Q[j.q && k == 3 ? j.sub : to[k]] -= s * qj[k].grad;
        if (j.d && k == 1 && j.d->card.qp()) { const double g = (1.0 - j.d->card.vp) / j.d->card.tt * qj[k].grad; Q[2] += g; Q[1] -= g; }  // soft recovery
        if (j.d && j.d->heat && (k == 0 || k == 2)) Q[5] -= v[k].val * qj[k].grad;  // the transient's Ith takes vd i_charge
      }
      for (int t = 0; t < j.terms; ++t) if (Q[t] != 0.0) addC(j.n[t] - 1, j.n[u] - 1, Q[t]);
    }
  });
  // OSDI devices: the reactive Jacobian dq/dx at the operating point
  forEachOsdi(netlist, [&](const OsdiRef &r) {
    std::vector<double> I(r.n.size()), C, Qd;
    osdiCurrents(r, lastSolution_, 0.0, I.data(), nullptr, false, &C, q ? &Qd : nullptr);
    const size_t L = r.n.size();
    for (size_t a = 0; a < Qd.size(); ++a) addQ(r.n[a] - 1, Qd[a]);
    for (size_t a = 0; a < L; ++a)
      for (size_t b = 0; b < L; ++b)
        if (const double c = C[a * L + b]; c != 0.0) addC(r.n[a] - 1, r.n[b] - 1, c);
  });
  if (!netlist.classSize.empty()) {  // S3 quotient: the reactive, delayed and f(w) rows to one net's KCL, as G's
    for (size_t t = 0; t < sys.cv.size(); ++t) sys.cv[t] *= netScale(netlist, sys.cr[t]);
    if (q) for (int r = 0; r < sys.n; ++r) (*q)[r] *= netScale(netlist, r);
    for (size_t t = 0; t < sys.dv.size(); ++t) sys.dv[t] *= netScale(netlist, sys.dr[t]);
    for (size_t t = 0; t < sys.fv.size(); ++t)
      if (const double k = netScale(netlist, sys.fr[t]); k != 1.0) sys.fv[t] = [f = sys.fv[t], k](double w) { return k * f(w); };
  }
  return true;
}

Csr_matrix CircuitSim::acMatrix(const ACSystem &s, double w, bool transpose) {
  const int n = s.n;
  MatrixConstructor M;
  M.setDimensions(2 * n, 2 * n);
  auto put = [&](int r, int c, double v) { transpose ? M.add(c, r, v) : M.add(r, c, v); };
  for (int r = 0; r < n; ++r)
    for (int p = s.G.row_pointer[r]; p < s.G.row_pointer[r + 1]; ++p) {
      put(r, s.G.col_indices[p], s.G.values[p]);
      put(r + n, s.G.col_indices[p] + n, s.G.values[p]);
    }
  for (size_t t = 0; t < s.cv.size(); ++t) {
    put(s.cr[t], s.cc[t] + n, -w * s.cv[t]);
    put(s.cr[t] + n, s.cc[t], w * s.cv[t]);
  }
  for (size_t t = 0; t < s.fv.size(); ++t) {  // f(w): a code model's frequency-dependent gain
    const std::complex<double> v = s.fv[t](w);
    put(s.fr[t], s.fc[t], v.real());
    put(s.fr[t] + n, s.fc[t] + n, v.real());
    put(s.fr[t], s.fc[t] + n, -v.imag());
    put(s.fr[t] + n, s.fc[t], v.imag());
  }
  for (size_t t = 0; t < s.dv.size(); ++t) {  // dv * (cos(w td) - j sin(w td))
    const double re = s.dv[t] * std::cos(w * s.dtd[t]), im = -s.dv[t] * std::sin(w * s.dtd[t]);
    put(s.dr[t], s.dc[t], re);
    put(s.dr[t] + n, s.dc[t] + n, re);
    put(s.dr[t], s.dc[t] + n, -im);
    put(s.dr[t] + n, s.dc[t], im);
  }
  return M.createCsr();
}

std::vector<std::complex<double>> CircuitSim::acExcitation(const TensorNetlist &nl,
                                                           const std::string &unit) const {
  int total = 0;
  const auto blocks = branchSlots(nl, total);
  std::vector<std::complex<double>> e(total);
  bool found = unit.empty();
  auto phasor = [&](const std::string &name, double mag, double phaseDeg) -> std::complex<double> {
    if (!unit.empty()) return name == unit ? (found = true, 1.0) : 0.0;
    return std::polar(mag, phaseDeg * M_PI / 180.0);
  };
  for (const auto &sl : blocks) {
    for (size_t i = 0; i < sl.blk->voltageSources.size(); ++i) {
      const auto &v = sl.blk->voltageSources[i];
      e[sl.vs + i] += phasor(v.name, v.ac_mag, v.ac_phase);
    }
    for (const auto &cs : sl.blk->currentSources) {  // leaves n+ externally (as in DC)
      const auto p = cs.m * phasor(cs.name, cs.ac_mag, cs.ac_phase);
      const int a = sl.map(cs.nodePositive) - 1, b = sl.map(cs.nodeNegative) - 1;
      if (a >= 0) e[a] -= p * netScale(nl, a);
      if (b >= 0) e[b] += p * netScale(nl, b);
    }
  }
  return found ? e : std::vector<std::complex<double>>{};
}

std::vector<std::vector<std::complex<double>>>
CircuitSim::solveAC(TensorNetlist &netlist, const std::vector<double> &freqs) {
  ACSystem sys;
  if (!acSystem(netlist, sys)) return {};
  const int n = sys.n;
  const auto e = acExcitation(netlist);
  std::vector<double> b(2 * n);
  for (int i = 0; i < n; ++i) { b[i] = e[i].real(); b[i + n] = e[i].imag(); }
  std::vector<std::vector<std::complex<double>>> out;
  for (double f : freqs) {
    const SolverResult s = solveLinear(acMatrix(sys, 2.0 * M_PI * f, false), b);
    if (!s.converged) return {};  // singular at f: no AC result (the caller reports it)
    std::vector<std::complex<double>> x(n);
    for (int i = 0; i < n && i + n < (int)s.solution.size(); ++i) x[i] = {s.solution[i], s.solution[i + n]};
    out.push_back(std::move(x));
  }
  return out;
}

CircuitSim::PssResult CircuitSim::solvePss(TensorNetlist &netlist, double T, int points, double tstab, int maxIterations, int osc) {
  PssResult r;
  if (!(T > 0.0) || points < 2 || !(tstab >= 0.0)) { r.error = "pss needs a period > 0, at least 2 points and tstab >= 0"; return r; }
  if (osc > netlist.numGlobalNodes) { r.error = "pss: oscnob is no node of the circuit"; return r; }
  if (osc > 0 && !(tstab > 0.0)) { r.error = "pss: an oscillator needs tstab > 0 to start up (its operating point does not oscillate)"; return r; }
  // State the shooting vector x does not hold: refused, not shot through wrongly
  std::string held = netlist.digital ? "the XSPICE digital devices" : "";
  forEachBehav(netlist, [&](const Behavioural &b, const BranchSlot &, int) { if (b.cm) held = b.name + " (an XSPICE code model)"; });
  forEachSwitch(netlist, [&](const SwitchRef &w, const std::array<int, 2> &) { if (w.s->vh != 0.0) held = w.s->name + " (a switch's hysteresis)"; });
  forEachJunction(netlist, [&](const Junction &j) { if (j.q && j.q->card.td > 0.0) held = j.q->instanceName + " (a BJT's excess phase)"; });
  // An oscillator's sources hold still while it is shot (the period is its own): the first time after tstab a source
  // changes. PULSE and PWL are linear between corners, so one that has the same value at tstab and at its next corner
  // holds still until then (a start-up kick with a long period)
  double still = std::numeric_limits<double>::infinity();
  std::string mover;
  auto change = [&](const auto &v, double dc) {
    double c = std::numeric_limits<double>::infinity();
    if (v.type == "PULSE" || v.type == "PWL") {
      c = nextBreakpoint(v, tstab);
      if (std::isfinite(c) && waveformValue(v, dc, c) != waveformValue(v, dc, tstab)) c = tstab;
    } else if ((v.type == "SINE" && v.sine_va != 0.0) || v.type == "EXP" || v.type == "SFFM" || v.type == "AM")
      c = tstab;
    if (c < still) still = c, mover = v.name;
  };
  auto scan = [&](const TensorBlock &b) {
    if (!b.transmissionLines.empty() || !b.lossyLines.empty()) held = "a transmission line's history";
    for (const auto &v : b.voltageSources) change(v, v.voltage_V);
    for (const auto &i : b.currentSources) change(i, i.current_A);
  };
  scan(netlist.globalBlock);
  for (const auto &[name, blk] : netlist.blockDefinitions) scan(blk);
  if (!held.empty()) { r.error = "pss: " + held + " keeps a state the shooting does not carry yet"; return r; }

  // Driven: the shooting starts on a period boundary (the sources' phase is theirs at t = 0). An oscillator: at the
  // first step after tstab where v(oscnob) rises through its mean, which the phase condition then holds (its time
  // is free, the period an unknown)
  double ts = osc ? tstab : std::max(0.0, std::ceil(tstab / T - 1e-9) * T);
  auto moves = [&] {  // an oscillator's shooting window, with room for its period to grow, crosses a source's change
    if (!(osc > 0 && ts + 1.5 * T > still)) return false;
    std::ostringstream m;
    m << "pss: an oscillator's sources hold still while it is shot; " << mover << " changes at t = " << still << " s, inside "
      << ts << " .. " << ts + 1.5 * T << " s";
    r.error = m.str();
    return true;
  };
  if (moves()) return r;
  std::vector<std::pair<double, double>> wave;  // an oscillator's v(oscnob) during the start-up
  auto record = [&](const SolverStep &s) { wave.push_back({s.time, s.nodeVoltages[osc - 1]}); return true; };
  if (std::string e = beginTransient(netlist, T / points, false, ts + T); !e.empty()) { r.error = e; return r; }
  if (ts > 0.0)
    if (std::string e = advanceTo(netlist, ts, osc ? record : std::function<bool(const SolverStep &)>{}); !e.empty()) {
      r.error = "pss stabilisation: " + e;
      return r;
    }
  if (osc) {
    // The period from the last rising crossings of the mean of the last three guessed periods (else the guess)
    double lo = 1e300, hi = -1e300, sum = 0, w = 0;
    for (size_t k = 1; k < wave.size(); ++k)
      if (wave[k].first > ts - 3 * T) {
        const double dt = wave[k].first - wave[k - 1].first;
        sum += 0.5 * (wave[k].second + wave[k - 1].second) * dt;
        w += dt;
        lo = std::min(lo, wave[k].second), hi = std::max(hi, wave[k].second);
      }
    const double mean = w > 0 ? sum / w : 0.0;
    if (!(hi - lo > 10 * vntol_)) { r.error = "pss: v(oscnob) does not oscillate by tstab (it spans " + std::to_string(hi - lo) + " V)"; return r; }
    std::vector<double> rises;
    for (size_t k = 1; k < wave.size(); ++k)
      if (wave[k - 1].second < mean && wave[k].second >= mean)
        rises.push_back(wave[k - 1].first + (mean - wave[k - 1].second) / (wave[k].second - wave[k - 1].second) * (wave[k].first - wave[k - 1].first));
    if (rises.size() >= 2) T = rises.back() - rises[rises.size() - 2];
    bool below = lastSolution_[osc - 1] < mean, crossed = false;
    const std::string e = advanceTo(netlist, ts + 2 * T, [&](const SolverStep &s) {
      const double v = s.nodeVoltages[osc - 1];
      crossed = below && v >= mean;
      below = v < mean;
      return !crossed;
    });
    if (!crossed) { r.error = "pss: v(oscnob) does not rise through its mean after tstab" + (e.empty() ? "" : ": " + e); return r; }
    ts = tran_.t;
    if (moves()) return r;
  }
  std::vector<double> x = lastSolution_;
  const int n = (int)x.size(), nn = std::min(netlist.numGlobalNodes, n);
  const int nb = std::min(nn + branchCount(netlist), n);
  auto at = [&](double t, const std::vector<double> &v) {
    return SolverStep{t, {v.begin(), v.begin() + nn}, {0, 0.0, true}, netlist.globalBlock.topologyHash, {v.begin() + nn, v.begin() + nb}};
  };
  std::vector<double> times;  // the base run's accepted times
  std::vector<std::vector<double>> tickX;  // the base run's whole x at its ticks
  // One period from x0. The base run lands on every tick and records its steps; a replay takes exactly those
  // steps (h forced up to hMax, so each clipped call is one step)
  auto shoot = [&](const std::vector<double> &x0, bool replay, std::vector<SolverStep> *ticks) -> std::string {
    startTransient(netlist, x0, false, T / points, T, ts);
    if (replay) {
      struct Replay { bool &f; ~Replay() { f = false; } } on{replaySteps_ = true};
      for (double t : times) {
        tran_.h = tran_.hMax;
        if (std::string e = advanceTo(netlist, t, {}); !e.empty()) return e;
      }
      return "";
    }
    times.clear();
    if (ticks) ticks->assign(1, at(ts, x0)), tickX.assign(1, x0);
    for (int k = 1; k <= points; ++k)
      if (std::string e = advanceTo(netlist, ts + (k == points ? T : k * T / points), [&](const SolverStep &s) { times.push_back(s.time); return true; });
          !e.empty())
        return e;
      else if (ticks) ticks->push_back(at(tran_.t, lastSolution_)), tickX.push_back(lastSolution_);
    return "";
  };
  std::vector<SolverStep> ticks;
  // A = I - M (an oscillator's oscnob column: -dx/dt at T, its unknown the period), LU-factored in place (partial
  // pivoting, rows swapped as piv says); empty until the first Jacobian
  std::vector<double> A, dx(n);
  std::vector<int> piv(n);
  auto solve = [&](std::vector<double> &v) {
    for (int c = 0; c < n; ++c) {
      std::swap(v[c], v[piv[c]]);
      for (int i = c + 1; i < n; ++i) v[i] -= A[(size_t)i * n + c] * v[c];
    }
    for (int c = n - 1; c >= 0; --c) {
      for (int k = c + 1; k < n; ++k) v[c] -= A[(size_t)c * n + k] * v[k];
      v[c] /= A[(size_t)c * n + c];
    }
  };
  auto tol = [&](int i, double a, double b) { return reltol_ * std::max(std::abs(a), std::abs(b)) + (i < nn ? vntol_ : abstol_); };
  for (int it = 1;; ++it) {
    if (moves()) return r;
    if (std::string e = shoot(x, false, &ticks); !e.empty()) { r.error = "pss period run: " + e; return r; }
    const std::vector<double> y = lastSolution_;
    double worst = 0.0;
    for (int i = 0; i < n; ++i) worst = std::max(worst, std::abs(y[i] - x[i]) / tol(i, x[i], y[i]));
    r.iterations = it;
    r.residual = worst;
    // Converged when x repeats and Newton's estimate of its distance from the steady state, (I - M)^-1 (x(T) - x0),
    // is within the tolerance too: a slow mode (an RC of many periods) repeats closely long before it settles
    auto settled = [&] {
      if (A.empty() || worst > 1.0) return false;
      for (int i = 0; i < n; ++i) dx[i] = y[i] - x[i];
      solve(dx);
      for (int i = 0; i < n; ++i)  // an oscillator's period to RELTOL / 1000
        if (std::abs(dx[i]) > (i == osc - 1 ? reltol_ * 1e-3 * T : tol(i, x[i], y[i]))) return false;
      return true;
    };
    if (settled()) { r.period = std::move(ticks); r.states = std::move(tickX); r.t0 = ts; r.T = T; return r; }
    if (it == maxIterations) {
      std::ostringstream m;
      m << "pss did not converge in " << it << " Newton iterations (x(T) - x(0) is " << worst << " times its tolerance)";
      r.error = m.str();
      return r;
    }
    std::vector<double> xdot;  // an oscillator's dx/dt at T: one short step on from the base run's end
    if (osc) {
      const double dT = 1e-3 * T / points;
      if (std::string e = advanceTo(netlist, ts + T + dT, {}); !e.empty()) { r.error = "pss period derivative: " + e; return r; }
      for (int i = 0; i < n; ++i) xdot.push_back((lastSolution_[i] - y[i]) / (tran_.t - ts - T));
    }
    // Only an unknown that holds state has a column: one with charge or flux somewhere on the orbit (a nonzero column
    // of C(t) at a tick of the base run: a capacitor's node, an inductor's current, a device's charged internal node).
    // Another's (a source's current, a node of resistors and gates without charge) is algebraic, its column exactly
    // zero; a run of it would measure only Newton's tolerance, over its perturbation.
    std::vector<char> state(n, 0);
    {
      ACSystem sys;
      for (const auto &xs : tickX) {
        lastSolution_ = xs;
        if (acSystem(netlist, sys, true))
          for (size_t t = 0; t < sys.cv.size(); ++t) if (sys.cv[t] != 0.0 && sys.cc[t] < n) state[sys.cc[t]] = 1;
      }
    }
    // column j from a run of x + d e_j: a voltage (a node, a device's internal node) moved 0.1 mV, a current 1 uA
    A.assign((size_t)n * n, 0.0);
    for (int j = 0; j < n; ++j) {
      if (j == osc - 1) {
        for (int i = 0; i < n; ++i) A[(size_t)i * n + j] = -xdot[i];
        continue;
      }
      if (!state[j]) {
        A[(size_t)j * n + j] = 1.0;
        continue;
      }
      std::vector<double> xp = x;
      const double d = 1e-3 * std::abs(x[j]) + (j < nn || j >= nb ? 1e-4 : 1e-6);
      xp[j] += d;
      if (std::string e = shoot(xp, true, nullptr); !e.empty()) { r.error = "pss sensitivity run: " + e; return r; }
      for (int i = 0; i < n; ++i) A[(size_t)i * n + j] = (i == j) - (lastSolution_[i] - y[i]) / d;
    }
    for (int c = 0; c < n; ++c) {
      int p = c;
      for (int i = c + 1; i < n; ++i) if (std::abs(A[(size_t)i * n + c]) > std::abs(A[(size_t)p * n + c])) p = i;
      if (!(std::abs(A[(size_t)p * n + c]) > 1e-300)) { r.error = "pss: I - M is singular (an undamped mode at the period?)"; return r; }
      piv[c] = p;
      if (p != c) for (int k = 0; k < n; ++k) std::swap(A[(size_t)p * n + k], A[(size_t)c * n + k]);
      for (int i = c + 1; i < n; ++i) {
        double &f = A[(size_t)i * n + c];
        f /= A[(size_t)c * n + c];
        if (f != 0.0) for (int k = c + 1; k < n; ++k) A[(size_t)i * n + k] -= f * A[(size_t)c * n + k];
      }
    }
    for (int i = 0; i < n; ++i) dx[i] = y[i] - x[i];
    solve(dx);
    // A mode far slower than the period (a 1 GOhm / 1 F feedback: 1 - lambda ~ 1e-15) turns the small drift it leaves
    // into a step of kilovolts: no shooting resolves it, so it is refused, not taken. ponytail: the bound is 100 times
    // the nodes' range; a mode of 1e3 .. 1e6 periods converges, slower ones need tstab or a shorter time constant
    double range = 1.0, big = 0.0;
    int at = 0;
    for (int i = 0; i < nn; ++i) range = std::max({range, std::abs(x[i]), std::abs(y[i])});
    for (int i = 0; i < nn; ++i) if (i != osc - 1 && std::abs(dx[i]) > big) big = std::abs(dx[i]), at = i;
    if (big > 100 * range) {
      std::ostringstream m;
      m << "pss: Newton's step is " << big << " V at node " << at + 1 << " (the nodes span " << range
        << " V): a mode far slower than the period, a time constant beyond what one period resolves (a 1 GOhm / 1 F "
           "feedback?); shorten it, or bring the start nearer its steady state with tstab";
      r.error = m.str();
      return r;
    }
    // ponytail: the only damping is a period step held to 20 % of T (a far guess); a line search on |x(T) - x0| is
    // the upgrade if oscillators start too far from their orbit
    const double scale = osc && std::abs(dx[osc - 1]) > 0.2 * T ? 0.2 * T / std::abs(dx[osc - 1]) : 1.0;
    for (int i = 0; i < n; ++i) (i == osc - 1 ? T : x[i]) += scale * dx[i];
  }
}

std::string CircuitSim::lptv(TensorNetlist &netlist, const PssResult &pss, int K, bool noise, Lptv &out,
                             std::vector<std::vector<double>> *f, std::vector<std::vector<double>> *q) {
  out = {};
  const int N = (int)pss.states.size() - 1;  // the last tick is the first again
  if (K < 1) return "the sidebands are at least 1";
  if (f) f->resize(N), q->resize(N);
  if (!f && N < 4 * K + 1) return "the PSS has " + std::to_string(N) + " points; " + std::to_string(K) + " sidebands need at least " + std::to_string(4 * K + 1);
  out.n = systemSize(netlist);
  out.K = K;
  out.w0 = 2.0 * M_PI / pss.T;
  std::map<std::pair<int, int>, std::pair<std::vector<double>, std::vector<double>>> at;  // (r, c): G and C at each tick
  ACSystem sys;
  for (int k = 0; k < N; ++k) {
    lastSolution_ = pss.states[k];
    osdiFatal_.clear(), osdiNonFinite_.clear();
    if (!acSystem(netlist, sys, true, f ? &(*f)[k] : nullptr, q ? &(*q)[k] : nullptr)) return "the small-signal system at a tick failed";
    if (!osdiFatal_.empty()) return osdiFatal_;
    if (!osdiNonFinite_.empty()) return osdiNonFinite_;
    if (!sys.dv.empty() || !sys.fv.empty()) return "excess phase and XSPICE small-signal gains have no periodic form";
    auto entry = [&](int r, int c) -> std::pair<std::vector<double>, std::vector<double>> & {
      auto &e = at[{r, c}];
      if (e.first.empty()) e.first.assign(N, 0.0), e.second.assign(N, 0.0);
      return e;
    };
    for (int r = 0; r < out.n; ++r)
      for (int p = sys.G.row_pointer[r]; p < sys.G.row_pointer[r + 1]; ++p) entry(r, sys.G.col_indices[p]).first[k] += sys.G.values[p];
    for (size_t t = 0; t < sys.cv.size(); ++t) entry(sys.cr[t], sys.cc[t]).second[k] += sys.cv[t];
    if (noise) {
      out.gens.emplace_back();
      if (std::string e = noiseGenerators(netlist, out.gens.back(), true); !e.empty()) return e;
      if (out.gens.back().size() != out.gens.front().size()) return "the noise generators change between ticks";
    }
  }
  // harmonics -2K..2K of each entry, from its N equal ticks; a harmonic below 1e-13 of the entry's largest value is
  // rounding (a constant conductance's sidebands)
  auto dft = [&](const std::vector<double> &x) {
    std::vector<std::complex<double>> h(4 * K + 1);
    double big = 0;
    for (double v : x) big = std::max(big, std::abs(v));
    if (big == 0) return h;
    for (int q = -2 * K; q <= 2 * K; ++q) {
      std::complex<double> s = 0;
      for (int k = 0; k < N; ++k) s += x[k] * std::polar(1.0, -2 * M_PI * q * k / N);
      s /= N;
      h[q + 2 * K] = std::abs(s) > 1e-13 * big ? s : 0.0;
    }
    return h;
  };
  for (const auto &[rc, v] : at) out.entries.push_back({rc.first, rc.second, dft(v.first), dft(v.second)});
  return "";
}

Csr_matrix CircuitSim::lptvMatrix(const Lptv &L, double w, bool transpose) {
  const int n = L.n, K = L.K, Nt = (2 * K + 1) * n;
  MatrixConstructor M;
  M.setDimensions(2 * Nt, 2 * Nt);
  auto put = [&](int r, int c, double v) { if (v != 0.0) transpose ? M.add(c, r, v) : M.add(r, c, v); };
  for (const auto &e : L.entries)
    for (int m = -K; m <= K; ++m)
      for (int l = -K; l <= K; ++l) {
        const int q = m - l + 2 * K;
        if (!L.keep.empty() && !(L.keep[m + K] && L.keep[l + K])) continue;
        const std::complex<double> a = e.g[q] + std::complex<double>(0.0, w + (L.om.empty() ? m * L.w0 : L.om[m + K])) * e.cap[q];
        if (a == 0.0) continue;
        const int r = (m + K) * n + e.r, c = (l + K) * n + e.c;
        put(r, c, a.real());
        put(r + Nt, c + Nt, a.real());
        put(r, c + Nt, -a.imag());
        put(r + Nt, c, a.imag());
      }
  for (int m = -K; m <= K; ++m)
    if (!L.keep.empty() && !L.keep[m + K])
      for (int i = 0; i < n; ++i) put((m + K) * n + i, (m + K) * n + i, 1.0), put((m + K) * n + i + Nt, (m + K) * n + i + Nt, 1.0);
  return M.createCsr();
}

CircuitSim::PacResult CircuitSim::solvePac(TensorNetlist &netlist, const PssResult &pss, const std::vector<double> &freqs, int K) {
  PacResult r;
  Lptv L;
  if (std::string e = lptv(netlist, pss, K, false, L); !e.empty()) { r.error = "pac: " + e; return r; }
  const int n = L.n, Nt = (2 * K + 1) * n;
  const auto e = acExcitation(netlist);
  std::vector<double> b(2 * Nt, 0.0);
  for (int i = 0; i < n && i < (int)e.size(); ++i) b[K * n + i] = e[i].real(), b[K * n + i + Nt] = e[i].imag();
  for (double f : freqs) {
    const SolverResult s = solveLinear(lptvMatrix(L, 2 * M_PI * f, false), b);
    if (!s.converged || (int)s.solution.size() != 2 * Nt) { r.error = "pac: the conversion matrix is singular at f = " + std::to_string(f); return r; }
    auto &x = r.x.emplace_back(2 * K + 1, std::vector<std::complex<double>>(n));
    for (int m = 0; m <= 2 * K; ++m)
      for (int i = 0; i < n; ++i) x[m][i] = {s.solution[m * n + i], s.solution[m * n + i + Nt]};
  }
  return r;
}

CircuitSim::PnoiseResult CircuitSim::solvePnoise(TensorNetlist &netlist, const PssResult &pss, const std::vector<double> &freqs, int K,
                                                 int outNode, int refNode) {
  PnoiseResult r;
  if (outNode < 1 || outNode > netlist.numGlobalNodes || refNode < 0 || refNode > netlist.numGlobalNodes) { r.error = "pnoise output node out of range"; return r; }
  Lptv L;
  if (std::string e = lptv(netlist, pss, K, true, L); !e.empty()) { r.error = "pnoise: " + e; return r; }
  const int n = L.n, Nt = (2 * K + 1) * n, N = (int)L.gens.size(), G = (int)L.gens.front().size();
  const double f0 = 1.0 / pss.T;
  std::vector<double> bout(2 * Nt, 0.0);
  bout[K * n + outNode - 1] = 1.0;
  if (refNode > 0) bout[K * n + refNode - 1] = -1.0;
  // Each generator's modulation, the harmonics -2K..2K of sqrt(psd(t, f_ref)) over the ticks, once: a source is taken
  // separable (psd(t, f) = a(t) s(f)), so at f' it is these scaled by sqrt(s(f') / s(f_ref)), the shape read at the
  // tick where the source is largest. f_ref = f0 (a 1/f source is finite there)
  struct Mod { std::vector<std::complex<double>> M; int peak = 0; double ref = 0; };
  std::vector<Mod> mods(G);
  std::vector<double> amp(N);
  for (int j = 0; j < G; ++j) {
    for (int k = 0; k < N; ++k) {
      const auto &g = L.gens[k][j];
      amp[k] = std::sqrt(std::max(g.psdAt ? g.psdAt(f0) : g.psd, 0.0));
      if (amp[k] > amp[mods[j].peak]) mods[j].peak = k;
    }
    mods[j].ref = amp[mods[j].peak] * amp[mods[j].peak];
    mods[j].M.assign(4 * K + 1, 0.0);
    for (int q = -2 * K; q <= 2 * K; ++q) {
      std::complex<double> sum = 0;
      for (int k = 0; k < N; ++k) sum += amp[k] * std::polar(1.0, -2 * M_PI * q * k / N);
      mods[j].M[q + 2 * K] = sum / (double)N;
    }
  }
  std::vector<std::complex<double>> H(2 * K + 1);
  for (double f : freqs) {
    const SolverResult z = solveLinear(lptvMatrix(L, 2 * M_PI * f, true), bout);
    if (!z.converged || (int)z.solution.size() != 2 * Nt) { r.error = "pnoise: the conversion matrix is singular at f = " + std::to_string(f); return r; }
    // H_m(g): the transfer from a current into node g at f + m f0 to the output at f (the adjoint's conjugate)
    auto h = [&](int m, int g) {
      if (g <= 0) return std::complex<double>(0.0);
      const int i = (m + K) * n + g - 1;
      return std::conj(std::complex<double>(z.solution[i], z.solution[i + Nt])) * netScale(netlist, g - 1);
    };
    double S = 0.0;
    for (int j = 0; j < G; ++j) {
      const auto &g0 = L.gens[mods[j].peak][j];
      if (!(mods[j].ref > 0.0)) continue;
      for (int m = -K; m <= K; ++m) H[m + K] = h(m, g0.a) - h(m, g0.b);
      for (int l = -K; l <= K; ++l) {
        const double fl = std::abs(f + l * f0);
        if (g0.psdAt && !(fl > 0.0)) continue;  // flicker at 0 Hz
        const double shape = g0.psdAt ? std::sqrt(std::max(g0.psdAt(fl), 0.0) / mods[j].ref) : 1.0;
        std::complex<double> t = 0;
        for (int m = -K; m <= K; ++m) t += H[m + K] * mods[j].M[m - l + 2 * K];
        S += std::norm(t) * shape * shape;
      }
    }
    r.onoise.push_back(std::sqrt(S));
  }
  return r;
}

CircuitSim::HbResult CircuitSim::solveHb(TensorNetlist &netlist, const std::vector<double> &tones, const std::vector<int> &harms, int intmodmax,
                                         int maxIterations) {
  HbResult r;
  const int nt = (int)tones.size();
  if (nt == 0 || (int)harms.size() != nt) { r.error = "hb needs one harmonic count per tone"; return r; }
  for (int t = 0; t < nt; ++t)
    if (!(tones[t] > 0.0) || harms[t] < 1) { r.error = "hb needs tones > 0 and at least 1 harmonic of each"; return r; }
  // What has no charge of the voltages, or keeps a state of its own: refused, not balanced wrongly
  std::string held = netlist.digital ? "the XSPICE digital devices" : "";
  forEachBehav(netlist, [&](const Behavioural &b, const BranchSlot &, int) {
    if (b.cm) held = b.name + " (an XSPICE code model)";
    else if (b.expr)
      for (const auto &e : b.expr->n) if (e.op == acutesim::numparam::Expr::Time) held = b.name + " (an expression of time)";
  });
  forEachSwitch(netlist, [&](const SwitchRef &w, const std::array<int, 2> &) { if (w.s->vh != 0.0) held = w.s->name + " (a switch's hysteresis)"; });
  forEachJunction(netlist, [&](const Junction &j) {
    if (j.q && j.q->card.td > 0.0) held = j.q->instanceName + " (a BJT's excess phase)";
    if (j.d && j.d->card.qp()) held = j.d->instanceName + " (a diode's soft recovery, VP)";
    if (j.d && j.d->heat) held = j.d->instanceName + " (a diode's self-heating)";
  });
  forEachMosfet(netlist, [&](const Mosfet &m, const std::array<int, 4> &, const BlockState::DeviceCharge *) {
    if (mos1Params(m, gmin_).caps) held = m.instanceName + " (Meyer's capacitances of a MOS level 1-3, which have no charge; an OSDI model has)";
  });
  auto lines = [&](const TensorBlock &b) { if (!b.transmissionLines.empty() || !b.lossyLines.empty()) held = "a transmission line"; };
  lines(netlist.globalBlock);
  for (const auto &[name, blk] : netlist.blockDefinitions) lines(blk);
  if (!held.empty()) { r.error = "hb: " + held + " has no harmonic-balance form yet"; return r; }

  // The index set: m <-> the mix k by balanced mixed radix (digits -harms_t .. harms_t), its frequency and order
  long long Nll = 1;
  for (int t = 0; t < nt; ++t) Nll *= 2 * harms[t] + 1;
  if (Nll > 4097) { r.error = "hb: " + std::to_string(Nll) + " harmonics in all (the product of 2 harms + 1 over the tones); at most 4097"; return r; }
  const int N = (int)Nll, M = (N - 1) / 2;
  std::vector<double> om(N);
  std::vector<int> order(N);
  std::vector<char> keep(N);
  for (int m = -M; m <= M; ++m) {
    int rr = m + M, o = 0;
    double f = 0.0;
    for (int t = 0; t < nt; ++t) {
      const int d = rr % (2 * harms[t] + 1) - harms[t];
      rr /= 2 * harms[t] + 1;
      f += d * tones[t];
      o += std::abs(d);
    }
    om[m + M] = 2 * M_PI * f;
    order[m + M] = o;
    keep[m + M] = intmodmax <= 0 || o <= intmodmax;
  }
  std::vector<std::complex<double>> W(N);  // W[j] = e^(2 pi i j / N)
  for (int j = 0; j < N; ++j) W[j] = std::polar(1.0, 2 * M_PI * j / N);
  auto tw = [&](long long m, int j) { return W[((m * j) % N + N) % N]; };

  const SolverStep dc = solveDC(netlist);
  if (!dc.stats.converged) { r.error = "hb needs a DC operating point to start from, and it did not converge"; return r; }
  const int n = systemSize(netlist), nn = std::min(netlist.numGlobalNodes, n), Nt = N * n;
  if ((int)lastSolution_.size() != n) { r.error = "hb: the operating point does not cover the circuit's unknowns"; return r; }

  // E[m][row]: the sources' spectra, in the right-hand side's form (acExcitation's places)
  std::vector<std::vector<std::complex<double>>> E(N, std::vector<std::complex<double>>(n));
  const double T1 = 1.0 / tones[0];
  std::string bad;
  auto spectrum = [&](const auto &s, double dc, const std::function<void(int, std::complex<double>)> &place) {
    if (s.type.empty() || s.type == "DC") return place(0, dc);
    if (nt == 1) {  // one tone: the waveform over a period once its delays are past, sampled at the ticks
      double late = 0.0;
      if (s.type == "PULSE") late = s.pulse_td;
      else if (s.type == "SINE") late = s.sine_td;
      else if (s.type == "PWL" && !s.pwl_t.empty()) late = s.pwl_t.back();
      else if (s.type == "EXP") late = std::max(s.wf[2], s.wf[4]);
      else if (s.type == "SFFM" || s.type == "AM") late = s.wf[5];
      const double t0 = std::ceil(late / T1 - 1e-9) * T1;
      std::vector<double> v(N);
      double big = 0.0, off = 0.0;
      for (int j = 0; j < N; ++j) {
        v[j] = waveformValue(s, dc, t0 + j * T1 / N);
        big = std::max(big, std::abs(v[j]));
        off = std::max(off, std::abs(waveformValue(s, dc, t0 + T1 + j * T1 / N) - v[j]));
      }
      if (off > 1e-9 * big + 1e-15) { bad = s.name + " does not repeat with the period 1/f1"; return; }
      for (int m = -M; m <= M; ++m) {
        std::complex<double> a = 0.0;
        for (int j = 0; j < N; ++j) a += v[j] * tw(-m, j);
        if (std::abs(a) > 1e-14 * N * big) place(m, a / (double)N);
      }
      return;
    }
    if (s.type != "SINE" || s.sine_theta != 0.0) { bad = s.name + " is " + s.type + "; several tones take DC and undamped SIN sources"; return; }
    place(0, s.sine_vo);
    int at = 0;
    for (int m = 1; m <= M; ++m)
      if (keep[m + M] && std::abs(om[m + M] - 2 * M_PI * s.sine_freq) <= 1e-9 * 2 * M_PI * s.sine_freq && (!at || order[m + M] < order[at + M])) at = m;
    if (!at) { bad = s.name + "'s SIN at " + std::to_string(s.sine_freq) + " Hz is no kept mix of the tones"; return; }
    // vo + va sin(w (t - td) + phase): va/2 e^(j (phase - w td - pi/2)) at +w
    const auto p = std::polar(s.sine_va / 2, s.sine_phase * M_PI / 180.0 - 2 * M_PI * s.sine_freq * s.sine_td - M_PI / 2);
    place(at, p);
    place(-at, std::conj(p));
  };
  {
    int total = 0;
    for (const auto &sl : branchSlots(netlist, total)) {
      for (size_t i = 0; i < sl.blk->voltageSources.size(); ++i) {
        const auto &v = sl.blk->voltageSources[i];
        spectrum(v, v.voltage_V, [&](int m, std::complex<double> p) { E[m + M][sl.vs + i] += p; });
      }
      for (const auto &cs : sl.blk->currentSources) {
        const int a = sl.map(cs.nodePositive) - 1, b = sl.map(cs.nodeNegative) - 1;
        spectrum(cs, cs.current_A, [&](int m, std::complex<double> p) {
          if (a >= 0) E[m + M][a] -= cs.m * p * netScale(netlist, a);
          if (b >= 0) E[m + M][b] += cs.m * p * netScale(netlist, b);
        });
      }
    }
  }
  if (!bad.empty()) { r.error = "hb: " + bad; return r; }

  // x at the ticks from the phasors (complex unknown (m, i) at (m + M) n + i)
  auto ticks = [&](const std::vector<std::complex<double>> &Z) {
    std::vector<std::vector<double>> x(N + 1, std::vector<double>(n, 0.0));
    for (int j = 0; j < N; ++j)
      for (int m = -M; m <= M; ++m) {
        if (!keep[m + M]) continue;
        const auto w = tw(m, j);
        for (int i = 0; i < n; ++i) x[j][i] += (Z[(size_t)(m + M) * n + i] * w).real();
      }
    x[N] = x[0];
    return x;
  };
  auto tol = [&](int i, double a) { return reltol_ * std::abs(a) + (i < nn ? vntol_ : abstol_); };
  // Newton at the sources' AC part scaled by alpha, from X; true when it converged (X then the solution)
  auto newton = [&](double alpha, std::vector<std::complex<double>> &X) -> std::string {
    for (int it = 1; it <= maxIterations; ++it) {
      ++r.iterations;
      PssResult orbit;
      orbit.T = T1;
      orbit.states = ticks(X);
      Lptv L;
      std::vector<std::vector<double>> fs, qs;
      if (std::string e = lptv(netlist, orbit, M, false, L, &fs, &qs); !e.empty()) return e;
      L.om = om;
      L.keep = keep;
      std::vector<double> b(2 * (size_t)Nt, 0.0);
      for (int m = -M; m <= M; ++m) {
        if (!keep[m + M]) continue;
        const std::complex<double> jw(0.0, om[m + M]);
        for (int i = 0; i < n; ++i) {
          std::complex<double> F = 0.0;
          for (int j = 0; j < N; ++j) F += (fs[j][i] + jw * qs[j][i]) * tw(-m, j);
          F = F / (double)N - (m == 0 ? 1.0 : alpha) * E[m + M][i];
          if (!std::isfinite(F.real()) || !std::isfinite(F.imag())) return "a non-finite residual";
          b[(size_t)(m + M) * n + i] = -F.real();
          b[(size_t)(m + M) * n + i + Nt] = -F.imag();
        }
      }
      const SolverResult s = solveLinear(lptvMatrix(L, 0.0, false), b);
      if (!s.converged || (int)s.solution.size() != 2 * Nt) return "the conversion matrix is singular";
      std::vector<std::complex<double>> dX(Nt);
      for (int m = -M; m <= M; ++m)  // the update of a real signal: dX_-m = conj(dX_m), its rounding averaged out
        for (int i = 0; i < n; ++i) {
          const size_t a = (size_t)(m + M) * n + i, c = (size_t)(-m + M) * n + i;
          dX[a] = 0.5 * (std::complex<double>(s.solution[a], s.solution[a + Nt]) + std::conj(std::complex<double>(s.solution[c], s.solution[c + Nt])));
        }
      // A step that moves a node more than 1 V at some tick is scaled to 1 V (the junctions' exponentials, as
      // ngspice's limiting does for DC Newton); converged when a full step moves every unknown within tolerance
      const auto x = ticks(X), dx = ticks(dX);
      double big = 0.0;
      bool small = true;
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < n; ++i) {
          if (i < nn) big = std::max(big, std::abs(dx[j][i]));
          small = small && std::abs(dx[j][i]) <= tol(i, x[j][i]);
        }
      const double scale = big > 1.0 ? 1.0 / big : 1.0;
      for (size_t a = 0; a < dX.size(); ++a) X[a] += scale * dX[a];
      if (small && it > 1) return "";
    }
    return "no convergence in " + std::to_string(maxIterations) + " Newton iterations";
  };
  std::vector<std::complex<double>> X(Nt);
  for (int i = 0; i < n; ++i) X[(size_t)M * n + i] = lastSolution_[i];
  if (std::string e = newton(0.0, X); !e.empty()) { r.error = "hb at the sources' DC values: " + e; return r; }
  // the AC part in full, else ramped: a failed step back to the last solution, a quarter as long
  double done = 0.0, step = 1.0;
  std::string last;
  while (done < 1.0) {
    const double a = std::min(1.0, done + step);
    std::vector<std::complex<double>> Y = X;
    if (std::string e = newton(a, Y); e.empty()) X = std::move(Y), done = a, step *= 2;
    else if ((step /= 4) < 1e-4) { r.error = "hb: " + e + " (the sources' AC part ramped to " + std::to_string(done) + ")"; return r; }
  }

  // The one-sided spectrum: mixes at the same frequency (commensurate tones) summed, peak phasors
  std::vector<std::pair<double, int>> fm;
  for (int m = -M; m <= M; ++m)
    if (keep[m + M] && om[m + M] >= -1e-9 * 2 * M_PI * tones[0]) fm.push_back({std::max(0.0, om[m + M] / (2 * M_PI)), m});
  std::sort(fm.begin(), fm.end());
  const double ftol = 1e-9 * *std::max_element(tones.begin(), tones.end());
  for (const auto &[f, m] : fm) {
    if (r.freqs.empty() || f - r.freqs.back() > ftol) r.freqs.push_back(f), r.X.emplace_back(n, 0.0);
    const double k = f > ftol ? 2.0 : 1.0;
    for (int i = 0; i < n; ++i) r.X.back()[i] += k * X[(size_t)(m + M) * n + i];
  }
  if (nt == 1) r.ticks = ticks(X);
  return r;
}

CircuitSim::StbResult CircuitSim::solveStb(TensorNetlist &netlist, const std::vector<double> &freqs, const std::string &probe) {
  StbResult r;
  ACSystem sys;
  if (!acSystem(netlist, sys)) { r.error = "stb needs a converged DC operating point"; return r; }
  const int n = sys.n;
  const auto ev = acExcitation(netlist, probe);  // the probe alone, 1 V: the voltage injection
  if (ev.empty()) { r.error = "stb probe '" + probe + "' is not a voltage source of the circuit"; return r; }
  int total = 0, x = -1, y = -1, row = -1;
  const auto blocks = branchSlots(netlist, total);
  for (const auto &sl : blocks)
    for (size_t i = 0; i < sl.blk->voltageSources.size(); ++i)
      if (sl.blk->voltageSources[i].name == probe) {
        x = sl.map(sl.blk->voltageSources[i].nodePositive) - 1;
        y = sl.map(sl.blk->voltageSources[i].nodeNegative) - 1;
        row = sl.vs + (int)i;
      }
  if (x < 0) { r.error = "stb probe '" + probe + "': its + node (the loop's input) is ground"; return r; }
  std::vector<std::complex<double>> ei(total);  // 1 A into x: the current injection
  ei[x] += netScale(netlist, x);
  auto real2 = [n](const std::vector<std::complex<double>> &e) {
    std::vector<double> b(2 * n);
    for (int i = 0; i < n && i < (int)e.size(); ++i) b[i] = e[i].real(), b[i + n] = e[i].imag();
    return b;
  };
  const auto bv = real2(ev), bi = real2(ei);
  for (double f : freqs) {
    const auto A = acMatrix(sys, 2.0 * M_PI * f, false);
    const SolverResult sv = solveLinear(A, bv), si = solveLinear(A, bi);
    if (!sv.converged || !si.converged) { r.error = "stb: the small-signal system is singular at " + std::to_string(f) + " Hz"; return r; }
    auto at = [&](const SolverResult &s, int k) { return k < 0 ? std::complex<double>() : std::complex<double>(s.solution[k], s.solution[k + n]); };
    const std::complex<double> vx = at(sv, x), vy = at(sv, y), ip = at(si, row);
    const std::complex<double> tv = -vy / vx, one(1.0);
    // T = (Tv Ti - 1)/(Tv + Ti + 2) times (1 - ip)/(1 - ip): no 0/0 where the loop's input draws no current (ip = 1)
    r.tv.push_back(tv);
    r.ti.push_back(ip / (one - ip));
    r.loopGain.push_back((tv * ip - (one - ip)) / ((tv + 2.0) * (one - ip) + ip));
  }
  return r;
}

namespace {
using Cplx = std::complex<double>;
using CMatrix = std::vector<Cplx>;  // n by n, row major

CMatrix times(const CMatrix &a, const CMatrix &b, int n) {
  CMatrix c(a.size());
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < n; ++k)
      for (int j = 0; j < n; ++j) c[i * n + j] += a[i * n + k] * b[k * n + j];
  return c;
}
// Gauss-Jordan with partial pivoting; every entry infinite when there is no inverse
CMatrix inverse(CMatrix a, int n) {
  CMatrix r(a.size());
  double scale = 0.0;
  for (const Cplx &v : a) scale = std::max(scale, std::abs(v));
  for (int i = 0; i < n; ++i) r[i * n + i] = 1.0;
  for (int c = 0; c < n; ++c) {
    int p = c;
    for (int i = c + 1; i < n; ++i) if (std::abs(a[i * n + c]) > std::abs(a[p * n + c])) p = i;
    if (!(std::abs(a[p * n + c]) > 1e-13 * scale)) return CMatrix(a.size(), std::numeric_limits<double>::infinity());
    for (int j = 0; j < n; ++j) std::swap(a[c * n + j], a[p * n + j]), std::swap(r[c * n + j], r[p * n + j]);
    const Cplx d = 1.0 / a[c * n + c];
    for (int j = 0; j < n; ++j) a[c * n + j] *= d, r[c * n + j] *= d;
    for (int i = 0; i < n; ++i) {
      if (i == c) continue;
      const Cplx f = a[i * n + c];
      for (int j = 0; j < n; ++j) a[i * n + j] -= f * a[c * n + j], r[i * n + j] -= f * r[c * n + j];
    }
  }
  return r;
}
}  // namespace

CircuitSim::SpResult CircuitSim::solveSp(TensorNetlist &netlist, const std::vector<double> &freqs, bool noise) {
  SpResult r;
  struct Port { std::string name; int plus, minus; double z0; };
  std::map<int, Port> byNumber;
  int total = 0;
  for (const auto &sl : branchSlots(netlist, total))
    for (const auto &v : sl.blk->voltageSources) {
      if (!v.port) continue;
      if (!byNumber.emplace(v.port, Port{v.name, sl.map(v.portNode), sl.map(v.nodeNegative), v.z0}).second) {
        r.error = "sp: two sources are port " + std::to_string(v.port);
        return r;
      }
    }
  const int np = r.ports = (int)byNumber.size();
  if (!np) { r.error = "sp needs a port: a voltage source with PORTNUM 1"; return r; }
  if (byNumber.rbegin()->first != np) { r.error = "sp: the ports are numbered 1 to " + std::to_string(np) + ", one each"; return r; }
  if (noise && np != 2) { r.error = "sp: its noise figure is between two ports, and there are " + std::to_string(np); return r; }
  std::vector<Port> ports;
  for (const auto &[n, p] : byNumber) ports.push_back(p);
  ACSystem sys;
  if (!acSystem(netlist, sys)) { r.error = "sp needs a converged DC operating point"; return r; }
  const int n = sys.n;
  std::vector<std::vector<double>> drive;
  for (const Port &p : ports) {
    const auto e = acExcitation(netlist, p.name);
    std::vector<double> b(2 * n);
    for (int i = 0; i < n && i < (int)e.size(); ++i) b[i] = e[i].real(), b[i + n] = e[i].imag();
    drive.push_back(std::move(b));
  }
  std::vector<NoiseGen> gens;
  if (noise)
    if (r.error = noiseGenerators(netlist, gens, true); !r.error.empty()) return r;
  std::unique_ptr<ContractionPlan> adjointPlan;
  auto at = [&](const std::vector<double> &x, int g) { return g > 0 ? Cplx(x[g - 1], x[g - 1 + n]) : Cplx(); };
  for (double f : freqs) {
    const double w = 2.0 * M_PI * f;
    const auto A = acMatrix(sys, w, false);
    CMatrix s(np * np), one(np * np);
    for (int j = 0; j < np; ++j) {
      const SolverResult x = solveLinear(A, drive[j]);
      if (!x.converged || (int)x.solution.size() != 2 * n) { r.error = "sp: the small-signal system is singular at " + std::to_string(f) + " Hz"; return r; }
      for (int i = 0; i < np; ++i)
        s[i * np + j] = (2.0 * (at(x.solution, ports[i].plus) - at(x.solution, ports[i].minus)) - (i == j ? 1.0 : 0.0)) * std::sqrt(ports[j].z0 / ports[i].z0);
      one[j * np + j] = 1.0;
    }
    // Y = G (1 - S)(1 + S)^-1 G and Z = R (1 - S)^-1 (1 + S) R, with G = 1/sqrt(Z0) and R = sqrt(Z0)
    CMatrix less(np * np), more(np * np);
    for (int k = 0; k < np * np; ++k) less[k] = one[k] - s[k], more[k] = one[k] + s[k];
    const CMatrix moreInv = inverse(more, np), lessInv = inverse(less, np);
    const Cplx none(std::numeric_limits<double>::infinity(), 0.0);
    CMatrix y = std::isinf(moreInv[0].real()) ? CMatrix(np * np, none) : times(less, moreInv, np);
    CMatrix z = std::isinf(lessInv[0].real()) ? CMatrix(np * np, none) : times(lessInv, more, np);
    for (int i = 0; i < np; ++i)
      for (int j = 0; j < np; ++j) {
        const double q = std::sqrt(ports[i].z0 * ports[j].z0);
        if (!std::isinf(y[i * np + j].real())) y[i * np + j] /= q;
        if (!std::isinf(z[i * np + j].real())) z[i * np + j] *= q;
      }
    if (noise) {
      if (std::isinf(y[0].real())) { r.error = "sp: no admittance matrix at " + std::to_string(f) + " Hz, which the noise figure is reckoned from"; return r; }
      // each generator's voltage at each port, by the adjoint: with the ports loaded by their Z0, V = -(Y + G0)^-1 i
      const Csr_matrix AT = acMatrix(sys, w, true);
      if (!adjointPlan) adjointPlan = std::make_unique<ContractionPlan>(planContraction(AT));
      std::vector<std::vector<double>> z2;
      for (const Port &p : ports) {
        std::vector<double> b(2 * n);
        if (p.plus > 0) b[p.plus - 1] = 1.0;
        if (p.minus > 0) b[p.minus - 1] -= 1.0;
        SolverResult x = solveContraction(AT, b, *adjointPlan);
        if ((int)x.solution.size() != 2 * n) { r.error = "sp: linear solve failed at " + std::to_string(f) + " Hz"; return r; }
        z2.push_back(std::move(x.solution));
      }
      CMatrix cv(4);
      for (const auto &g : gens) {
        Cplx t[2];
        for (int i = 0; i < 2; ++i)  // the real system's transpose is the complex one's conjugate transpose: hence conj
          t[i] = std::conj(at(z2[i], g.a) * netScale(netlist, g.a - 1) - at(z2[i], g.b) * netScale(netlist, g.b - 1));
        const double psd = g.psdAt ? g.psdAt(f) : g.psd;
        for (int i = 0; i < 2; ++i)
          for (int j = 0; j < 2; ++j) cv[i * 2 + j] += psd * t[i] * std::conj(t[j]);
      }
      CMatrix m = y, mh(4);
      for (int i = 0; i < 2; ++i) m[i * 3] += 1.0 / ports[i].z0;
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) mh[i * 2 + j] = std::conj(m[j * 2 + i]);
      CMatrix cy = times(times(m, cv, 2), mh, 2);
      for (Cplx &v : cy) v /= 4.0 * PhysicsConstants::K_BOLTZMANN * 290.0;
      // Rn, the correlation admittance and the uncorrelated conductance (Rothe and Dahlke)
      const double c22 = std::max(cy[3].real(), 1e-300), rn = c22 / std::norm(y[2]), y0 = 1.0 / ports[0].z0;
      const Cplx ycor = y[0] - cy[1] / c22 * y[2];
      const double gu = std::max(0.0, cy[0].real() - rn * std::norm(y[0] - ycor));
      const Cplx yopt(std::sqrt(ycor.real() * ycor.real() + gu / rn), -ycor.imag());
      const double fmin = 1.0 + 2.0 * rn * (ycor.real() + yopt.real());
      r.rn.push_back(rn);
      r.nfmin.push_back(10.0 * std::log10(fmin));
      r.nf.push_back(10.0 * std::log10(fmin + rn / y0 * std::norm(y0 - yopt)));
      r.sopt.push_back((y0 - yopt) / (y0 + yopt));
    }
    r.s.push_back(std::move(s));
    r.y.push_back(std::move(y));
    r.z.push_back(std::move(z));
  }
  return r;
}

// The noise generators at lastSolution_: each a current noise of psd [A^2/Hz] (psdAt(f) when coloured) between global
// nodes a and b. switchesAsSolved: a switch's at its state (acSystem's), else at ROFF (ngspice's .noise)
std::string CircuitSim::noiseGenerators(TensorNetlist &netlist, std::vector<NoiseGen> &gens, bool switchesAsSolved) {
  gens.clear();
  const double kT4 = 4.0 * PhysicsConstants::K_BOLTZMANN * netlist.environment.ambient_temp_K;
  const double q2 = 2.0 * PhysicsConstants::Q_ELECTRON;
  auto V = [&](int g) { return g > 0 ? lastSolution_[g - 1] : 0.0; };
  int total = 0;
  for (const auto &sl : branchSlots(netlist, total)) {
    const auto &blk = *sl.blk;
    for (const auto &rr : blk.resistors)
      if (!rr.noiseless) gens.push_back({sl.map(rr.nodeTerminal1), sl.map(rr.nodeTerminal2), kT4 / rr.resistance_ohms});
    for (size_t i = 0; i < blk.switches.size(); ++i) {  // thermal noise of the conductance the small-signal matrix holds
      const auto &sw = blk.switches[i];
      const bool on = switchesAsSolved && sl.st && i < sl.st->swOn.size() && sl.st->swOn[i];
      gens.push_back({sl.map(sw.nodePos), sl.map(sw.nodeNeg), kT4 / (on ? sw.ron : sw.roff)});
    }
    for (const auto &m : blk.mosfets) {
      // ngspice's mos6 has no noise routine: a LEVEL 6 MOSFET would be silently noiseless there, so it fails here
      if (m.card.level == 6) return m.instanceName + ": MOS LEVEL 6 has no noise model";
      const int d = sl.map(m.drain), g = sl.map(m.gate), s = sl.map(m.source), b = sl.map(m.body);
      // channel gm = dI_drain/dV_gate (the bulk junctions do not see the gate)
      const double gm = mos1_currents(Dual<double>(V(d)), Dual<double>(V(g), 1.0), Dual<double>(V(s)),
                                      Dual<double>(V(b)), mos1Params(m, gmin_)).d.grad;
      gens.push_back({d, s, kT4 * (2.0 / 3.0) * std::abs(gm)});
      if (m.card.kf != 0.0) {  // flicker (ngspice mos1noise, as probed): 1e-3 KF |Id| / (Cox W Leff M f^AF)
        const auto p = mos1Params(m, gmin_);
        const double id = std::abs(mos1_currents(V(d), V(g), V(s), V(b), p).d);
        gens.push_back({d, s, 0.0, [k = 1e-3 * m.card.kf * id / p.cox, af = m.card.af](double f) { return k / std::pow(f, af); }});
      }
    }
  }
  // Diodes / BJTs (ngspice dionoise, bjtnoise): series-resistance thermal noise,
  // shot noise of the junction currents between the internal nodes
  forEachJunction(netlist, [&](const Junction &j) {
    if (j.d) {
      const auto m = j.d->heat ? diodeModel<double>(*j.d, devtemp::diodeAt(j.d->heat->law, j.d->heat->t0 + V(j.n[5])), gmin_)
                               : diodeModel(*j.d, gmin_);
      if (m.rs > 0.0) gens.push_back({j.n[0], j.n[2], kT4 / m.rs});
      const double vd = V(j.n[2]) - V(j.n[1]), id = diode_iq(vd, m).first;
      auto junction = [&](int a, double i) {  // shot 2q|I|, flicker M KF (|I|/M)^AF / f
        gens.push_back({a, j.n[1], q2 * std::abs(i)});
        if (j.d->card.kf != 0.0)
          gens.push_back({a, j.n[1], 0.0, [kf = j.d->card.kf, af = j.d->card.af, M = j.d->mult, i = std::abs(i)](double f) {
                            return M * kf * std::pow(std::max(i / M, 1e-38), af) / f; }});
      };
      junction(j.n[2], id);
      if (m.swSep) {  // the separate sidewall: RSW's thermal noise and its own junction's
        if (m.gsw > 0.0) gens.push_back({j.n[0], j.n[4], kT4 * m.gsw});
        junction(j.n[4], diode_sw_iq(vd, V(j.n[4]) - V(j.n[1]), m).first);
      }
      return;
    }
    if (j.f) {  // ngspice jfetnoi: channel 8kT gm/3 and flicker KF |Id|^AF / f between D and S (RD, RS are resistors)
      const auto m = jfetModel(*j.f, gmin_);
      const double t = m.type;
      auto eval = [&](double dv) {  // dv: vgs and vgd move together, i.e. vds is fixed (gm)
        return jfet_eval(Dual<double>(t * (V(j.n[1]) - V(j.n[2])), dv), Dual<double>(t * (V(j.n[1]) - V(j.n[0])), dv), m);
      };
      const auto e = eval(0.0);
      gens.push_back({j.n[0], j.n[2], kT4 * (2.0 / 3.0) * std::abs(eval(1.0).id.grad)});
      if (j.f->card.kf != 0.0)
        gens.push_back({j.n[0], j.n[2], 0.0, [kf = j.f->card.kf, af = j.f->card.af, M = j.f->m, id = std::abs(e.id.val)](double f) {
                          return M * kf * std::pow(std::max(id / M, 1e-38), af) / f; }});
      return;
    }
    const auto m = bjtModel(*j.q, gmin_);
    if (m.rc > 0.0) gens.push_back({j.n[0], j.n[7], kT4 / m.rc});  // RC: C to Cx (the intrinsic Rci makes no noise, as ngspice)
    if (m.re > 0.0) gens.push_back({j.n[2], j.n[6], kT4 / m.re});
    const double t = m.type;
    const auto e = bjt_gp(t * (V(j.n[5]) - V(j.n[6])), t * (V(j.n[5]) - V(j.n[4])), t * (V(j.n[1]) - V(j.n[4])),
                          t * j.subSign * (V(j.n[3]) - V(j.n[j.sub])), m);
    if (m.rb > 0.0) gens.push_back({j.n[1], j.n[5], kT4 / (m.varRb ? bjt_rbb(e.qb, e.cb, m) : m.rb)});
    if (j.q->card.kf != 0.0)  // flicker: M KF (|Ib|/M)^AF / f between B' and E'
      gens.push_back({j.n[5], j.n[6], 0.0, [kf = j.q->card.kf, af = j.q->card.af, M = j.q->m, ib = std::abs(e.cb)](double f) {
                        return M * kf * std::pow(std::max(ib / M, 1e-38), af) / f; }});
    gens.push_back({j.n[4], j.n[6], q2 * std::abs(e.cc)});
    gens.push_back({j.n[5], j.n[6], q2 * std::abs(e.cb)});
  });
  // OSDI devices: the model's own noise sources (white and flicker) at the OP
  forEachOsdi(netlist, [&](const OsdiRef &r) {
    std::vector<double> x(r.n.size());
    for (size_t k = 0; k < x.size(); ++k) x[k] = V(r.n[k]);
    r.in->gmin = gmin_;
    // the sources' densities at f, from one evaluation at the OP per frequency (all of the device's sources)
    struct At { double f = NAN; std::vector<osdi::Instance::NoiseGen> g; };
    auto at = std::make_shared<At>();
    const auto srcs = r.in->noise(x.data(), 1.0);
    for (size_t s = 0; s < srcs.size(); ++s) {
      auto node = [&](int l) { return l < 0 ? 0 : r.n[l]; };
      gens.push_back({node(srcs[s].a), node(srcs[s].b), 0.0, [in = r.in, x, at, s](double f) {
                        if (!(at->f == f)) { at->g = in->noise(x.data(), f); at->f = f; }
                        return at->g[s].psd; }});
    }
  });

  return "";
}

CircuitSim::NoiseResult CircuitSim::solveNoise(TensorNetlist &netlist, const std::vector<double> &freqs,
                                               int outNode, int refNode, const std::string &inputSource) {
  NoiseResult r;
  ACSystem sys;
  if (!acSystem(netlist, sys)) { r.error = "noise needs a converged DC operating point"; return r; }
  const int n = sys.n;
  const auto ein = acExcitation(netlist, inputSource);
  if (ein.empty()) { r.error = "noise input source '" + inputSource + "' not found"; return r; }
  if (outNode < 1 || outNode > netlist.numGlobalNodes || refNode < 0 || refNode > netlist.numGlobalNodes) {
    r.error = "noise output node out of range";
    return r;
  }

  std::vector<NoiseGen> gens;
  if (std::string e = noiseGenerators(netlist, gens, false); !e.empty()) { r.error = e; return r; }

  // ngspice Nintegrate: integral of a density varying as a power of f between points
  constexpr double kMinLog = 1e-38;
  auto nint = [&](double dens, double lnD, double lnLast, double lnF, double lnF0, double dF) {
    double ex = (lnD - lnLast) / (lnF - lnF0);
    if (std::abs(ex) < kMinLog) return dens * dF;
    const double a = std::exp(lnD - ex * lnF);
    ex += 1.0;
    if (std::abs(ex) < kMinLog) return a * (lnF - lnF0);
    return a * (std::exp(ex * lnF) - std::exp(ex * lnF0)) / ex;
  };

  std::vector<double> bin(2 * n, 0.0), bout(2 * n, 0.0), lnLast(gens.size());
  for (int i = 0; i < n; ++i) { bin[i] = ein[i].real(); bin[i + n] = ein[i].imag(); }
  bout[outNode - 1] = 1.0;
  if (refNode > 0) bout[refNode - 1] = -1.0;
  std::unique_ptr<ContractionPlan> adjointPlan;  // R^T has its own pattern
  double onTot = 0.0, inTot = 0.0, lnF0 = 0.0, f0 = 0.0;
  for (size_t k = 0; k < freqs.size(); ++k) {
    const double f = freqs[k], w = 2.0 * M_PI * f;
    const SolverResult fw = solveLinear(acMatrix(sys, w, false), bin);
    const Csr_matrix RT = acMatrix(sys, w, true);
    if (!adjointPlan) adjointPlan = std::make_unique<ContractionPlan>(planContraction(RT));
    const SolverResult z = solveContraction(RT, bout, *adjointPlan);
    if ((int)fw.solution.size() != 2 * n || (int)z.solution.size() != 2 * n) {
      r.error = "noise: linear solve failed at f=" + std::to_string(f);
      return r;
    }
    auto cx = [&](const std::vector<double> &x, int g) {
      return g > 0 ? std::complex<double>(x[g - 1], x[g - 1 + n]) : 0.0;
    };
    // the transfer from a current into node g: its adjoint entry, times g's KCL row scale (S3 quotient: 1/class size)
    auto zt = [&](int g) { return cx(z.solution, g) * netScale(netlist, g - 1); };
    const std::complex<double> H = cx(fw.solution, outNode) - cx(fw.solution, refNode);
    const double gainInv = 1.0 / std::max(std::norm(H), kMinLog), lnGainInv = std::log(gainInv);
    const double lnF = std::log(std::max(f, kMinLog));
    double S = 0.0;
    for (size_t g = 0; g < gens.size(); ++g) {
      const double dens = std::norm(zt(gens[g].a) - zt(gens[g].b)) *
                          (gens[g].psdAt ? gens[g].psdAt(f) : gens[g].psd);
      const double lnD = std::log(std::max(dens, kMinLog));
      if (k > 0) {
        onTot += nint(dens, lnD, lnLast[g], lnF, lnF0, f - f0);
        inTot += nint(dens * gainInv, lnD + lnGainInv, lnLast[g] + lnGainInv, lnF, lnF0, f - f0);
      }
      lnLast[g] = lnD;
      S += dens;
    }
    r.onoise.push_back(std::sqrt(S));
    r.inoise.push_back(std::sqrt(S * gainInv));
    lnF0 = lnF;
    f0 = f;
  }
  r.onoiseTotal = std::sqrt(onTot);
  r.inoiseTotal = std::sqrt(inTot);
  return r;
}

CircuitSim::PoleZeroResult CircuitSim::solvePoleZero(TensorNetlist &netlist, int inP, int inN, int outP, int outN,
                                                     bool volt, bool wantPoles, bool wantZeros) {
  PoleZeroResult r;
  ACSystem sys;
  if (!acSystem(netlist, sys)) { r.error = "pole-zero needs a converged DC operating point"; return r; }
  if (!sys.fv.empty()) { r.error = "pole-zero with an XSPICE int / d_dt / s_xfer is not supported yet"; return r; }
  const int n = sys.n, N = n + 1;
  // (G + sC) x = 0 bordered: column `in` (the input source's injection), row `row` (shorted input / nulled output)
  auto roots = [&](const std::vector<std::pair<int, double>> &col, const std::vector<std::pair<int, double>> &row,
                   double corner, std::vector<std::complex<double>> &out) {
    std::vector<double> A(N * N, 0.0), B(N * N, 0.0);
    for (int i = 0; i < n; ++i)
      for (int p = sys.G.row_pointer[i]; p < sys.G.row_pointer[i + 1]; ++p) A[i * N + sys.G.col_indices[p]] += sys.G.values[p];
    for (size_t t = 0; t < sys.cv.size(); ++t) B[sys.cr[t] * N + sys.cc[t]] += sys.cv[t];
    for (auto [i, v] : col) A[i * N + n] += v;
    for (auto [j, v] : row) A[n * N + j] += v;
    A[n * N + n] = corner;
    return acutesim::finiteRoots(std::move(A), std::move(B), N, out);
  };
  auto pair = [&](int a, int b) {
    std::vector<std::pair<int, double>> v;
    if (a > 0) v.push_back({a - 1, 1.0});
    if (b > 0) v.push_back({b - 1, -1.0});
    return v;
  };
  for (int nd : {inP, inN, outP, outN})
    if (nd < 0 || nd > netlist.numGlobalNodes) { r.error = "pole-zero node out of range"; return r; }
  // Open input: border with a unit diagonal, which adds no root. Shorted input: the bordered system is singular
  // when an ideal source already holds the pair (the short is then a no-op), so that case is the open matrix too.
  if (wantPoles) {
    if (volt) r.error = roots(pair(inP, inN), pair(inP, inN), 0.0, r.poles);
    if (!volt || !r.error.empty()) r.error = roots({}, {}, 1.0, r.poles = {});
  }
  if (r.error.empty() && wantZeros) {
    r.error = roots(pair(inP, inN), pair(outP, outN), 0.0, r.zeros);
    if (!r.error.empty() && volt) {  // a source already holds the input pair: its value is the input (rhs of its branch row)
      int total = 0;
      for (const auto &sl : branchSlots(netlist, total))
        for (size_t i = 0; i < sl.blk->voltageSources.size(); ++i) {
          const int p = sl.map(sl.blk->voltageSources[i].nodePositive), m = sl.map(sl.blk->voltageSources[i].nodeNegative);
          if ((p == inP && m == inN) || (p == inN && m == inP)) {
            r.zeros.clear();
            return r.error = roots({{sl.vs + (int)i, 1.0}}, pair(outP, outN), 0.0, r.zeros), r;
          }
        }
    }
  }
  return r;
}

CircuitSim::SensResult CircuitSim::solveSens(TensorNetlist &netlist, int outNode, int refNode, const std::string &outSource,
                                             const std::vector<SensParam> &params, int zeroParams,
                                             const std::function<bool(const SensParam &, TensorNetlist &)> &reparse) {
  SensResult r;
  ACSystem sys;
  if (!acSystem(netlist, sys)) { r.error = "sensitivity needs a converged DC operating point"; return r; }
  const int n = sys.n;
  auto &g = netlist.globalBlock;
  std::vector<double> e(n, 0.0);
  if (!outSource.empty()) {
    int total = 0;
    const int vs = branchSlots(netlist, total)[0].vs;
    const auto it = std::find_if(g.voltageSources.begin(), g.voltageSources.end(), [&](const VoltageSource &v) { return v.name == outSource; });
    if (it == g.voltageSources.end()) { r.error = ".sens i(" + outSource + "): no such voltage source at the top level"; return r; }
    e[vs + (it - g.voltageSources.begin())] = 1.0;
  } else {
    if (outNode > 0) e[outNode - 1] += 1.0;
    if (refNode > 0) e[refNode - 1] -= 1.0;
  }
  MatrixConstructor T;  // J^T
  T.setDimensions(n, n);
  for (int i = 0; i < n; ++i)
    for (int p = sys.G.row_pointer[i]; p < sys.G.row_pointer[i + 1]; ++p) T.add(sys.G.col_indices[p], i, sys.G.values[p]);
  const SolverResult adj = solveLinear(T.createCsr(), e);
  if ((int)adj.solution.size() != n) { r.error = "sensitivity: adjoint solve failed"; return r; }
  const std::vector<double> v(lastSolution_.begin(), lastSolution_.begin() + netlist.numGlobalNodes);
  auto lower = [](std::string s) { for (auto &c : s) c = (char)std::tolower((unsigned char)c); return s; };
  auto d = [&](ComponentType t, int idx) {
    const std::vector<double> b = sensRhs(netlist, t, idx, "R", v, n);
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += adj.solution[i] * b[i];
    return s;
  };
  auto add = [&](const std::string &name, double val) { r.names.push_back(lower(name)); r.values.push_back(val); };
  for (size_t i = 0; i < g.resistors.size(); ++i) {
    const double dR = d(ComponentType::RESISTOR, (int)i), R = g.resistors[i].resistance_ohms;
    add(g.resistors[i].name, dR);
    add(g.resistors[i].name + "_m", -R * dR);
    add(g.resistors[i].name + "_scale", R * dR);
  }
  for (size_t i = 0; i < g.voltageSources.size(); ++i) add(g.voltageSources[i].name, d(ComponentType::VSOURCE, (int)i));
  for (size_t i = 0; i < g.currentSources.size(); ++i) {
    const double dI = d(ComponentType::ISOURCE, (int)i);
    add(g.currentSources[i].name, dI);
    add(g.currentSources[i].name + "_m", g.currentSources[i].current_A * dI);
  }
  // Device parameters: dF/dp from the residuals of two re-parsed netlists at this operating point
  // ponytail: two parses and residuals per parameter (a PDK card has hundreds); an adjoint over Dual parameters
  // in the device kernels would be one pass.
  int failed = 0;
  const std::vector<double> &x0 = lastSolution_;
  for (const auto &p : params) {
    const double dp = 1e-6 * std::abs(p.value);
    std::vector<double> F[2];
    bool ok = (bool)reparse;
    for (int s = 0; s < 2 && ok; ++s) {
      SensParam q = p;
      q.value = p.value + (s ? -dp : dp);
      TensorNetlist nl;
      ok = reparse(q, nl) && systemSize(nl) == n;
      if (ok) { CircuitSim t; t.execMode = execMode; t.calculatePhysicalResiduals(nl, x0, 0.0, 0.0, &F[s]); }
    }
    if (!ok) { ++failed; continue; }
    double s = 0.0;  // the audit's residual is the current into each node: -F
    for (int i = 0; i < n; ++i) s += adj.solution[i] * (F[0][i] - F[1][i]) / (2.0 * dp);
    add(p.instance + (p.model ? ":" : "_") + p.param, s);
  }
  // ponytail: element values of top-level R, V and I, and top-level device parameters (instance ones: MOSFET W, L);
  // every other element (and any subcircuit instance) is counted, not guessed.
  auto note = [&](const std::string &kind, size_t count) { if (count) r.unsupported.push_back(std::to_string(count) + " " + kind); };
  note("switch(es)", g.switches.size()); note("controlled source(s)", g.voltageControlledVoltageSources.size() +
      g.voltageControlledCurrentSources.size() + g.currentControlledVoltageSources.size() + g.currentControlledCurrentSources.size());
  note("behavioural source(s)", g.behavioural.size()); note("transmission line(s)", g.transmissionLines.size());
  note("subcircuit instance(s)", netlist.instances.size());
  note("device parameter(s) at 0 (no relative step)", zeroParams);
  note("device parameter(s) whose perturbed netlist failed to parse", failed);
  if (!g.diodes.empty() || !g.bjts.empty() || !g.jfets.empty() || !g.osdiDevices.empty() || !g.mosfets.empty())
    r.unsupported.push_back("device instance parameter(s) other than MOSFET W/L (AREA, AD, AS, PD, PS, NRD, NRS, M, TEMP, ...)");
  return r;
}

CircuitSim::SensACResult CircuitSim::solveSensAC(TensorNetlist &netlist, int outNode, int refNode,
                                                 const std::string &outSource, const std::vector<double> &freqs,
                                                 const std::vector<SensParam> &params, int zeroParams,
                                                 const std::function<bool(const SensParam &, TensorNetlist &)> &reparse) {
  SensACResult r;
  ACSystem sys;
  if (!acSystem(netlist, sys)) { r.error = "AC sensitivity needs a converged DC operating point"; return r; }
  const int n = sys.n, nf = (int)freqs.size();
  auto &g = netlist.globalBlock;
  std::vector<double> c(n, 0.0);
  if (!outSource.empty()) {
    int total = 0;
    const int vs = branchSlots(netlist, total)[0].vs;
    const auto it = std::find_if(g.voltageSources.begin(), g.voltageSources.end(), [&](const VoltageSource &v) { return v.name == outSource; });
    if (it == g.voltageSources.end()) { r.error = ".sens i(" + outSource + "): no such voltage source at the top level"; return r; }
    c[vs + (it - g.voltageSources.begin())] = 1.0;
  } else {
    if (outNode > 0) c[outNode - 1] += 1.0;
    if (refNode > 0) c[refNode - 1] -= 1.0;
  }
  auto real2 = [&](const std::vector<std::complex<double>> &e) {  // [Re; Im]
    std::vector<double> v(2 * n);
    for (int i = 0; i < n; ++i) { v[i] = e[i].real(); v[n + i] = e[i].imag(); }
    return v;
  };
  auto mul = [](const Csr_matrix &A, const std::vector<double> &x) {
    std::vector<double> y(x.size(), 0.0);
    for (size_t i = 0; i + 1 < A.row_pointer.size(); ++i)
      for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p) y[i] += A.values[p] * x[A.col_indices[p]];
    return y;
  };
  // The response X and the adjoints of Re(out) and Im(out), per frequency
  const std::vector<double> e0 = real2(acExcitation(netlist));
  std::vector<std::vector<double>> X(nf), Lr(nf), Li(nf);
  for (int k = 0; k < nf; ++k) {
    const double w = 2.0 * M_PI * freqs[k];
    std::vector<double> cr(2 * n, 0.0), ci(2 * n, 0.0);
    for (int i = 0; i < n; ++i) { cr[i] = c[i]; ci[n + i] = c[i]; }
    X[k] = solveLinear(acMatrix(sys, w, false), e0).solution;
    const Csr_matrix T = acMatrix(sys, w, true);
    Lr[k] = solveLinear(T, cr).solution;
    Li[k] = solveLinear(T, ci).solution;
    if ((int)X[k].size() != 2 * n || (int)Lr[k].size() != 2 * n || (int)Li[k].size() != 2 * n) {
      r.error = "AC sensitivity: the AC system is singular at " + std::to_string(freqs[k]) + " Hz"; return r;
    }
  }
  const std::vector<double> x0 = lastSolution_;
  auto lower = [](std::string s) { for (auto &ch : s) ch = (char)std::tolower((unsigned char)ch); return s; };
  // d(out)/dp at every frequency from the two netlists p +- dp (nullptr row: the parameter could not be perturbed)
  auto derive = [&](TensorNetlist &a, TensorNetlist &b, double dp, std::vector<std::complex<double>> &row) {
    std::vector<double> Fa, Fb;
    { CircuitSim t; t.execMode = execMode; t.calculatePhysicalResiduals(a, x0, 0.0, 0.0, &Fa); }
    { CircuitSim t; t.execMode = execMode; t.calculatePhysicalResiduals(b, x0, 0.0, 0.0, &Fb); }
    std::vector<double> dF(n);  // the audit's residual is -F: J dx = dF
    for (int i = 0; i < n; ++i) dF[i] = (Fa[i] - Fb[i]) / (2.0 * dp);
    std::vector<double> dx(n, 0.0);
    if (std::any_of(dF.begin(), dF.end(), [](double v) { return v != 0.0; })) dx = solveLinear(sys.G, dF).solution;
    if ((int)dx.size() != n) return false;
    ACSystem sa, sb;
    auto linearised = [&](TensorNetlist &nl, double sign, ACSystem &out) {  // the AC system of nl at x0 + sign dp dx
      CircuitSim t;
      t.execMode = execMode;
      t.soaBlock = tensorizeNetlist(nl);  // R, D, M, Q stamp from the SoA tensors (solveDC builds them)
      t.scheduler.schedule(nl);
      t.lastSolution_ = x0;
      for (int i = 0; i < n; ++i) t.lastSolution_[i] += sign * dp * dx[i];
      return t.acSystem(nl, out);
    };
    if (!linearised(a, 1.0, sa) || !linearised(b, -1.0, sb)) return false;
    const std::vector<double> ea = real2(acExcitation(a)), eb = real2(acExcitation(b));
    row.assign(nf, 0.0);
    for (int k = 0; k < nf; ++k) {  // dX = R^-1 (de - dR X): d(out) = L . (de - dR X)
      const double w = 2.0 * M_PI * freqs[k];
      const std::vector<double> ya = mul(acMatrix(sa, w, false), X[k]), yb = mul(acMatrix(sb, w, false), X[k]);
      double re = 0.0, im = 0.0;
      for (int i = 0; i < 2 * n; ++i) {
        const double v = ((ea[i] - eb[i]) - (ya[i] - yb[i])) / (2.0 * dp);
        re += Lr[k][i] * v;
        im += Li[k][i] * v;
      }
      row[k] = {re, im};
    }
    return true;
  };
  auto add = [&](const std::string &name, const std::vector<std::complex<double>> &row, double scale) {
    r.names.push_back(lower(name));
    for (const auto &z : row) { r.values.push_back(scale * z.real()); r.imag.push_back(scale * z.imag()); }
  };
  int failed = 0;
  // An element value: the netlist copied with it changed (relative step, or 1e-6 at 0: AC magnitudes)
  auto element = [&](double &field, std::vector<std::complex<double>> &row) {
    const double p0 = field, dp = 1e-6 * (p0 != 0.0 ? std::abs(p0) : 1.0);
    field = p0 + dp; TensorNetlist a = netlist;
    field = p0 - dp; TensorNetlist b = netlist;
    field = p0;
    if (!derive(a, b, dp, row)) { ++failed; return false; }
    return true;
  };
  std::vector<std::complex<double>> row;
  for (auto &R : g.resistors)
    if (element(R.resistance_ohms, row)) { add(R.name, row, 1.0); add(R.name + "_m", row, -R.resistance_ohms); add(R.name + "_scale", row, R.resistance_ohms); }
  for (auto &C : g.capacitors)
    if (element(C.capacitance_farads, row)) { add(C.name, row, 1.0); add(C.name + "_m", row, C.capacitance_farads); add(C.name + "_scale", row, C.capacitance_farads); }
  for (auto &L : g.inductors)
    if (element(L.inductance_henries, row)) { add(L.name, row, 1.0); add(L.name + "_m", row, -L.inductance_henries); add(L.name + "_scale", row, L.inductance_henries); }
  for (auto &V : g.voltageSources) {
    if (element(V.voltage_V, row)) add(V.name, row, 1.0);
    if (element(V.ac_mag, row)) add(V.name + "_acmag", row, 1.0);
  }
  for (auto &I : g.currentSources) {
    if (element(I.current_A, row)) { add(I.name, row, 1.0); add(I.name + "_m", row, I.current_A); }
    if (element(I.ac_mag, row)) add(I.name + "_acmag", row, 1.0);
  }
  for (const auto &p : params) {
    const double dp = 1e-6 * std::abs(p.value);
    SensParam qa = p, qb = p;
    qa.value += dp; qb.value -= dp;
    TensorNetlist a, b;
    if (!reparse || !reparse(qa, a) || !reparse(qb, b) || systemSize(a) != n || systemSize(b) != n || !derive(a, b, dp, row)) { ++failed; continue; }
    add(p.instance + (p.model ? ":" : "_") + p.param, row, 1.0);
  }
  // ponytail: top-level elements and devices only, as solveSens
  auto note = [&](const std::string &kind, size_t count) { if (count) r.unsupported.push_back(std::to_string(count) + " " + kind); };
  note("switch(es)", g.switches.size()); note("controlled source(s)", g.voltageControlledVoltageSources.size() +
      g.voltageControlledCurrentSources.size() + g.currentControlledVoltageSources.size() + g.currentControlledCurrentSources.size());
  note("behavioural source(s)", g.behavioural.size()); note("transmission line(s)", g.transmissionLines.size());
  note("mutual inductance(s)", g.mutualInductors.size());
  note("subcircuit instance(s)", netlist.instances.size());
  note("device parameter(s) at 0 (no relative step)", zeroParams);
  note("parameter(s) whose perturbed netlist failed", failed);
  if (!g.diodes.empty() || !g.bjts.empty() || !g.jfets.empty() || !g.osdiDevices.empty() || !g.mosfets.empty())
    r.unsupported.push_back("device instance parameter(s) other than MOSFET W/L (AREA, AD, AS, PD, PS, NRD, NRS, M, TEMP, ...)");
  return r;
}

CircuitSim::TFResult CircuitSim::solveTF(TensorNetlist &netlist, int outNode, int refNode, const std::string &outSource,
                                         const std::string &inSource) {
  TFResult r;
  ACSystem sys;
  if (!acSystem(netlist, sys)) { r.error = "transfer function needs a converged DC operating point"; return r; }
  const int n = sys.n;
  const auto &g = netlist.globalBlock;
  int total = 0;
  const int vs = branchSlots(netlist, total)[0].vs;
  auto branch = [&](const std::string &name) {
    for (size_t i = 0; i < g.voltageSources.size(); ++i) if (g.voltageSources[i].name == name) return vs + (int)i;
    return -1;
  };
  const auto cs = std::find_if(g.currentSources.begin(), g.currentSources.end(), [&](const CurrentSource &c) { return c.name == inSource; });
  const int inBr = branch(inSource), outBr = outSource.empty() ? -1 : branch(outSource);
  if (inBr < 0 && cs == g.currentSources.end()) { r.error = ".tf: no source " + inSource + " at the top level"; return r; }
  if (!outSource.empty() && outBr < 0) { r.error = ".tf i(" + outSource + "): no such voltage source at the top level"; return r; }
  auto at = [](const std::vector<double> &x, int node) { return node > 0 ? x[node - 1] : 0.0; };
  auto inject = [](std::vector<double> &b, int from, int to) {  // 1 A out of node `from` into node `to`
    if (from > 0) b[from - 1] -= 1.0;
    if (to > 0) b[to - 1] += 1.0;
  };
  // A V source's branch current i per volt of its own value: the impedance it sees is -1/i (ngspice's input impedance).
  auto zBranch = [](double i) { return std::fabs(i) < 1e-20 ? 1e20 : -1.0 / i; };
  std::vector<double> b(n, 0.0);
  if (inBr >= 0) b[inBr] = 1.0; else inject(b, cs->nodePositive, cs->nodeNegative);  // a unit input
  std::vector<double> x = solveLinear(sys.G, b).solution;
  if ((int)x.size() != n) { r.error = ".tf: the small-signal system is singular"; return r; }
  r.gain = outBr >= 0 ? x[outBr] : at(x, outNode) - at(x, refNode);
  r.zin = inBr >= 0 ? zBranch(x[inBr]) : at(x, cs->nodeNegative) - at(x, cs->nodePositive);
  if (outBr >= 0 && outBr == inBr) { r.zout = r.zin; return r; }
  std::fill(b.begin(), b.end(), 0.0);
  if (outBr >= 0) b[outBr] = 1.0; else inject(b, outNode, refNode);  // a unit test source at the output
  x = solveLinear(sys.G, b).solution;
  if ((int)x.size() != n) { r.error = ".tf: the small-signal system is singular"; return r; }
  // ngspice reads an i(vsrc) output impedance as 1/max(1e-20, i): 1e20 for every passive load. This is -1/i, the
  // impedance at the source's terminals, as for the input.
  r.zout = outBr >= 0 ? zBranch(x[outBr]) : at(x, refNode) - at(x, outNode);
  return r;
}

bool CircuitSim::coldStartSweep(TensorNetlist &netlist, double totalTime,
                                int nSubsteps,
                                std::vector<double> &finalVoltages, double t0) {
  if (nSubsteps <= 0 || totalTime <= 0.0 || netlist.numGlobalNodes == 0)
    return false;

  // All micro-steps use Backward Euler (GEAR_1_EULER).
  // The caller already set this before invoking coldStartSweep.
  const double dt_sub = totalTime / static_cast<double>(nSubsteps);

  // Seed from the last full solution (node voltages + branch currents)
  const int nTot = systemSize(netlist);
  std::vector<double> nrEstimate = transientSeed(netlist, nTot);

  for (int k = 0; k < nSubsteps; ++k) {
    // Sync soaBlock capacitor/inductor history from AoS netlist state.
    // This must happen at the start of each sub-step so stampAllElements
    // uses the correct companion-model source term for this micro-step.
    loadSoAFromNetlist(netlist);

    integrator->prepareStep(dt_sub);

    // Inner NR loop — identical structure to the one in stepTransient.
    syncJunctionLimits(netlist, nrEstimate);
    bool nrConverged = false;
    SolverResult subResult{};
    for (int iteration = 0; iteration < nrLimit(); ++iteration) {
      scheduler.schedule(netlist);
      matrixBuilder.clear();
      matrixBuilder.setDimensions(nTot, nTot);
      rhsVector.assign(nTot, 0.0);

      cmFresh_ = iteration == 0;
      stampAllElements(netlist, dt_sub, nrEstimate, t0 + dt_sub * (k + 1));
      cmFresh_ = true;
      addDiagonalConditioning(netlist.numGlobalNodes, ptranGmin_);  // 0 except in a transient OP
      // (no node-to-ground gmin in transient: junction GMIN in the device
      // models keeps floating junction nodes referenced, like ngspice)

      Csr_matrix A = matrixBuilder.createCsr();

      subResult = solveLinear(A, rhsVector, kNewtonRefine);
      if (!subResult.converged) break;  // singular: this micro-step fails

      std::vector<double> v_new = subResult.solution;

      double kcl_error = kclExcess(netlist, v_new, A, dt_sub, t0 + dt_sub * (k + 1));
      if (checkConvergence(v_new, nrEstimate, kcl_error,
                           abstol_)) {
        nrEstimate = v_new;
        nrConverged = true;
        break;
      }
      nrEstimate = v_new;
    }

    if (!nrConverged) {
      // NR failed for this micro-step — abort the sweep.
      return false;
    }

    updateReactiveHistory(netlist, nrEstimate, dt_sub, t0 + dt_sub * (k + 1));
    lteController_.recordStep(dt_sub);
    // Note: Inductor history write-back is not performed here, consistent with
    // stepTransient which also does not write back inductorState in its main
    // history-update block.  The soaBlock re-sync at the top of each sub-step
    // reads the current hist.i[0] and hist.v[0] values correctly.
  }

  finalVoltages = nrEstimate;
  return true;
}

SolverStep CircuitSim::stepTransient(TensorNetlist &netlist, double timeStep,
                                     double currentTime) {
  if (netlist.numGlobalNodes == 0)
    return {currentTime, {}, {0, 0.0, true}, 0};

  bool isFirstTransientStep = !arbiterInitialized;
  // When coldStartSweep() succeeds it updates all capacitor history internally,
  // so we must skip the main NR while-loop and the post-convergence
  // history-update block below.  This flag is set to true only when the sweep
  // converges.
  bool isFirstTransientStepHandled = false;

  std::vector<double> finalVoltages;
  SolverResult lastResult{}; // zero-initialize: iterations=0,
                             // finalResidual=0.0, converged=false
  bool simulationConverged = false;
  double next_dt_suggestion = timeStep;

  if (!arbiterInitialized) {
    arbiter.initialize(netlist);
    arbiterInitialized = true;
    lteController_.reset();

    // M4: Enforce Formal Passivity
    if (!arbiter.checkPassivity(netlist)) {
      // Halt simulation if physically impossible device parameters found
      return {currentTime, {}, {0, 0.0, false}};
    }

    // Use Backward Euler for all cold-start micro-steps.  TRAPEZOIDAL's
    // companion current I_eq = -G_eq*v_prev - i_prev is zero when both
    // hist.v and hist.i are zero (cold start / UIC ic=0), which gives a
    // systematically wrong first-step solution.  BE's companion model
    // I_eq = 0 (purely a conductance C/h) is correct for a zero-IC start
    // and doesn't depend on i_prev at all.
    setIntegrationMethod(IntegrationType::GEAR_1_EULER);

    // SPICE3-accurate cold-start: divide the first transient step into
    // COLD_START_SUBSTEPS internal BE micro-steps (dt_init = tstep/100).
    // Each micro-step updates the AoS capacitor history so that by the end
    // the companion-model state matches what SPICE3 produces at t = tstep.
    std::vector<double> sweepVoltages;
    bool sweepOk =
        coldStartSweep(netlist, timeStep, COLD_START_SUBSTEPS, sweepVoltages, currentTime);
    if (sweepOk) {
      finalVoltages = sweepVoltages;
      simulationConverged = true;
      // Restore TRAPEZOIDAL now — hist.i has been recorded with BE formula
      // for all 100 micro-steps, so the next step can use the high-accuracy
      // second-order method with a valid hist.i.
      setIntegrationMethod(tranMethod_);
      isFirstTransientStepHandled = true;
    }
    // Fallback: if sweep failed (e.g. NR divergence on a stiff circuit),
    // isFirstTransientStepHandled remains false and the main NR loop below
    // executes a single BE step at timeStep — the original cold-start behavior.
  }

  // Initialize SoA Block for transient steps.
  // tensorizeNetlist() zero-inits v_prev/i_prev; we must carry the AoS history
  // (updated by the previous step's history-update loop) into the SoA arrays so
  // that stampSoABlock() uses the correct companion-model source term.
  loadSoAFromNetlist(netlist);

  double actualTimeStep = timeStep;
  int attempt = 0;
  const int MAX_ATTEMPTS = 4;

  // finalVoltages, lastResult, simulationConverged, next_dt_suggestion are
  // declared above (before the !arbiterInitialized block) so coldStartSweep can
  // populate them.

  if (!isFirstTransientStepHandled) {
    while (attempt < MAX_ATTEMPTS) {
      // each attempt starts from the accepted switch states
      forEachSwitch(netlist, [&](const SwitchRef &w, const std::array<int, 2> &) { *w.on = *w.prev; });
      integrator->prepareStep(actualTimeStep);

      const int nTot = systemSize(netlist);
      std::vector<double> nrEstimate = transientSeed(netlist, nTot);

      // Newton starts from the two last accepted solutions' dV/dt, extrapolated over this step (the step
      // clamped to 1 kV/s: no runaway from a fast edge)
      if (!prevVoltages_.empty() && prevVoltages_.size() == nrEstimate.size() && actualTimeStep > 0.0)
        for (size_t i = 0; i < nrEstimate.size(); ++i) {
          const double maxStep = 1000.0 * actualTimeStep;
          nrEstimate[i] += std::clamp(nrEstimate[i] - prevVoltages_[i], -maxStep, maxStep);
        }

      // ─── TAA: History Rejection ──────────────────────────────────────
      // Reject polynomial predictors for nodes undergoing violent switching.
      // Replaces their guess with first-order Euler to prevent NR divergence
      // without globally cutting the timestep.
      arbiter.rejectHistory(nrEstimate, actualTimeStep);

      bool nrConverged = false;
      syncJunctionLimits(netlist, nrEstimate);  // limit relative to this step's start
      for (int iteration = 0; iteration < nrLimit(); ++iteration) {
        scheduler.schedule(netlist);
        matrixBuilder.clear();
        matrixBuilder.setDimensions(nTot, nTot);
        rhsVector.assign(nTot, 0.0);

        cmFresh_ = iteration == 0;
        stampAllElements(netlist, actualTimeStep, nrEstimate,
                         currentTime + actualTimeStep);
        cmFresh_ = true;
        addDiagonalConditioning(netlist.numGlobalNodes, ptranGmin_);  // 0 except in a transient OP
        // (no node-to-ground gmin in transient: junction GMIN in the device
        // models keeps floating junction nodes referenced, like ngspice)

        Csr_matrix A = matrixBuilder.createCsr();

        lastResult = solveLinear(A, rhsVector, kNewtonRefine);
        if (!lastResult.converged) break;  // singular: a failed attempt (the step halves)

        std::vector<double> v_new = lastResult.solution;

        double kcl_error =
            kclExcess(netlist, v_new, A, actualTimeStep, currentTime + actualTimeStep);
        if (checkConvergence(v_new, nrEstimate, kcl_error,
                             abstol_)) {
          nrEstimate = v_new;
          nrConverged = true;
          break;
        }
        nrEstimate = v_new;
      }

      if (!nrConverged) {
        actualTimeStep *= 0.5;
        attempt++;
        continue;
      }

      // A switch toggled in a step much longer than the step/200 resolution: bisect to the
      // crossing. ngspice (whose steps are what the user's tstep allows) toggles at the end of
      // whichever step crosses; this lands within step/200 of the threshold instead.
      bool toggled = false;
      forEachSwitch(netlist, [&](const SwitchRef &w, const std::array<int, 2> &) { toggled = toggled || *w.on != *w.prev; });
      if (toggled && !replaySteps_ && tran_.step > 0.0 && actualTimeStep > tran_.step / 200.0) {
        actualTimeStep *= 0.5;
        continue;
      }

      // ─── Gap 5: LTE-Based Timestep Control ─────────────────────────────
      // Estimate local truncation error BEFORE the arbiter's stability check.
      // If LTE exceeds tolerance, reject the step and retry with smaller dt.
      auto lteResult = lteController_.estimateLTE(
          netlist, nrEstimate, actualTimeStep, integrator->getType(),
          [&](const std::function<void(double, const std::array<double, 3> &, double)> &visit) {
            // diode / BJT charge branches, internal nodes included (as the MOS branches)
            auto getV = [&](int n) { return n > 0 && n <= (int)nrEstimate.size() ? nrEstimate[n - 1] : 0.0; };
            forEachJunction(netlist, [&](const Junction &j) {
              if (!j.st || !junctionHasCharge(j)) return;
              std::array<double, kJT> x{};
              for (int k = 0; k < j.terms; ++k) x[k] = getV(j.n[k]);
              double v[5], q[5];
              const int K = junctionCharges(j, x, v, q);
              for (int k = 0; k < K; ++k) {
                const double dv = std::abs(v[k] - j.st->v[0][k]);
                visit(v[k], {j.st->v[0][k], j.st->v[1][k], j.st->v[2][k]}, dv > 1e-9 ? std::abs(q[k] - j.st->q[k]) / dv : 0.0);
              }
            });
            // OSDI devices: their local node voltages (the list this step's Newton stamped)
            for (const OsdiRef &r : osdiRefs_) {
              const osdi::Instance &in = *r.in;
              for (size_t k = 0; k < r.n.size(); ++k) visit(getV(r.n[k]), {in.vHist(0)[k], in.vHist(1)[k], in.vHist(2)[k]}, -1.0);
            }
          });

      if (!replaySteps_ && lteResult.requiresRejection && (lteHold_ == 0 || lteResult.deviceRejects)) {
        // LTE too large — timestep was too aggressive
        actualTimeStep = lteResult.suggestedDt;
        attempt++;
        continue;
      }

      // ponytail: no automatic TRAP -> GEAR_2 switch on "ringing" (here or for
      // arbiter suggestion 2 below). Every GEAR_2 formula (stamps, audit, history,
      // inductor rows) has constant-step BDF2 coefficients, and the switch came
      // when h was changing: each switch injected a jump (~40 mV in
      // hier_rc_ladder_pulse). Variable-step BDF2 coefficients are the upgrade.

      // Original arbiter stability analysis (energy monitor, Lyapunov check)
      // The arbiter tracks node voltages only (it re-initialises on a size change)
      int suggestion = arbiter.analyzeStability(
          netlist,
          std::vector<double>(nrEstimate.begin(), nrEstimate.begin() + netlist.numGlobalNodes),
          actualTimeStep, next_dt_suggestion);

      if (suggestion == 1 && !replaySteps_) {
        actualTimeStep *= 0.5;
        attempt++;
        continue;
      }

      // Use LTE-based timestep suggestion if it's more conservative
      double lte_dt =
          lteController_.suggestTimestep(actualTimeStep, lteResult.maxLTE,
                                         lteTolerance_, integrator->getType());
      if (lte_dt < next_dt_suggestion) {
        next_dt_suggestion = lte_dt;
      }

      finalVoltages = nrEstimate;
      simulationConverged = true;
      timeStep = next_dt_suggestion;
      break;
    }
  } // end if (!isFirstTransientStepHandled)

  // Hang Protection: Detect if timeStep has underflowed
  if (timeStep < 1e-18) {
    // Prevent infinite loop by returning failing step
    return {currentTime,
            std::vector<double>(netlist.numGlobalNodes, 0.0),
            {lastResult.iterations, lastResult.finalResidual, false}};
  }

  // When coldStartSweep() handled the first step, all capacitor history was
  // updated inside the sweep loop.  Skip the history-update block to avoid
  // double-updating the companion-model state.
  if (simulationConverged && !isFirstTransientStepHandled) {
    updateReactiveHistory(netlist, finalVoltages, actualTimeStep, currentTime + actualTimeStep);

    lteController_.recordStep(actualTimeStep);

    // Restore TRAPEZOIDAL after the first step (which used Backward Euler
    // for cold-start accuracy).  The restore must happen AFTER the cap
    // history update above so that hist.i is recorded with the BE formula,
    // not the TRAPEZOIDAL formula — otherwise i_prev would be doubled.
    if (isFirstTransientStep &&
        integrator->getType() == IntegrationType::GEAR_1_EULER) {
      setIntegrationMethod(tranMethod_);
    }

  }

  if (!simulationConverged)
    return {currentTime,
            std::vector<double>(netlist.numGlobalNodes, 0.0),
            {lastResult.iterations, lastResult.finalResidual, false},
            netlist.globalBlock.topologyHash};

  prevVoltages_ = finalVoltages;  // the dV/dt seed of the next step
  lastSolution_ = finalVoltages;                    // full x seeds the next step
  std::vector<double> branches(finalVoltages.begin() + std::min<size_t>(netlist.numGlobalNodes, finalVoltages.size()),
                               finalVoltages.begin() + std::min<size_t>(netlist.numGlobalNodes + branchCount(netlist), finalVoltages.size()));
  finalVoltages.resize(netlist.numGlobalNodes);     // API returns node voltages

  return {
      currentTime + actualTimeStep,
      finalVoltages,
      {lastResult.iterations, lastResult.finalResidual, simulationConverged},
      netlist.globalBlock.topologyHash,
      std::move(branches)};
}

