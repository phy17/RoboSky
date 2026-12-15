/**
 * Zero-Failure-Data VLA Support Probe & 2x2 Retry/Recovery Decision Engine.
 *
 * Implements the unified two-question decision rule:
 *   Q1 (In-Support?):   OOD(o) = (d_VLM > tau_vlm_q95) OR (m1 < tau_m1_q05) OR (m1 > tau_m1_q95)
 *   Q2 (State Changed?): displacement_mm >= tau_disp_mm (e.g., 34 mm)
 *
 * Four cells:
 *   1. In-Support & Changed   -> direct_retry (vla_act)
 *   2. In-Support & Unchanged -> local_nudge -> vla_act
 *   3. Out-of-Support & Reachable -> directed_sweep -> re_probe -> vla_act or abort
 *   4. Out-of-Support & Unreachable/Jammed -> abort_to_human
 */

class SupportProbeDecisionEngine {
  constructor(thresholds = {}) {
    this.tauVlm = thresholds.tauVlm ?? 0.0372;
    this.tauM1Low = thresholds.tauM1Low ?? 0.354;
    this.tauM1High = thresholds.tauM1High ?? 2.471;
    this.tauDispMm = thresholds.tauDispMm ?? 34.0;
    this.useVlmBranch = thresholds.useVlmBranch ?? true; // Set false for vision-only VLM prefixes (e.g. pi0)
  }

  evaluateProbe(obs) {
    const vlmOod = this.useVlmBranch && Number.isFinite(obs.d_vlm) && obs.d_vlm > this.tauVlm;
    const motorFreeze = Number.isFinite(obs.m1) && obs.m1 < this.tauM1Low;
    const motorThrash = Number.isFinite(obs.m1) && obs.m1 > this.tauM1High;
    const ood = Boolean(vlmOod || motorFreeze || motorThrash);

    let anomaly = "in_support";
    if (motorFreeze) anomaly = "motor_freeze_collapse";
    else if (motorThrash) anomaly = "motor_thrash_jam";
    else if (vlmOod) anomaly = "vlm_prefix_ood";

    return {
      ood,
      in_support: !ood,
      anomaly,
      flags: { vlm_ood: vlmOod, motor_freeze: motorFreeze, motor_thrash: motorThrash },
      metrics: { d_vlm: obs.d_vlm ?? null, m1: obs.m1 ?? null },
    };
  }

  /**
   * 2x2 unified decision helper exposed to the streaming LLM orchestrator.
   */
  recommendAction(probeResult, context = {}) {
    const dispMm = context.displacement_mm ?? Infinity;
    const reachable = context.reachable ?? true;
    const postSweep = Boolean(context.post_sweep);

    if (postSweep) {
      // Re-Probe after physical sweep: abort immediately if still OOD (dead-zone trap!)
      if (probeResult.ood) {
        return {
          cell: "out_of_support_post_sweep_deadzone",
          recommended_action: "abort",
          reason: `Re-Probe flagged still-OOD (${probeResult.anomaly}) after sweep; escalating to human.`,
        };
      }
      return {
        cell: "restored_in_support",
        recommended_action: "vla_act",
        reason: "Re-Probe confirmed object restored inside policy support; safe to retry VLA.",
      };
    }

    if (probeResult.in_support) {
      if (dispMm < this.tauDispMm) {
        return {
          cell: "in_support_unchanged",
          recommended_action: "nudge",
          reason: `In-support local-sticky failure (disp=${dispMm.toFixed(1)}mm < ${this.tauDispMm}mm); apply local perturbation before retry.`,
        };
      }
      return {
        cell: "in_support_changed",
        recommended_action: "vla_act",
        reason: "In-support and scene state changed; direct VLA retry recommended.",
      };
    }

    if (!reachable) {
      return {
        cell: "out_of_support_unreachable",
        recommended_action: "abort",
        reason: `Out-of-support (${probeResult.anomaly}) and outside reachable sweep envelope; abort immediately.`,
      };
    }

    return {
      cell: "out_of_support_reachable",
      recommended_action: "sweep",
      reason: `Out-of-support (${probeResult.anomaly}); execute directed RGB contact sweep toward workspace center then Re-Probe.`,
    };
  }

  /**
   * Expected total cost per failure incorporating human intervention cost C (seconds):
   *   E[Cost(C)] = E[T_rec] + (1 - Succ) * C
   */
  static expectedCost(successRate, meanRecoverySec, humanCostSec) {
    return meanRecoverySec + (1.0 - successRate) * humanCostSec;
  }
}

module.exports = { SupportProbeDecisionEngine };
