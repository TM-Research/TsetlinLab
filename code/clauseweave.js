/**
 * ClauseWeave — Exact Symbolic Distillation, Deficit Stratification,
 * Contrastive Counterfactual Search, and Four-Channel Transition Bridge
 * for Tabular Tsetlin Machines (FPTM & TMU).
 *
 * Pure, DOM-free module shared by viewer.html and viewer_modular/.
 */
(function (root) {
  "use strict";

  function reconstructClause(clause) {
    const byFeat = {};
    const lits = clause.literals || [];
    for (let i = 0; i < lits.length; i++) {
      const l = lits[i];
      const f = l.feature;
      let g = byFeat[f];
      if (!g) {
        g = { feature: f, lb: -Infinity, ub: Infinity, rawCount: 0, impossible: false };
        byFeat[f] = g;
      }
      g.rawCount++;
      const t = Number(l.threshold);
      if (l.operator === "≥" || l.geq === true) {
        if (t > g.lb) g.lb = t;
      } else {
        if (t < g.ub) g.ub = t;
      }
    }
    const feats = Object.keys(byFeat).sort();
    let impossible = false;
    let minBounds = 0;
    for (let i = 0; i < feats.length; i++) {
      const g = byFeat[feats[i]];
      if (g.lb >= g.ub) {
        g.impossible = true;
        impossible = true;
      }
      if (g.lb > -Infinity) minBounds++;
      if (g.ub < Infinity) minBounds++;
    }
    return { byFeat, feats, impossible, rawCount: lits.length, minBounds };
  }

  function buildReconstructionIndex(clauses) {
    const map = {};
    for (let i = 0; i < clauses.length; i++) {
      const c = clauses[i];
      map[c.id] = reconstructClause(c);
    }
    return map;
  }

  function computeDistillationStats(clauses, recIndex) {
    let rawLiterals = 0;
    let minBounds = 0;
    let impossibleClauses = 0;
    let totalFeats = 0;
    for (let i = 0; i < clauses.length; i++) {
      const c = clauses[i];
      const rec = recIndex ? recIndex[c.id] : reconstructClause(c);
      rawLiterals += rec.rawCount;
      minBounds += rec.minBounds;
      if (rec.impossible) impossibleClauses++;
      totalFeats += rec.feats.length;
    }
    const reductionPct = rawLiterals > 0 ? (100 * (rawLiterals - minBounds)) / rawLiterals : 0;
    const avgDistinctFeatures = clauses.length > 0 ? totalFeats / clauses.length : 0;
    return {
      numClauses: clauses.length,
      rawLiterals,
      minBounds,
      reductionPct,
      impossibleClauses,
      avgDistinctFeatures,
    };
  }

  function clauseDeficit(rec, fv) {
    let d = 0;
    const violatedFeats = [];
    for (let i = 0; i < rec.feats.length; i++) {
      const feat = rec.feats[i];
      const g = rec.byFeat[feat];
      const x = fv[feat];
      if (g.impossible) {
        d++;
        violatedFeats.push({ feat, lb: g.lb, ub: g.ub, val: x, dir: "impossible", dist: Infinity });
        continue;
      }
      const satLo = g.lb === -Infinity || x >= g.lb;
      const satHi = g.ub === Infinity || x < g.ub;
      if (!satLo || !satHi) {
        d++;
        const dir = !satLo ? "up" : "down";
        const dist = !satLo ? g.lb - x : x - g.ub;
        violatedFeats.push({ feat, lb: g.lb, ub: g.ub, val: x, dir, dist });
      }
    }
    return { d, violatedFeats };
  }

  function computeDeficitProfile(clauses, recIndex, fv, res, clsLabel) {
    const makeBucket = () => ({ count: 0, potentialWeight: 0, activeVote: 0 });
    const strata = [0, 1, 2, 3, 4].map((d) => ({
      d,
      label: d === 4 ? "d≥4" : "d=" + d,
      pos: makeBucket(),
      neg: makeBucket(),
    }));
    const nearMissPos = [];
    const nearMissNeg = [];

    for (let i = 0; i < clauses.length; i++) {
      const c = clauses[i];
      if (String(c.class) !== String(clsLabel)) continue;
      const rec = recIndex[c.id] || reconstructClause(c);
      const { d, violatedFeats } = clauseDeficit(rec, fv);
      const idx = d >= 4 ? 4 : d;
      const isPos = c.polarity === "positive";
      const bucket = isPos ? strata[idx].pos : strata[idx].neg;
      const w = Number(c.clamp || 1);
      const out = res.clauseOut && res.clauseOut[c.id] ? res.clauseOut[c.id].out : 0;
      bucket.count++;
      bucket.potentialWeight += w;
      bucket.activeVote += out;

      if (d === 1) {
        const entry = { clause: c, rec, clamp: w, out, missing: violatedFeats[0] };
        if (isPos) nearMissPos.push(entry);
        else nearMissNeg.push(entry);
      }
    }

    nearMissPos.sort((a, b) => b.clamp - a.clamp);
    nearMissNeg.sort((a, b) => b.clamp - a.clamp);
    return { clsLabel, strata, nearMissPos, nearMissNeg };
  }

  function fmtBound(v) {
    if (!Number.isFinite(v)) return v > 0 ? "+∞" : "−∞";
    return Number.isInteger(v) ? String(v) : String(+v.toPrecision(5));
  }

  function buildFeatureCandidates(featObj, curVal) {
    const thrs = (featObj.thresholds || []).slice().sort((a, b) => a - b);
    // deduplicate thresholds
    const u = [];
    for (let i = 0; i < thrs.length; i++) {
      if (i === 0 || thrs[i] !== thrs[i - 1]) u.push(thrs[i]);
    }
    if (!u.length) return [];
    const intervals = [];
    const d0 = Math.max(1e-3, 0.05 * (Math.abs(u[0]) + 1));
    const d1 = Math.max(1e-3, 0.05 * (Math.abs(u[u.length - 1]) + 1));
    // Interval 0: (-inf, u[0])
    intervals.push({ lo: -Infinity, hi: u[0], rep: u[0] - d0 });
    for (let i = 0; i < u.length - 1; i++) {
      intervals.push({ lo: u[i], hi: u[i + 1], rep: (u[i] + u[i + 1]) / 2 });
    }
    // Last interval: [u[last], +inf)
    intervals.push({ lo: u[u.length - 1], hi: Infinity, rep: u[u.length - 1] + d1 });

    // Pick closest point inside each interval to curVal (respecting < hi)
    const span = Math.max(1e-6, (featObj.range && featObj.range[1] - featObj.range[0]) || (u[u.length - 1] - u[0]) || 1);
    for (let i = 0; i < intervals.length; i++) {
      const iv = intervals[i];
      if (curVal >= iv.lo && curVal < iv.hi) {
        iv.isCurrent = true;
        iv.target = curVal;
        iv.normDist = 0;
      } else if (curVal < iv.lo) {
        iv.isCurrent = false;
        // Just inside [lo, hi)
        const eps = iv.hi < Infinity ? Math.min(1e-4, (iv.hi - iv.lo) * 0.01) : 0;
        iv.target = iv.lo + eps;
        iv.normDist = Math.abs(iv.target - curVal) / span;
      } else {
        iv.isCurrent = false;
        // Just below hi
        const eps = Math.max(1e-4, Math.min(0.5, (iv.hi - (iv.lo > -Infinity ? iv.lo : iv.hi - 1)) * 0.02));
        iv.target = iv.hi - eps;
        iv.normDist = Math.abs(iv.target - curVal) / span;
      }
    }
    return intervals;
  }

  function formatIntervalRange(feat, lo, hi) {
    if (lo === -Infinity && hi === Infinity) return feat + " (any)";
    if (lo === -Infinity) return feat + " < " + fmtBound(hi);
    if (hi === Infinity) return feat + " ≥ " + fmtBound(lo);
    return feat + " ∈ [" + fmtBound(lo) + ", " + fmtBound(hi) + ")";
  }

  /**
   * Exact counterfactual search over thermometer equivalence intervals.
   * Returns sorted list of verified counterfactual plans.
   */
  function findCounterfactuals(opts) {
    const {
      features,
      evalFn,
      fv,
      res,
      targetClsIdx = null, // null = flip to any other class
      lockedFeats = new Set(),
      maxPlans = 6,
    } = opts;

    const winIdx = res.predIdx;
    const origScores = res.scores;
    const ranked = origScores.map((v, k) => ({ k, v })).sort((a, b) => b.v - a.v);
    const runnerIdx = ranked.find((x) => x.k !== winIdx)?.k ?? winIdx;
    const foilIdx = targetClsIdx !== null && targetClsIdx !== winIdx ? targetClsIdx : runnerIdx;
    const origGap = origScores[winIdx] - origScores[foilIdx];

    const singleFlips = [];
    const bestSensitivity = []; // per-feature best margin reduction

    const fvTest = Object.assign({}, fv);

    for (let fi = 0; fi < features.length; fi++) {
      const fObj = features[fi];
      const fname = fObj.name;
      if (lockedFeats.has(fname)) continue;
      if (!(fname in fv)) continue;

      const curVal = fv[fname];
      const intervals = buildFeatureCandidates(fObj, curVal);
      if (!intervals.length) continue;

      let bestMarginDrop = -Infinity;
      let bestIv = null;
      const flipRuns = [];
      let curRun = null;

      for (let ii = 0; ii < intervals.length; ii++) {
        const iv = intervals[ii];
        if (iv.isCurrent) {
          if (curRun) {
            flipRuns.push(curRun);
            curRun = null;
          }
          continue;
        }
        fvTest[fname] = iv.rep;
        const r1 = evalFn(fvTest, false);
        const matchesTarget = targetClsIdx !== null ? r1.predIdx === targetClsIdx : r1.predIdx !== winIdx;
        const newGap = r1.scores[winIdx] - r1.scores[foilIdx];
        const marginDrop = origGap - newGap;
        if (marginDrop > bestMarginDrop) {
          bestMarginDrop = marginDrop;
          bestIv = { iv, r1, newGap };
        }
        if (matchesTarget) {
          if (!curRun) {
            curRun = { lo: iv.lo, hi: iv.hi, bestIv: iv, newPred: r1.predIdx, newScores: r1.scores };
          } else {
            curRun.hi = iv.hi;
            if (iv.normDist < curRun.bestIv.iv.normDist) {
              curRun.bestIv = iv;
              curRun.newPred = r1.predIdx;
              curRun.newScores = r1.scores;
            }
          }
        } else if (curRun) {
          flipRuns.push(curRun);
          curRun = null;
        }
      }
      if (curRun) flipRuns.push(curRun);
      fvTest[fname] = curVal;

      if (bestIv && bestMarginDrop > 0) {
        bestSensitivity.push({
          fname,
          fObj,
          iv: bestIv.iv,
          marginDrop: bestMarginDrop,
        });
      }

      for (let ri = 0; ri < flipRuns.length; ri++) {
        const run = flipRuns[ri];
        const editVal = run.bestIv.target;
        // Re-verify exact editVal
        fvTest[fname] = editVal;
        const ver = evalFn(fvTest, false);
        fvTest[fname] = curVal;
        const ok = targetClsIdx !== null ? ver.predIdx === targetClsIdx : ver.predIdx !== winIdx;
        if (ok) {
          singleFlips.push({
            k: 1,
            normDist: run.bestIv.normDist,
            newPredIdx: ver.predIdx,
            newScores: ver.scores,
            edits: [
              {
                feature: fname,
                from: curVal,
                to: editVal,
                lo: run.lo,
                hi: run.hi,
                rangeText: formatIntervalRange(fname, run.lo, run.hi),
              },
            ],
          });
        }
      }
    }

    singleFlips.sort((a, b) => a.normDist - b.normDist);
    const plans = singleFlips.slice(0, maxPlans);

    // If fewer than 2 single-feature plans, search 2-feature combinations among top sensitive features
    if (plans.length < 2 && bestSensitivity.length >= 2) {
      bestSensitivity.sort((a, b) => b.marginDrop - a.marginDrop);
      const topSens = bestSensitivity.slice(0, 10);
      const twoFlips = [];
      for (let a = 0; a < topSens.length; a++) {
        for (let b = a + 1; b < topSens.length; b++) {
          const sa = topSens[a];
          const sb = topSens[b];
          fvTest[sa.fname] = sa.iv.target;
          fvTest[sb.fname] = sb.iv.target;
          const ver = evalFn(fvTest, false);
          fvTest[sa.fname] = fv[sa.fname];
          fvTest[sb.fname] = fv[sb.fname];
          const ok = targetClsIdx !== null ? ver.predIdx === targetClsIdx : ver.predIdx !== winIdx;
          if (ok) {
            twoFlips.push({
              k: 2,
              normDist: sa.iv.normDist + sb.iv.normDist,
              newPredIdx: ver.predIdx,
              newScores: ver.scores,
              edits: [
                {
                  feature: sa.fname,
                  from: fv[sa.fname],
                  to: sa.iv.target,
                  lo: sa.iv.lo,
                  hi: sa.iv.hi,
                  rangeText: formatIntervalRange(sa.fname, sa.iv.lo, sa.iv.hi),
                },
                {
                  feature: sb.fname,
                  from: fv[sb.fname],
                  to: sb.iv.target,
                  lo: sb.iv.lo,
                  hi: sb.iv.hi,
                  rangeText: formatIntervalRange(sb.fname, sb.iv.lo, sb.iv.hi),
                },
              ],
            });
          }
        }
      }
      twoFlips.sort((a, b) => a.normDist - b.normDist);
      for (let i = 0; i < twoFlips.length && plans.length < maxPlans; i++) {
        plans.push(twoFlips[i]);
      }
    }

    // Greedy coordinate fallback (up to 4 features) if still 0 plans
    if (plans.length === 0 && bestSensitivity.length > 0) {
      bestSensitivity.sort((a, b) => b.marginDrop - a.marginDrop);
      const greedyEdits = [];
      let curFv = Object.assign({}, fv);
      let curRes = res;
      for (let step = 0; step < Math.min(4, bestSensitivity.length); step++) {
        let bestStep = null;
        for (let i = 0; i < Math.min(12, bestSensitivity.length); i++) {
          const cand = bestSensitivity[i];
          if (greedyEdits.some((e) => e.feature === cand.fname)) continue;
          const prev = curFv[cand.fname];
          curFv[cand.fname] = cand.iv.target;
          const rNext = evalFn(curFv, false);
          curFv[cand.fname] = prev;
          const curGap = curRes.scores[winIdx] - curRes.scores[foilIdx];
          const nextGap = rNext.scores[winIdx] - rNext.scores[foilIdx];
          const drop = curGap - nextGap;
          if (!bestStep || drop > bestStep.drop) {
            bestStep = { cand, rNext, drop };
          }
        }
        if (!bestStep || bestStep.drop <= 0) break;
        const c = bestStep.cand;
        curFv[c.fname] = c.iv.target;
        curRes = bestStep.rNext;
        greedyEdits.push({
          feature: c.fname,
          from: fv[c.fname],
          to: c.iv.target,
          lo: c.iv.lo,
          hi: c.iv.hi,
          rangeText: formatIntervalRange(c.fname, c.iv.lo, c.iv.hi),
        });
        const ok = targetClsIdx !== null ? curRes.predIdx === targetClsIdx : curRes.predIdx !== winIdx;
        if (ok) {
          plans.push({
            k: greedyEdits.length,
            normDist: greedyEdits.reduce((s, e) => s + Math.abs(e.to - e.from), 0),
            newPredIdx: curRes.predIdx,
            newScores: curRes.scores,
            edits: greedyEdits,
          });
          break;
        }
      }
    }

    return plans;
  }

  /**
   * Four-Channel Counterfactual Transition Bridge between factual (fvOrig, resOrig)
   * and counterfactual (fvCf, resCf) on the factual winning class vs foil class.
   */
  function computeTransitionBridge(clauses, recIndex, fvOrig, resOrig, fvCf, resCf, winIdx, foilIdx, classes) {
    const winLbl = classes[winIdx];
    const foilLbl = classes[foilIdx];
    const factualMargin = resOrig.scores[winIdx] - resOrig.scores[foilIdx];
    const cfMargin = resCf.scores[winIdx] - resCf.scores[foilIdx];

    const suppDeact = []; // winner + dropped
    const oppIgnited = []; // winner - increased
    const suppSide = []; // winner + increased
    const oppSide = []; // winner - decreased
    const foilGained = []; // foil net gain
    const foilLost = []; // foil net loss

    let oppIgnitedFromD1 = 0;

    for (let i = 0; i < clauses.length; i++) {
      const c = clauses[i];
      const o0 = resOrig.clauseOut[c.id]?.out || 0;
      const o1 = resCf.clauseOut[c.id]?.out || 0;
      const diff = o1 - o0;
      if (diff === 0) continue;

      const rec = recIndex[c.id] || reconstructClause(c);
      const d0 = clauseDeficit(rec, fvOrig).d;
      const isPos = c.polarity === "positive";

      if (String(c.class) === String(winLbl)) {
        const item = { clause: c, o0, o1, diff, d0 };
        if (isPos) {
          if (diff < 0) suppDeact.push(item);
          else suppSide.push(item);
        } else {
          if (diff > 0) {
            oppIgnited.push(item);
            if (d0 === 1) oppIgnitedFromD1++;
          } else {
            oppSide.push(item);
          }
        }
      } else if (String(c.class) === String(foilLbl) && foilIdx !== winIdx) {
        const netDiff = (isPos ? 1 : -1) * diff;
        const item = { clause: c, o0, o1, diff: netDiff, d0 };
        if (netDiff > 0) foilGained.push(item);
        else foilLost.push(item);
      }
    }

    const sumDiff = (arr) => arr.reduce((s, x) => s + x.diff, 0);
    const suppDeactSum = sumDiff(suppDeact); // negative
    const oppIgnitedSum = -sumDiff(oppIgnited); // negative impact on win score
    const suppSideSum = sumDiff(suppSide); // positive
    const oppSideSum = -sumDiff(oppSide); // positive impact on win score
    const foilNetDelta = sumDiff(foilGained) + sumDiff(foilLost);

    return {
      winLbl,
      foilLbl,
      factualMargin,
      cfMargin,
      totalDelta: cfMargin - factualMargin,
      winDelta: resCf.scores[winIdx] - resOrig.scores[winIdx],
      foilDelta: foilNetDelta,
      channels: {
        suppDeact: { items: suppDeact, sum: suppDeactSum },
        oppIgnited: { items: oppIgnited, sum: oppIgnitedSum, fromD1: oppIgnitedFromD1 },
        suppSide: { items: suppSide, sum: suppSideSum },
        oppSide: { items: oppSide, sum: oppSideSum },
        foilShift: { gained: foilGained, lost: foilLost, sum: -foilNetDelta },
      },
    };
  }

  /**
   * Distill a class's clauses into human-readable IF-THEN parallel voting rules
   * (anchor-core bundling), avoiding decision-tree branching while keeping DT-like clarity.
   */
  function distillClassRules(clauses, recIndex, clsLabel, opts) {
    const { clauseFire = null, nSamples = 0, maxBundles = 6 } = opts || {};

    function bundlePolarity(polarity) {
      const items = [];
      const featScore = {};
      for (let i = 0; i < clauses.length; i++) {
        const c = clauses[i];
        if (String(c.class) !== String(clsLabel) || c.polarity !== polarity) continue;
        const rec = recIndex[c.id] || reconstructClause(c);
        const validFeats = rec.feats.filter((f) => !rec.byFeat[f].impossible);
        if (!validFeats.length) continue;
        const w = Number(c.clamp || 1);
        const fires = clauseFire && clauseFire[i] ? clauseFire[i] : 0;
        const effW = clauseFire && nSamples > 0 ? (fires / nSamples) * w + w * 0.05 : w;
        validFeats.forEach((f) => {
          featScore[f] = (featScore[f] || 0) + effW;
        });
        items.push({ c, rec, validFeats, w, fires, effW, used: false });
      }

      items.sort((a, b) => b.effW - a.effW);
      const bundles = [];

      for (let i = 0; i < items.length; i++) {
        const seed = items[i];
        if (seed.used) continue;
        seed.used = true;

        // Anchor features: top 3 most salient features in this seed clause
        const anchors = seed.validFeats
          .slice()
          .sort((a, b) => (featScore[b] || 0) - (featScore[a] || 0))
          .slice(0, Math.min(3, seed.validFeats.length));
        const needMatch = Math.min(2, anchors.length);

        const members = [seed];
        for (let j = i + 1; j < items.length; j++) {
          const cand = items[j];
          if (cand.used) continue;
          let hits = 0;
          for (let a = 0; a < anchors.length; a++) {
            const fn = anchors[a];
            const g1 = seed.rec.byFeat[fn];
            const g2 = cand.rec.byFeat[fn];
            if (g2 && Math.max(g1.lb, g2.lb) < Math.min(g1.ub, g2.ub)) hits++;
          }
          if (hits >= needMatch) {
            cand.used = true;
            members.push(cand);
          }
        }

        // Aggregate conditions across bundle members
        const featAgg = {};
        let totalWeight = 0;
        let maxFires = 0;
        for (let m = 0; m < members.length; m++) {
          const mem = members[m];
          totalWeight += mem.w;
          if (mem.fires > maxFires) maxFires = mem.fires;
          for (let f = 0; f < mem.validFeats.length; f++) {
            const fn = mem.validFeats[f];
            const g = mem.rec.byFeat[fn];
            const agg = (featAgg[fn] ||= { feat: fn, lbs: [], ubs: [], weight: 0, count: 0 });
            if (g.lb > -Infinity) agg.lbs.push(g.lb);
            if (g.ub < Infinity) agg.ubs.push(g.ub);
            agg.weight += mem.effW;
            agg.count++;
          }
        }

        const medianVal = (arr) => {
          if (!arr.length) return null;
          const s = arr.slice().sort((a, b) => a - b);
          return s[Math.floor(s.length / 2)];
        };

        const conds = Object.values(featAgg)
          .sort((a, b) => b.count - a.count || b.weight - a.weight)
          .map((a) => {
            const lb = a.lbs.length >= Math.ceil(a.count / 2) ? medianVal(a.lbs) : -Infinity;
            const ub = a.ubs.length >= Math.ceil(a.count / 2) ? medianVal(a.ubs) : Infinity;
            const finalLb = lb === null ? -Infinity : lb;
            const finalUb = ub === null ? Infinity : ub;
            return {
              feature: a.feat,
              lb: finalLb,
              ub: finalUb,
              supportCount: a.count,
              text: formatIntervalRange(a.feat, finalLb, finalUb),
            };
          })
          .filter((cd) => cd.lb < cd.ub && (cd.lb > -Infinity || cd.ub < Infinity));

        const coreConds = conds.slice(0, 4);
        const extraConds = conds.slice(4);
        bundles.push({
          clsLabel,
          polarity,
          nClauses: members.length,
          totalWeight,
          firingPct: nSamples > 0 ? Math.round((100 * maxFires) / nSamples) : null,
          coreConds,
          extraConds,
          ifText: coreConds.map((c) => c.text).join(" AND "),
        });
      }

      bundles.sort((a, b) => b.totalWeight - a.totalWeight);
      return bundles.slice(0, maxBundles);
    }

    return {
      clsLabel,
      support: bundlePolarity("positive"),
      oppose: bundlePolarity("negative"),
    };
  }

  /**
   * Concise executive summary of what the model learned for a class:
   * 1) Plain-English takeaway of the dominant conditions
   * 2) Top 3 supporting + top 2 opposing distilled rules with % vote share
   */
  function summarizeClassModel(clauses, recIndex, clsLabel, opts) {
    const { clauseFire = null, nSamples = 0 } = opts || {};
    const d = distillClassRules(clauses, recIndex, clsLabel, {
      clauseFire,
      nSamples,
      maxBundles: 12,
    });

    const totalPosW = d.support.reduce((s, b) => s + b.totalWeight, 0) || 1;
    const totalNegW = d.oppose.reduce((s, b) => s + b.totalWeight, 0) || 1;

    const topSupport = d.support.slice(0, 3).map((b) => ({
      ...b,
      coreConds: b.coreConds.slice(0, 3),
      sharePct: Math.round((100 * b.totalWeight) / totalPosW),
    }));
    const topOppose = d.oppose.slice(0, 2).map((b) => ({
      ...b,
      coreConds: b.coreConds.slice(0, 3),
      sharePct: Math.round((100 * b.totalWeight) / totalNegW),
    }));

    // Build plain-English takeaway from top unique conditions
    const pickTopConds = (arr, limit) => {
      const seen = new Set();
      const out = [];
      for (let i = 0; i < arr.length && out.length < limit; i++) {
        for (let j = 0; j < arr[i].coreConds.length && out.length < limit; j++) {
          const cd = arr[i].coreConds[j];
          if (!seen.has(cd.feature)) {
            seen.add(cd.feature);
            out.push(cd.text);
          }
        }
      }
      return out;
    };

    const posKey = pickTopConds(topSupport, 3);
    const negKey = pickTopConds(topOppose, 2);

    let takeaway = "";
    if (posKey.length) {
      takeaway += `To predict "${clsLabel}", the model primarily looks for ${posKey.join(", ")}.`;
    } else {
      takeaway += `The model has no strong positive signature for "${clsLabel}" (wins mainly when other classes score lower).`;
    }
    if (negKey.length) {
      takeaway += ` It argues against "${clsLabel}" when ${negKey.join(" or ")}.`;
    }

    return {
      clsLabel,
      takeaway,
      topSupport,
      topOppose,
      totalSupportClauses: d.support.reduce((s, b) => s + b.nClauses, 0),
      totalOpposeClauses: d.oppose.reduce((s, b) => s + b.nClauses, 0),
    };
  }

  /**
   * Combine all rules of a class into ONE unified Bipolar Logic Matrix
   * (lossless canonical deduplication + weight summing, preserving parallel AND-voting).
   */
  function buildUnifiedLogicMatrix(clauses, recIndex, clsLabel, opts) {
    const { maxColsPerSide = 12, maxRows = 16 } = opts || {};
    const canonMap = {};
    let totalPosW = 0;
    let totalNegW = 0;
    let rawPosCount = 0;
    let rawNegCount = 0;

    for (let i = 0; i < clauses.length; i++) {
      const c = clauses[i];
      if (String(c.class) !== String(clsLabel)) continue;
      const rec = recIndex[c.id] || reconstructClause(c);
      const validFeats = rec.feats.filter((f) => !rec.byFeat[f].impossible);
      if (!validFeats.length) continue;

      const isPos = c.polarity === "positive";
      const w = Number(c.clamp || 1);
      if (isPos) {
        totalPosW += w;
        rawPosCount++;
      } else {
        totalNegW += w;
        rawNegCount++;
      }

      // Canonical key: polarity + exact reconstructed [lb, ub) bounds
      const key =
        (isPos ? "+" : "-") +
        "|" +
        validFeats
          .map((f) => `${f}:${rec.byFeat[f].lb}:${rec.byFeat[f].ub}`)
          .join(";");

      if (!canonMap[key]) {
        canonMap[key] = {
          polarity: c.polarity,
          isPos,
          weight: 0,
          mergedCount: 0,
          byFeat: {},
          feats: validFeats,
        };
        validFeats.forEach((f) => {
          canonMap[key].byFeat[f] = {
            lb: rec.byFeat[f].lb,
            ub: rec.byFeat[f].ub,
            text: formatIntervalRange(f, rec.byFeat[f].lb, rec.byFeat[f].ub),
          };
        });
      }
      canonMap[key].weight += w;
      canonMap[key].mergedCount++;
    }

    const allCols = Object.values(canonMap);
    const posCols = allCols
      .filter((x) => x.isPos)
      .sort((a, b) => b.weight - a.weight)
      .slice(0, maxColsPerSide);
    const negCols = allCols
      .filter((x) => !x.isPos)
      .sort((a, b) => b.weight - a.weight)
      .slice(0, maxColsPerSide);

    const shownCols = posCols.concat(negCols);
    const featWeight = {};
    shownCols.forEach((col) => {
      col.feats.forEach((f) => {
        featWeight[f] = (featWeight[f] || 0) + col.weight;
      });
    });
    const rows = Object.keys(featWeight)
      .sort((a, b) => featWeight[b] - featWeight[a])
      .slice(0, maxRows);

    return {
      clsLabel,
      totalPosW,
      totalNegW,
      rawPosCount,
      rawNegCount,
      canonicalCount: allCols.length,
      posCols,
      negCols,
      rows,
    };
  }

  /**
   * Collapse all clauses of a class onto each feature's thermometer intervals
   * to find ONE clean, dominant split (or band) per feature — eliminating
   * multi-threshold confusion while staying faithful to parallel TM voting.
   */
  function buildFeatureConsensus(clauses, recIndex, features, clsLabel, opts) {
    const { maxFeatures = 8 } = opts || {};
    const cRecs = [];
    for (let i = 0; i < clauses.length; i++) {
      const c = clauses[i];
      if (String(c.class) !== String(clsLabel)) continue;
      const rec = recIndex[c.id] || reconstructClause(c);
      const valid = {};
      rec.feats.forEach((f) => {
        if (!rec.byFeat[f].impossible) valid[f] = rec.byFeat[f];
      });
      cRecs.push({
        sign: c.polarity === "positive" ? 1 : -1,
        w: Number(c.clamp || 1),
        valid,
      });
    }

    const rows = [];
    for (let fi = 0; fi < features.length; fi++) {
      const fObj = features[fi];
      const fn = fObj.name;
      const thrs = (fObj.thresholds || []).slice().sort((a, b) => a - b);
      const u = [];
      for (let i = 0; i < thrs.length; i++) {
        if (i === 0 || thrs[i] !== thrs[i - 1]) u.push(thrs[i]);
      }
      if (!u.length) continue;

      let totW = 0;
      for (let ci = 0; ci < cRecs.length; ci++) {
        if (cRecs[ci].valid[fn]) totW += cRecs[ci].w;
      }
      if (totW === 0) continue;

      const ivs = [{ lo: -Infinity, hi: u[0], mid: u[0] - 1 }];
      for (let i = 0; i < u.length - 1; i++) {
        ivs.push({ lo: u[i], hi: u[i + 1], mid: (u[i] + u[i + 1]) / 2 });
      }
      ivs.push({ lo: u[u.length - 1], hi: Infinity, mid: u[u.length - 1] + 1 });

      const vals = ivs.map((iv) => {
        let s = 0;
        for (let ci = 0; ci < cRecs.length; ci++) {
          const g = cRecs[ci].valid[fn];
          if (!g) continue;
          if ((g.lb === -Infinity || iv.mid >= g.lb) && (g.ub === Infinity || iv.mid < g.ub)) {
            s += cRecs[ci].sign * cRecs[ci].w;
          }
        }
        return s;
      });

      const minV = Math.min(...vals);
      const maxV = Math.max(...vals);
      const swing = maxV - minV;
      if (swing <= 0) continue;

      // Best single threshold split (maximizes |mean_right - mean_left|)
      let bestT = u[0];
      let bestGain = -1;
      let bestDir = "≥";
      let bestLeft = 0;
      let bestRight = 0;
      for (let i = 0; i < u.length; i++) {
        let sumL = 0;
        for (let j = 0; j <= i; j++) sumL += vals[j];
        let sumR = 0;
        for (let j = i + 1; j < vals.length; j++) sumR += vals[j];
        const meanL = sumL / (i + 1);
        const meanR = sumR / (vals.length - i - 1);
        const gain = Math.abs(meanR - meanL);
        if (gain > bestGain) {
          bestGain = gain;
          bestT = u[i];
          bestDir = meanR > meanL ? "≥" : "<";
          bestLeft = meanL;
          bestRight = meanR;
        }
      }

      const conditionText = fn + " " + bestDir + " " + fmtBound(bestT);
      const oppositeText = fn + " " + (bestDir === "≥" ? "<" : "≥") + " " + fmtBound(bestT);
      rows.push({
        feature: fn,
        threshold: bestT,
        dir: bestDir,
        conditionText,
        oppositeText,
        swing,
        gain: bestGain,
        totW,
        score: totW * bestGain,
        forMean: bestDir === "≥" ? bestRight : bestLeft,
        againstMean: bestDir === "≥" ? bestLeft : bestRight,
        vals,
        thresholds: u,
      });
    }

    rows.sort((a, b) => b.score - a.score);
    const top = rows.slice(0, maxFeatures);
    const maxSwing = Math.max(1, ...top.map((r) => r.swing));
    top.forEach((r) => {
      r.strengthPct = Math.round((100 * r.swing) / maxSwing);
    });

    return { clsLabel, rows: top, totalFeaturesUsed: rows.length };
  }

  /**
   * Blakely & Granmo Closed-Form Exact Global Feature Importance for a class.
   * Returns sorted [{ feature, posScore, negScore, netScore, absScore }]
   */
  function computeGlobalFeatureImportance(clauses, recIndex, clsLabel, opts) {
    const { clauseFire = null, nSamples = 0, maxFeatures = 12 } = opts || {};
    const byFeat = {};
    for (let i = 0; i < clauses.length; i++) {
      const c = clauses[i];
      if (String(c.class) !== String(clsLabel)) continue;
      const rec = recIndex[c.id] || reconstructClause(c);
      const validFeats = rec.feats.filter((f) => !rec.byFeat[f].impossible);
      if (!validFeats.length) continue;
      const w = Number(c.clamp || 1);
      const act = clauseFire && nSamples > 0 ? (clauseFire[i] || 0) / nSamples : 1.0;
      const contrib = (w * act) / validFeats.length;
      const isPos = c.polarity === "positive";
      for (let j = 0; j < validFeats.length; j++) {
        const fn = validFeats[j];
        const entry = (byFeat[fn] ||= { feature: fn, posScore: 0, negScore: 0, netScore: 0, absScore: 0 });
        if (isPos) entry.posScore += contrib;
        else entry.negScore += contrib;
        entry.netScore += isPos ? contrib : -contrib;
        entry.absScore += contrib;
      }
    }
    return Object.values(byFeat)
      .sort((a, b) => b.absScore - a.absScore)
      .slice(0, maxFeatures);
  }

  /**
   * Model-Exact 1-D Effect Curve (PDP-style) for a single feature on a baseline vector.
   */
  function compute1DEffectCurve(featObj, evalFn, baselineFv, targetClsIdx) {
    const fn = featObj.name;
    const thrs = (featObj.thresholds || []).slice().sort((a, b) => a - b);
    const u = [];
    for (let i = 0; i < thrs.length; i++) {
      if (i === 0 || thrs[i] !== thrs[i - 1]) u.push(thrs[i]);
    }
    if (!u.length) return { feature: fn, points: [] };
    const fvTest = Object.assign({}, baselineFv);
    const pts = [];
    const d0 = Math.max(1e-3, 0.05 * (Math.abs(u[0]) + 1));
    const d1 = Math.max(1e-3, 0.05 * (Math.abs(u[u.length - 1]) + 1));
    const reps = [
      { label: "< " + fmtBound(u[0]), x: u[0] - d0 },
      ...u.slice(0, -1).map((t, i) => ({ label: "[" + fmtBound(t) + ", " + fmtBound(u[i + 1]) + ")", x: (t + u[i + 1]) / 2 })),
      { label: "≥ " + fmtBound(u[u.length - 1]), x: u[u.length - 1] + d1 },
    ];
    for (let i = 0; i < reps.length; i++) {
      fvTest[fn] = reps[i].x;
      const r = evalFn(fvTest, false);
      pts.push({ label: reps[i].label, x: reps[i].x, score: r.scores[targetClsIdx] });
    }
    return { feature: fn, points: pts };
  }

  root.ClauseWeave = {
    reconstructClause,
    buildReconstructionIndex,
    computeDistillationStats,
    clauseDeficit,
    computeDeficitProfile,
    findCounterfactuals,
    computeTransitionBridge,
    distillClassRules,
    summarizeClassModel,
    buildUnifiedLogicMatrix,
    buildFeatureConsensus,
    computeGlobalFeatureImportance,
    compute1DEffectCurve,
    fmtBound,
    formatIntervalRange,
  };
})(typeof window !== "undefined" ? window : globalThis);
