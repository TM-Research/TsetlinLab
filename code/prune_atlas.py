#!/usr/bin/env python3
"""
Validation-Guided Clause & Literal Pruner for TsetlinLab Atlases (FPTM & TMU).
Pure Python 3 (zero external dependencies).

Splits the evaluation CSV into stratified Validation (50%) and Held-Out Test (50%),
performs:
  1. Validation-gated clause pruning (dead/harmful removal + margin-utility backward elimination)
  2. Validation-gated literal pruning (thermometer interval collapse + greedy literal dropping)
preserving both Accuracy and Macro-F1 (val_acc >= base - eps, val_f1 >= base - eps),
and verifies final metrics on the unseen Held-Out Test split.
"""

import argparse
import copy
import csv
import json
import math
import random
import time
from collections import defaultdict


def load_data(atlas_path, csv_path, max_val=4000, max_test=4000):
    with open(atlas_path) as f:
        atlas = json.load(f)

    classes = [str(c) for c in atlas["model"]["classes"]]
    feat_names = [f["name"] for f in atlas["features"]]

    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        cols = next(reader)
        col_idx = {c: i for i, c in enumerate(cols)}
        actual_col = col_idx.get("actual")
        if actual_col is None:
            raise ValueError(f"No 'actual' column in {csv_path}")

        present_feats = [fn for fn in feat_names if fn in col_idx]
        feat_cols = [col_idx[fn] for fn in present_feats]
        feat_to_j = {fn: j for j, fn in enumerate(present_feats)}

        by_class = defaultdict(list)
        for row in reader:
            if not row or row[actual_col] == "":
                continue
            y_val = int(float(row[actual_col]))
            x_row = [float(row[c]) for c in feat_cols]
            by_class[y_val].append(x_row)

    rng = random.Random(42)
    X_val, y_val, X_test, y_test = [], [], [], []

    total_rows = sum(len(v) for v in by_class.values())
    val_cap_ratio = min(1.0, (max_val * 2.0) / max(1, total_rows))

    for k in range(len(classes)):
        rows_k = by_class[k]
        if not rows_k:
            continue
        rng.shuffle(rows_k)
        if val_cap_ratio < 1.0 and len(rows_k) > 40:
            take = max(40, int(round(len(rows_k) * val_cap_ratio)))
            rows_k = rows_k[:take]
        if len(rows_k) == 1:
            X_val.append(rows_k[0]); y_val.append(k)
            X_test.append(rows_k[0]); y_test.append(k)
        else:
            mid = max(1, len(rows_k) // 2)
            for r in rows_k[:mid]:
                X_val.append(r); y_val.append(k)
            for r in rows_k[mid:]:
                X_test.append(r); y_test.append(k)

    return atlas, classes, feat_to_j, X_val, y_val, X_test, y_test


def metrics_from_scores(scores, y, num_classes):
    n = len(y)
    correct = 0
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    for i in range(n):
        row = scores[i]
        best_k = 0
        best_v = row[0]
        for k in range(1, num_classes):
            if row[k] > best_v:
                best_v = row[k]
                best_k = k
        yi = y[i]
        if best_k == yi:
            correct += 1
            tp[yi] += 1
        else:
            fp[best_k] += 1
            fn[yi] += 1
    acc = correct / max(1, n)
    f1s = []
    for k in range(num_classes):
        denom = 2 * tp[k] + fp[k] + fn[k]
        if denom > 0:
            f1s.append((2.0 * tp[k]) / denom)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return acc, macro_f1


def eval_clause_violations(clause, X, feat_to_j):
    """Return list of per-literal violation lists [L][N]."""
    lits = clause.get("literals", [])
    n = len(X)
    V = []
    for lit in lits:
        fj = feat_to_j[lit["feature"]]
        thr = float(lit["threshold"])
        if lit["operator"] == "≥":
            V.append([1 if X[i][fj] < thr else 0 for i in range(n)])
        else:
            V.append([1 if X[i][fj] >= thr else 0 for i in range(n)])
    return V


def eval_all_clauses(clauses, X, feat_to_j, num_classes):
    n = len(X)
    m = len(clauses)
    out_mat = [[0.0] * n for _ in range(m)]  # [m][n] for fast column access
    scores = [[0.0] * num_classes for _ in range(n)]
    cls_idx = [0] * m
    sign = [1.0] * m

    for ci, c in enumerate(clauses):
        k = c["_cls_idx"]
        s = -1.0 if c["polarity"] == "negative" else 1.0
        cl = float(c.get("clamp", 1))
        cls_idx[ci] = k
        sign[ci] = s
        V = eval_clause_violations(c, X, feat_to_j)
        L = len(V)
        ov = out_mat[ci]
        if L == 0:
            for i in range(n):
                ov[i] = cl
                scores[i][k] += s * cl
        else:
            for i in range(n):
                vs = 0
                for j in range(L):
                    vs += V[j][i]
                val = cl - vs
                if val > 0.0:
                    ov[i] = val
                    scores[i][k] += s * val
    return out_mat, scores, cls_idx, sign


def collapse_clause_literals(clause):
    by_f = defaultdict(lambda: {"lb": -math.inf, "ub": math.inf, "lb_lit": None, "ub_lit": None})
    for lit in clause.get("literals", []):
        fn = lit["feature"]
        t = float(lit["threshold"])
        if lit["operator"] == "≥":
            if t > by_f[fn]["lb"]:
                by_f[fn]["lb"] = t
                by_f[fn]["lb_lit"] = lit
        else:
            if t < by_f[fn]["ub"]:
                by_f[fn]["ub"] = t
                by_f[fn]["ub_lit"] = lit
    collapsed = []
    for fn in sorted(by_f.keys()):
        g = by_f[fn]
        if g["lb_lit"] is not None:
            collapsed.append(g["lb_lit"])
        if g["ub_lit"] is not None:
            collapsed.append(g["ub_lit"])
    return collapsed


def try_score_delta(S_cur, y, num_classes, k, delta_vec, base_acc, base_f1, base_cls_f1, base_preds, eps):
    """Test adding delta_vec on column k: must preserve Acc, Macro-F1, per-class F1, AND 0 teacher-prediction flips."""
    n = len(y)
    for mode in (0, 1, 2):
        correct = 0
        cnt = 0
        tp = [0] * num_classes
        fp = [0] * num_classes
        fn = [0] * num_classes
        start = 0 if mode == 0 else (0 if mode == 1 else 1)
        step = 1 if mode == 0 else 2
        for i in range(start, n, step):
            cnt += 1
            row = S_cur[i]
            best_v = row[0] + (delta_vec[i] if k == 0 else 0.0)
            best_k = 0
            for c in range(1, num_classes):
                vc = row[c] + (delta_vec[i] if c == k else 0.0)
                if vc > best_v:
                    best_v = vc
                    best_k = c
            if mode == 0 and best_k != base_preds[i]:
                return False
            yi = y[i]
            if best_k == yi:
                correct += 1
                tp[yi] += 1
            else:
                fp[best_k] += 1
                fn[yi] += 1
        acc = correct / max(1, cnt)
        if acc < base_acc[mode] - eps:
            return False
        f1s = []
        for c in range(num_classes):
            denom = 2 * tp[c] + fp[c] + fn[c]
            if denom > 0:
                cf1 = (2.0 * tp[c]) / denom
                if mode == 0 and cf1 < base_cls_f1[c] - eps:
                    return False
                f1s.append(cf1)
        macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
        if macro_f1 < base_f1[mode] - eps:
            return False
    return True


def prune_atlas(atlas_path, csv_path, out_atlas_path=None, eps=0.0):
    t0 = time.time()
    atlas, classes, feat_to_j, X_val, y_val, X_test, y_test = load_data(atlas_path, csv_path)
    num_classes = len(classes)
    cls_map = {c: i for i, c in enumerate(classes)}
    n_val = len(y_val)

    clauses = copy.deepcopy(atlas["clauses"])
    for c in clauses:
        c["_cls_idx"] = cls_map[str(c["class"])]

    orig_clauses = len(clauses)
    orig_literals = sum(len(c.get("literals", [])) for c in clauses)

    out_val, S_val, cls_idx, sign = eval_all_clauses(clauses, X_val, feat_to_j, num_classes)
    _, S_test_base, _, _ = eval_all_clauses(clauses, X_test, feat_to_j, num_classes)

    acc0, f10 = metrics_from_scores(S_val, y_val, num_classes)
    acc1, f11 = metrics_from_scores(S_val[0::2], y_val[0::2], num_classes)
    acc2, f12 = metrics_from_scores(S_val[1::2], y_val[1::2], num_classes)
    base_val_acc = (acc0, acc1, acc2)
    base_val_f1 = (f10, f11, f12)

    # Per-class baseline F1 on validation + teacher predictions
    base_cls_f1 = [0.0] * num_classes
    base_preds = [0] * n_val
    tp0 = [0] * num_classes; fp0 = [0] * num_classes; fn0 = [0] * num_classes
    for i in range(n_val):
        row = S_val[i]
        bk = max(range(num_classes), key=lambda c: row[c])
        base_preds[i] = bk
        yi = y_val[i]
        if bk == yi: tp0[yi] += 1
        else: fp0[bk] += 1; fn0[yi] += 1
    for c in range(num_classes):
        d = 2 * tp0[c] + fp0[c] + fn0[c]
        base_cls_f1[c] = (2.0 * tp0[c] / d) if d > 0 else 0.0

    base_test_acc, base_test_f1 = metrics_from_scores(S_test_base, y_test, num_classes)

    # Compute sample weights (protect low-margin & minority classes)
    cls_counts = [0] * num_classes
    for yi in y_val:
        cls_counts[yi] += 1
    max_cnt = max(cls_counts) if cls_counts else 1
    cls_w = [max_cnt / max(1, cnt) for cnt in cls_counts]

    runner_cls = [0] * n_val
    sample_w = [0.0] * n_val
    for i in range(n_val):
        yi = y_val[i]
        row = S_val[i]
        best_other_k = -1
        best_other_v = -1e18
        for k in range(num_classes):
            if k != yi and row[k] > best_other_v:
                best_other_v = row[k]
                best_other_k = k
        runner_cls[i] = best_other_k
        margin = row[yi] - best_other_v
        sample_w[i] = math.exp(-0.05 * max(0.0, margin)) * cls_w[yi]

    utilities = []
    alive = [True] * len(clauses)
    for ci in range(len(clauses)):
        ov = out_val[ci]
        if not any(v > 0.0 for v in ov):
            alive[ci] = False
            utilities.append((-1e9, ci))
            continue
        k = cls_idx[ci]
        s = sign[ci]
        u = 0.0
        for i in range(n_val):
            if ov[i] > 0.0:
                if y_val[i] == k:
                    u += ov[i] * s * sample_w[i]
                elif runner_cls[i] == k:
                    u -= ov[i] * s * sample_w[i]
        utilities.append((u, ci))

    utilities.sort()
    S_cur = [row[:] for row in S_val]

    # Phase 1: Greedy backward clause elimination
    for _, ci in utilities:
        if not alive[ci]:
            continue
        k = cls_idx[ci]
        s = sign[ci]
        ov = out_val[ci]
        delta = [-s * ov[i] for i in range(n_val)]
        if try_score_delta(S_cur, y_val, num_classes, k, delta, base_val_acc, base_val_f1, base_cls_f1, base_preds, eps):
            alive[ci] = False
            for i in range(n_val):
                S_cur[i][k] += delta[i]

    surviving = [c for ci, c in enumerate(clauses) if alive[ci]]

    # Phase 2a: Thermometer interval collapse per surviving clause
    for c in surviving:
        collapsed = collapse_clause_literals(c)
        if len(collapsed) >= len(c.get("literals", [])):
            continue
        k = c["_cls_idx"]
        s = -1.0 if c["polarity"] == "negative" else 1.0
        cl = float(c.get("clamp", 1))
        V_old = eval_clause_violations(c, X_val, feat_to_j)
        L_old = len(V_old)
        out_old = [max(0.0, cl - sum(V_old[j][i] for j in range(L_old))) for i in range(n_val)]

        c_tmp = {"literals": collapsed}
        V_new = eval_clause_violations(c_tmp, X_val, feat_to_j)
        L_new = len(V_new)
        out_new = [max(0.0, cl - sum(V_new[j][i] for j in range(L_new))) for i in range(n_val)]

        delta = [s * (out_new[i] - out_old[i]) for i in range(n_val)]
        if try_score_delta(S_cur, y_val, num_classes, k, delta, base_val_acc, base_val_f1, base_cls_f1, base_preds, eps):
            c["literals"] = collapsed
            for i in range(n_val):
                S_cur[i][k] += delta[i]

    # Phase 2b: Conservative validation-gated literal dropping (require > 0 margin or identical output)
    # Only drop literals that preserve 2-fold Acc & Macro-F1 AND keep clause length >= 3 (or 1 if already <=3)
    for c in surviving:
        lits = c.get("literals", [])
        if len(lits) <= 3:
            continue
        k = c["_cls_idx"]
        s = -1.0 if c["polarity"] == "negative" else 1.0
        cl = float(c.get("clamp", 1))
        V = eval_clause_violations(c, X_val, feat_to_j)
        L = len(lits)
        viol_sum = [sum(V[j][i] for j in range(L)) for i in range(n_val)]
        out_cur = [max(0.0, cl - viol_sum[i]) for i in range(n_val)]

        keep = [True] * L
        rem = L
        for j in range(L):
            if rem <= 3:
                break
            vj = V[j]
            delta = [0.0] * n_val
            changed = False
            for i in range(n_val):
                if vj[i]:
                    nv = viol_sum[i] - 1
                    on = cl - nv if cl > nv else 0.0
                    d = s * (on - out_cur[i])
                    if d != 0.0:
                        delta[i] = d
                        changed = True
            if not changed:
                keep[j] = False
                rem -= 1
                for i in range(n_val):
                    if vj[i]:
                        viol_sum[i] -= 1
            elif cl <= 1.0 and try_score_delta(S_cur, y_val, num_classes, k, delta, base_val_acc, base_val_f1, base_cls_f1, base_preds, eps):
                keep[j] = False
                rem -= 1
                for i in range(n_val):
                    if vj[i]:
                        viol_sum[i] -= 1
                        out_cur[i] = max(0.0, cl - viol_sum[i])
                        S_cur[i][k] += delta[i]

        c["literals"] = [lits[j] for j in range(L) if keep[j]]

    # Update clause metadata
    for c in surviving:
        c.pop("_cls_idx", None)
        lits = c.get("literals", [])
        c["nLiterals"] = len(lits)
        feats = sorted({l["feature"] for l in lits})
        c["features"] = feats
        c["nFeatures"] = len(feats)
        by_f = defaultdict(list)
        for l in lits:
            by_f[l["feature"]].append(l)
        c["featureBands"] = [
            {
                "feature": fn,
                "nBits": len(by_f[fn]),
                "conditions": [
                    {"feature": fn, "operator": l["operator"], "threshold": l["threshold"]}
                    for l in by_f[fn]
                ],
            }
            for fn in feats
        ]

    # Verify final pruned model on Held-Out Test split
    for c in surviving:
        c["_cls_idx"] = cls_map[str(c["class"])]
    _, S_test_final, _, _ = eval_all_clauses(surviving, X_test, feat_to_j, num_classes)
    for c in surviving:
        c.pop("_cls_idx", None)

    final_test_acc, final_test_f1 = metrics_from_scores(S_test_final, y_test, num_classes)

    pruned_clauses = len(surviving)
    pruned_literals = sum(len(c.get("literals", [])) for c in surviving)
    elapsed = time.time() - t0

    atlas_out = copy.deepcopy(atlas)
    atlas_out["clauses"] = surviving
    atlas_out["metadata"]["numClauses"] = pruned_clauses
    atlas_out["metadata"]["pruning"] = {
        "method": "validation_guided_clause_and_literal_pruning",
        "elapsedSec": round(elapsed, 2),
        "valSamples": n_val,
        "testSamples": len(y_test),
        "clausesBefore": orig_clauses,
        "clausesAfter": pruned_clauses,
        "clauseReductionPct": round(100.0 * (orig_clauses - pruned_clauses) / max(1, orig_clauses), 1),
        "literalsBefore": orig_literals,
        "literalsAfter": pruned_literals,
        "literalReductionPct": round(100.0 * (orig_literals - pruned_literals) / max(1, orig_literals), 1),
        "baseTestAcc": round(base_test_acc * 100, 2),
        "prunedTestAcc": round(final_test_acc * 100, 2),
        "baseTestMacroF1": round(base_test_f1, 4),
        "prunedTestMacroF1": round(final_test_f1, 4),
    }

    if out_atlas_path:
        with open(out_atlas_path, "w") as f:
            json.dump(atlas_out, f)

    return atlas_out["metadata"]["pruning"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("atlas")
    p.add_argument("csv")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--eps", type=float, default=0.0)
    args = p.parse_args()
    res = prune_atlas(args.atlas, args.csv, args.out, args.eps)
    print(json.dumps(res, indent=2))
