#!/usr/bin/env python3
"""Final analysis for the CRAFT professional development evaluation, following the study's analysis plan (version 1.0).

Usage:
    python3 -I analyze.py <data dir written by build_dataset.py> <output dir>

Reads only the de-identified files. Writes CSV tables and results.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_lib import (boot_ci_mean, boot_ci_paired, effect_sizes, holm,  # noqa: E402
                       rank_sum_perm, signed_rank_exact)

W1 = ["W1K1", "W1K2", "W1K3", "W1C1", "W1C2"]
W2 = ["W2K1", "W2K2", "W2K3", "W2C1", "W2C2", "ANCHOR_C1", "ANCHOR_C2", "FORT1", "FORT2", "FORT3", "CRAFT_KNOW"]
LABEL = {
    "W1K1": "Understanding of how LLMs work", "W1K2": "Ability to write an effective prompt",
    "W1K3": "Familiarity with differences between AI platforms",
    "W1C1": "Confidence using AI tools to support STEM teaching",
    "W1C2": "Confidence identifying errors in AI-generated STEM content",
    "W2K1": "Understanding of common ways AI models produce errors",
    "W2K2": "Ability to systematically verify AI-generated code",
    "W2K3": "Familiarity with structured verification frameworks",
    "W2C1": "Confidence teaching students to critically evaluate AI-generated content",
    "W2C2": "Confidence addressing academic integrity concerns around student AI use",
    "ANCHOR_C1": "Anchor: confidence using AI tools to support STEM teaching",
    "ANCHOR_C2": "Anchor: confidence identifying errors in AI-generated STEM content",
    "FORT1": "Confidence comparing outputs from two or more LLMs",
    "FORT2": "Confidence cross-checking AI claims against authoritative sources",
    "FORT3": "Confidence designing adversarial prompts",
    "CRAFT_KNOW": "Familiarity with the CRAFT cycle",
}


def counts(x):
    x = pd.Series(x).dropna().astype(int)
    return [int((x == k).sum()) for k in range(1, 6)]


def item_row(df, it, zero_method="pratt"):
    x = df[[f"{it}_pre", f"{it}_post"]].dropna()
    pre, post = x.iloc[:, 0].values.astype(float), x.iloc[:, 1].values.astype(float)
    es = effect_sizes(pre, post)
    t = signed_rank_exact(post - pre, zero_method)
    lo, hi = boot_ci_paired(pre, post, lambda a, b: (b - a).mean())
    glo, ghi = boot_ci_paired(pre, post, lambda a, b: effect_sizes(a, b)["g_av"])
    return dict(item=it, label=LABEL[it], n=es["n"], pre_mean=es["m_pre"], pre_sd=es["sd_pre"],
                post_mean=es["m_post"], post_sd=es["sd_post"], change=es["change"], change_lo=lo, change_hi=hi,
                same=t["n_zero"], up=t["n_pos"], down=t["n_neg"], p_exact=t["p"], r_rb=t["r_rb"],
                g_av=es["g_av"], g_lo=glo, g_hi=ghi, d_z=es["d_z"], d_as_submitted=es["d_submitted"],
                pre_counts="/".join(map(str, counts(pre))), post_counts="/".join(map(str, counts(post))))


def contrast(df, a, b, label):
    """Within-person difference between the change on a (or the mean change on several items) and the change on b."""
    a = [a] if isinstance(a, str) else list(a)
    cols = [f"{i}_{s}" for i in a + [b] for s in ("pre", "post")]
    x = df[cols].dropna()
    if len(x) == 0:
        return dict(comparison=label, n=0)
    ca = np.mean([x[f"{i}_post"].values - x[f"{i}_pre"].values for i in a], axis=0)
    cb = x[f"{b}_post"].values - x[f"{b}_pre"].values
    d = ca - cb
    t = signed_rank_exact(d)
    lo, hi = boot_ci_mean(d)
    return dict(comparison=label, n=len(d), change_a=ca.mean(), change_b=cb.mean(), difference=d.mean(), lo=lo, hi=hi,
                higher_a=t["n_pos"], equal=t["n_zero"], higher_b=t["n_neg"], p_exact=t["p"], r_rb=t["r_rb"])


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def md_table(df, cols=None, digits=2):
    df = df if cols is None else df[cols]
    out = ["| " + " | ".join(df.columns) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c, v in r.items():
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (fmt_p(v) if (c.startswith("p_") or c.endswith("_p")) else f"{v:.{digits}f}"))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(data_dir, out_dir):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_csv(data_dir / "w1_pairs.csv")
    p2 = pd.read_csv(data_dir / "w2_pairs.csv")
    c1 = pd.read_csv(data_dir / "w1_pre_consenting.csv")
    c2 = pd.read_csv(data_dir / "w2_pre_consenting.csv")
    flow = json.load(open(data_dir / "flow.json"))
    md = ["# Final results under analysis plan v1.0", "",
          "All values come from consenting respondents with roster-verified pairs. Scores run from 1 to 5.", ""]

    # ------------------------------------------------------------------ items
    t1 = pd.DataFrame([item_row(p1, it) for it in W1])
    t2 = pd.DataFrame([item_row(p2, it) for it in W2])
    adj = holm(np.r_[t1.p_exact.values, t2.p_exact.values])
    t1["p_holm"], t2["p_holm"] = adj[:len(t1)], adj[len(t1):]
    t1.to_csv(tdir / "items_w1.csv", index=False)
    t2.to_csv(tdir / "items_w2.csv", index=False)
    show = ["item", "n", "pre_mean", "pre_sd", "post_mean", "post_sd", "change", "change_lo", "change_hi",
            "same", "up", "down", "p_exact", "p_holm", "g_av", "g_lo", "g_hi", "r_rb", "pre_counts", "post_counts"]
    md += [f"## Workshop 1 items (n = {len(p1)} pairs)", "", md_table(t1, show), "",
           f"## Workshop 2 items (n = {len(p2)} pairs)", "", md_table(t2, show), ""]

    # ------------------------------------------------------------------ contrasts
    p2 = p2.copy()
    p2["returning"] = p2["attended_s1"].astype(int) == 1
    rows = [contrast(p1, "W1C1", "W1C2", "W1 primary (RQ2): change in using minus change in checking"),
            contrast(p1, ["W1K1", "W1K2", "W1K3", "W1C1"], "W1C2", "W1 secondary: mean change on the other four items minus checking"),
            contrast(p2, "ANCHOR_C1", "ANCHOR_C2", "W2 anchors: using minus checking, all pairs"),
            contrast(p2[~p2.returning], "ANCHOR_C1", "ANCHOR_C2", "W2 anchors: first-time attendees"),
            contrast(p2[p2.returning], "ANCHOR_C1", "ANCHOR_C2", "W2 anchors: returning attendees")]
    ct = pd.DataFrame(rows)
    ct.to_csv(tdir / "contrasts.csv", index=False)
    md += ["## Using versus checking confidence (within person)", "",
           "Positive differences mean confidence in using AI rose more than confidence in identifying errors.", "",
           md_table(ct), ""]

    # roster attendance against self-report (W2 pairs)
    sr = p2["w1_attend_selfreport"].fillna("").str.startswith("Yes")
    md += [f"Roster and self-report agree on prior Workshop 1 attendance for {int((sr == p2.returning).sum())} of {len(p2)} Workshop 2 pairs.", ""]

    # ------------------------------------------------------------------ first exposure
    new = p2[~p2.returning]
    fe = []
    for a, b, lab in [("W1C1", "ANCHOR_C1", "Confidence using AI tools"), ("W1C2", "ANCHOR_C2", "Confidence identifying errors")]:
        x = (p1[f"{a}_post"] - p1[f"{a}_pre"]).dropna().values
        y = (new[f"{b}_post"] - new[f"{b}_pre"]).dropna().values
        p, _ = rank_sum_perm(x, y)
        fe.append(dict(item=lab, w1_n=len(x), w1_pre=p1[f"{a}_pre"].mean(), w1_change=x.mean(), w1_sd=x.std(ddof=1),
                       w2_first_n=len(y), w2_first_pre=new[f"{b}_pre"].mean(), w2_first_change=y.mean(), w2_first_sd=y.std(ddof=1), p_perm=p))
    x = ((p1.W1C1_post - p1.W1C1_pre) - (p1.W1C2_post - p1.W1C2_pre)).dropna().values
    z = new[["ANCHOR_C1_pre", "ANCHOR_C1_post", "ANCHOR_C2_pre", "ANCHOR_C2_post"]].dropna()
    y = ((z.ANCHOR_C1_post - z.ANCHOR_C1_pre) - (z.ANCHOR_C2_post - z.ANCHOR_C2_pre)).values
    p, _ = rank_sum_perm(x, y)
    fe.append(dict(item="Using minus checking (difference in change)", w1_n=len(x), w1_pre=np.nan, w1_change=x.mean(), w1_sd=x.std(ddof=1),
                   w2_first_n=len(y), w2_first_pre=np.nan, w2_first_change=y.mean(), w2_first_sd=y.std(ddof=1), p_perm=p))
    fe = pd.DataFrame(fe)
    fe.to_csv(tdir / "first_exposure.csv", index=False)
    md += ["## First exposure on identical items (exploratory)", "", md_table(fe), ""]

    # ------------------------------------------------------------------ W2 baseline by prior attendance
    c2 = c2.copy()
    roster_att = pd.to_numeric(c2["attended_s1"], errors="coerce")
    self_att = c2["w1_attend_selfreport"].fillna("").str.startswith("Yes")
    c2["prior"] = np.where(roster_att.notna(), roster_att == 1, self_att)
    base = []
    for it in ["ANCHOR_C1", "ANCHOR_C2", "FORT1", "FORT2", "FORT3", "CRAFT_KNOW", "W2K1", "W2K2", "W2K3", "W2C1", "W2C2"]:
        a, b = c2[c2.prior][f"{it}_pre"].dropna().values, c2[~c2.prior][f"{it}_pre"].dropna().values
        p, d = rank_sum_perm(a, b)
        base.append(dict(item=it, label=LABEL[it], attended_n=len(a), attended_mean=a.mean(), not_n=len(b), not_mean=b.mean(), difference=d, p_perm=p))
    base = pd.DataFrame(base)
    base.to_csv(tdir / "w2_baseline_by_prior_attendance.csv", index=False)
    md += [f"## Workshop 2 baseline by prior attendance (exploratory; {int(c2.prior.sum())} attended Workshop 1, {int((~c2.prior).sum())} did not)", "",
           md_table(base, ["item", "attended_n", "attended_mean", "not_n", "not_mean", "difference", "p_perm"]), ""]

    # ------------------------------------------------------------------ delayed-entry comparison (conditional)
    assigned2 = pd.to_numeric(c2["assigned_s2"], errors="coerce")
    grp = c2[(~c2.prior)]
    grp_assigned = c2[(~c2.prior) & (assigned2 == 1)]
    de = []
    for a, b, lab in [("W1C1", "ANCHOR_C1", "Confidence using AI tools"), ("W1C2", "ANCHOR_C2", "Confidence identifying errors")]:
        for name, g in [("all first-time W2 pre-survey respondents", grp), ("first-time respondents assigned to W2 on the roster", grp_assigned)]:
            ctrl = g[f"{b}_pre"].dropna().values
            pp, dd = rank_sum_perm(p1[f"{a}_post"].values, ctrl)
            pq, dq = rank_sum_perm(p1[f"{a}_pre"].values, ctrl)
            de.append(dict(item=lab, comparison_group=name, w1_n=len(p1), w1_pre=p1[f"{a}_pre"].mean(), w1_post=p1[f"{a}_post"].mean(),
                           group_n=len(ctrl), group_pre_one_week_later=ctrl.mean(), post_minus_group=dd, p_post_vs_group=pp,
                           baseline_gap=dq, p_baseline=pq))
    de = pd.DataFrame(de)
    de.to_csv(tdir / "delayed_entry.csv", index=False)
    md += ["## Delayed-entry comparison (exploratory; reported only if session assignment was by random draw)", "",
           md_table(de), ""]

    # ------------------------------------------------------------------ repeaters
    rep = p1.merge(p2, on="study_id", suffixes=("_w1", "_w2"))
    rr = dict(n=len(rep))
    if len(rep):
        for nm, cols in [("using", ["W1C1_pre", "W1C1_post", "ANCHOR_C1_pre", "ANCHOR_C1_post"]), ("checking", ["W1C2_pre", "W1C2_post", "ANCHOR_C2_pre", "ANCHOR_C2_post"])]:
            v = rep[cols]
            rr[f"{nm}_means"] = [round(float(m), 2) for m in v.mean()]
            rr[f"{nm}_fell_between_sessions"] = int((v.iloc[:, 2] < v.iloc[:, 1]).sum())
            rr[f"{nm}_at_or_below_start_before_w2"] = int((v.iloc[:, 2] <= v.iloc[:, 0]).sum())
    json.dump(rr, open(tdir / "repeaters.json", "w"), indent=2)
    md += ["## Respondents with analyzed pairs in both workshops (descriptive)", "", "```", json.dumps(rr, indent=2), "```", ""]

    # ------------------------------------------------------------------ participants
    def demo(df, n):
        rows = []
        for col, order in [("role", None), ("grade_band", ["K-2", "3-5", "6-8", "9-12", "Multiple"]),
                           ("experience", ["0 (pre-service)", "1-3 years", "4-7 years", "8-15 years", "16+ years"])]:
            vc = df[col].fillna("").value_counts()
            for k in (order or sorted(vc.index)):
                rows.append((col, k, int(vc.get(k, 0))))
        for c in [c for c in df.columns if c.startswith("subj_")]:
            rows.append(("subject (multi-select)", c[5:], int(df[c].sum())))
        if "prior_ai_use" in df:
            for k in ["Never", "Rarely (tried once or twice)", "Sometimes (monthly)", "Often (weekly)", "Daily"]:
                rows.append(("prior AI use for teaching", k, int((df.prior_ai_use == k).sum())))
        if "noyce" in df:
            for k in ["Yes", "No", "Not sure"]:
                rows.append(("Noyce Fellow or Scholar", k, int((df.noyce == k).sum())))
        return pd.DataFrame(rows, columns=["characteristic", "level", n])
    part = demo(p1, "w1_n14").merge(demo(p2, "w2_n22"), on=["characteristic", "level"], how="outer", sort=False)
    for c in ["w1_n14", "w2_n22"]:
        part[c] = part[c].map(lambda v: "" if pd.isna(v) else str(int(v)))
    part.to_csv(tdir / "participants.csv", index=False)
    md += ["## Participants in the analyzed pairs", "", md_table(part), ""]

    # ------------------------------------------------------------------ between-session practice, intentions, NPS
    att = c2[c2.prior]
    bs = [("Respondents", len(att))]
    for k in ["Not at all", "Once or twice", "A few times", "Regularly (weekly or more)"]:
        bs.append((f"AI use since Workshop 1: {k}", int((att.w1e1_ai_use_since_w1 == k).sum())))
    for key, lab in [("e2_shared_colleague", "Shared something learned with a colleague"), ("e2_crosschecked_source", "Cross-checked an AI output against an authoritative source"),
                     ("e2_used_template", "Used the CRAFT lesson-prompt template"), ("e2_modified_lesson", "Modified a lesson based on an AI-generated artifact"),
                     ("e2_compared_llms", "Compared outputs from two or more LLMs"), ("e2_none", "None of the listed actions")]:
        bs.append((lab, int(att[key].sum())))
    bs = pd.DataFrame(bs, columns=["between-session practice (consenting respondents who attended Workshop 1)", "count"])
    bs.to_csv(tdir / "between_session.csv", index=False)
    md += ["## Practice between sessions", "", md_table(bs), ""]

    it = []
    for lab, s in [("W1 post: use AI tools for lesson planning next month", p1.intent_use_ai), ("W2 post: use AI tools for lesson planning next month", p2.intent_use_ai),
                   ("W2 post: systematically verify AI outputs next month", p2.intent_verify_ai)]:
        s = s.dropna()
        it.append(dict(item=lab, n=len(s), rated_4_or_5=int((s >= 4).sum()), mean=s.mean(), counts="/".join(map(str, counts(s)))))
    it = pd.DataFrame(it)
    it.to_csv(tdir / "intentions.csv", index=False)
    d = (p2.intent_use_ai - p2.intent_verify_ai).dropna().values
    t = signed_rank_exact(d)
    md += ["## Stated intentions", "", md_table(it), "",
           f"After Workshop 2, use minus verify: mean {d.mean():+.2f}; {t['n_pos']} higher on use, {t['n_zero']} equal, {t['n_neg']} higher on verify; exact p = {fmt_p(t['p'])}.", ""]

    nps = []
    for lab, s in [("Workshop 1", p1.nps), ("Workshop 2", p2.nps)]:
        s = s.dropna()
        pro, det = int((s >= 9).sum()), int((s <= 6).sum())
        nps.append(dict(workshop=lab, n=len(s), promoters=pro, passives=len(s) - pro - det, detractors=det, nps=round(100 * (pro - det) / len(s))))
    nps = pd.DataFrame(nps)
    nps.to_csv(tdir / "nps.csv", index=False)
    md += ["## Net Promoter Score among analyzed respondents", "", md_table(nps), ""]

    # ------------------------------------------------------------------ sensitivity
    sens = []

    def add(label, d1, d2, zero="pratt"):
        r1 = item_row(d1, "W1C1", zero); r2 = item_row(d1, "W1C2", zero); c = contrast(d1, "W1C1", "W1C2", "")
        a1 = item_row(d2, "ANCHOR_C1", zero); a2 = item_row(d2, "ANCHOR_C2", zero); cc = contrast(d2, "ANCHOR_C1", "ANCHOR_C2", "")
        if zero != "pratt":
            x = d1[["W1C1_pre", "W1C1_post", "W1C2_pre", "W1C2_post"]].dropna()
            c["p_exact"] = signed_rank_exact(((x.W1C1_post - x.W1C1_pre) - (x.W1C2_post - x.W1C2_pre)).values, zero)["p"]
        sens.append(dict(analysis=label, w1_n=r1["n"], w1_using_change=r1["change"], w1_using_p=r1["p_exact"], w1_checking_change=r2["change"], w1_checking_p=r2["p_exact"],
                         w1_difference=c["difference"], w1_difference_p=c["p_exact"],
                         w2_n=a2["n"], w2_using_change=a1["change"], w2_checking_change=a2["change"], w2_checking_p=a2["p_exact"], w2_difference=cc["difference"], w2_difference_p=cc["p_exact"]))
    strict = lambda d: d[(d.post_link == "email") & d.pre_link.isin(["full name", "first and last name"])]
    complete = lambda d, its: d[d[[f"{i}_{s}" for i in its for s in ("pre", "post")]].notna().all(axis=1)]
    early = lambda d: d[d.pre_timing == "before session start"]
    add("All analyzed pairs", p1, p2)
    add("Email and full-name linkage only", strict(p1), strict(p2))
    add("Complete on every item", complete(p1, W1), complete(p2, W2))
    add("Pre-survey finished before session start", early(p1), early(p2))
    add("Zeros discarded (Wilcoxon) instead of ranked (Pratt)", p1, p2, zero="wilcox")
    sens = pd.DataFrame(sens)
    sens.to_csv(tdir / "sensitivity.csv", index=False)
    md += ["## Sensitivity analyses (using = C1, checking = C2)", "", md_table(sens), ""]

    # ------------------------------------------------------------------ attrition
    at = []
    for w, c, its in [("Workshop 1", c1, ["W1C1", "W1C2", "W1K1"]), ("Workshop 2", c2, ["ANCHOR_C1", "ANCHOR_C2", "W2K1"])]:
        for flag, lab in [(1, "analyzed"), (0, "not analyzed")]:
            g = c[c.analyzed == flag]
            row = dict(workshop=w, group=lab, n=len(g), in_service=int((g.role == "In-service").sum()))
            for i in its:
                row[f"{i}_pre_mean"] = g[f"{i}_pre"].mean()
            if "prior" in g:
                row["attended_w1"] = int(g.prior.sum())
            at.append(row)
    at = pd.DataFrame(at)
    at.to_csv(tdir / "attrition.csv", index=False)
    md += ["## Consenting pre-survey respondents: analyzed versus not analyzed", "", md_table(at), ""]

    md += ["## Sample flow", "", "```", json.dumps(flow, indent=2), "```", ""]
    (out_dir / "results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
