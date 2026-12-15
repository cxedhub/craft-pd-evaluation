"""Build the LaTeX result tables for the revised manuscript from the aggregate analysis tables.

Usage: python3 -I gen_tables.py <analysis out/tables dir> <parts dir>
Writes t_participants.tex, t_w1.tex, t_w2.tex, t_contrast.tex, t_baseline.tex.
"""
import sys
from pathlib import Path

import pandas as pd


def p_fmt(p):
    p = float(p)
    if p < 0.001:
        return "$<$\\,.001"
    return f"{p:.3f}".lstrip("0")


def num(x, d=2):
    s = f"{float(x):.{d}f}"
    return s.replace("-", "$-$")


def ci(lo, hi):
    return f"[{num(lo)}, {num(hi)}]"


NOTE_ITEMS = (
    "\\noindent{\\footnotesize{$M$ = mean; $SD$ = standard deviation. Change is the mean of post minus pre with a "
    "95\\% percentile bootstrap interval. Same/up/down counts respondents whose rating was unchanged, higher, or "
    "lower. $p$ is from a two-sided exact Wilcoxon signed-rank test; $p_{\\mathrm{Holm}}$ is adjusted across the 16 "
    "item-level tests in the two workshops. $g_{av}$ is Hedges' standardized mean change with a bootstrap interval; "
    "$r$ is the matched-pairs rank-biserial correlation.}}"
)

HEAD_ITEMS = (
    "    \\toprule\n"
    "    \\textbf{Item} & \\textbf{$n$} & \\textbf{Pre $M$ ($SD$)} & \\textbf{Post $M$ ($SD$)} & "
    "\\textbf{Change [95\\% CI]} & \\textbf{Same/ up/down} & \\textbf{$p$} & \\textbf{$p_{\\mathrm{Holm}}$} & "
    "\\textbf{$g_{av}$ [95\\% CI]} & \\textbf{$r$} \\\\\n"
    "    \\midrule\n"
)

COLS_ITEMS = (
    "@{}>{\\raggedright\\arraybackslash}X"
    ">{\\centering\\arraybackslash}p{0.45cm}"
    ">{\\centering\\arraybackslash}p{1.75cm}"
    ">{\\centering\\arraybackslash}p{1.75cm}"
    ">{\\centering\\arraybackslash}p{2.5cm}"
    ">{\\centering\\arraybackslash}p{1.3cm}"
    ">{\\centering\\arraybackslash}p{1.0cm}"
    ">{\\centering\\arraybackslash}p{1.0cm}"
    ">{\\centering\\arraybackslash}p{2.35cm}"
    ">{\\centering\\arraybackslash}p{0.6cm}@{}"
)


def item_row(r, label):
    return (f"    {label} & {int(r.n)} & {num(r.pre_mean)} ({num(r.pre_sd)}) & {num(r.post_mean)} ({num(r.post_sd)}) & "
            f"{num(r.change)} {ci(r.change_lo, r.change_hi)} & {int(r.same)}/{int(r.up)}/{int(r.down)} & "
            f"{p_fmt(r.p_exact)} & {p_fmt(r.p_holm)} & {num(r.g_av)} {ci(r.g_lo, r.g_hi)} & {num(r.r_rb)} \\\\\n")


def table_items(t, rows, caption, label, groups=None):
    out = ["\\begin{table}[H]\n", f"  \\caption{{{caption}}}\n", f"  \\label{{{label}}}\n",
           "  \\small\\renewcommand{\\arraystretch}{1.12}\\setlength{\\tabcolsep}{3pt}\n", "  \\begin{adjustwidth}{-\\extralength}{0cm}\n",
           f"  \\begin{{tabularx}}{{\\fulllength}}{{{COLS_ITEMS}}}\n", HEAD_ITEMS]
    for code, lab in rows:
        if groups and code in groups:
            out.append(f"    \\addlinespace[3pt]\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{groups[code]}}}}} \\\\\n")
        out.append(item_row(t.loc[code], lab))
    out += ["    \\bottomrule\n", "  \\end{tabularx}\n", "  \\end{adjustwidth}\n", f"  {NOTE_ITEMS}\n", "\\end{table}\n"]
    return "".join(out)


def main(tables, parts):
    t1 = pd.read_csv(tables / "items_w1.csv").set_index("item")
    t2 = pd.read_csv(tables / "items_w2.csv").set_index("item")

    w1_rows = [("W1K1", "K1 Understanding of how LLMs work"),
               ("W1K2", "K2 Ability to write an effective prompt"),
               ("W1K3", "K3 Familiarity with differences between AI platforms"),
               ("W1C1", "C1 Confidence using AI tools for STEM teaching"),
               ("W1C2", "C2 Confidence identifying errors in AI-generated content")]
    (parts / "t_w1.tex").write_text(table_items(
        t1, w1_rows,
        "Self-ratings before and after Workshop 1 (Using AI for STEM), $n=14$ pairs. Scores run from 1 to 5.",
        "tab:w1"))

    w2_rows = [("W2K1", "W2K1 Understanding of common ways AI produces errors"),
               ("W2K2", "W2K2 Ability to verify AI-generated code"),
               ("W2K3", "W2K3 Familiarity with structured verification frameworks"),
               ("W2C1", "W2C1 Confidence teaching students to evaluate AI content"),
               ("W2C2", "W2C2 Confidence addressing academic integrity concerns"),
               ("FORT1", "FORT1 Confidence comparing outputs across LLMs"),
               ("FORT2", "FORT2 Confidence cross-checking against authoritative sources"),
               ("FORT3", "FORT3 Confidence designing adversarial prompts"),
               ("CRAFT_KNOW", "CRAFT Familiarity with the CRAFT cycle"),
               ("ANCHOR_C1", "C1 Confidence using AI tools for STEM teaching"),
               ("ANCHOR_C2", "C2 Confidence identifying errors in AI-generated content")]
    groups = {"W2K1": "Verification items", "FORT1": "Checking-practice items and familiarity with CRAFT",
              "ANCHOR_C1": "Items repeated from Workshop 1"}
    (parts / "t_w2.tex").write_text(table_items(
        t2, w2_rows,
        "Self-ratings before and after Workshop 2 (Verifying STEM AI Outputs), $n=22$ pairs "
        "($n=21$ where one respondent skipped an item). Scores run from 1 to 5.",
        "tab:w2", groups))

    # ---------------- contrasts with sensitivity rows
    c = pd.read_csv(tables / "contrasts.csv")
    s = pd.read_csv(tables / "sensitivity.csv").set_index("analysis")
    cols = ("@{}>{\\raggedright\\arraybackslash}X"
            ">{\\centering\\arraybackslash}p{0.6cm}"
            ">{\\centering\\arraybackslash}p{1.5cm}"
            ">{\\centering\\arraybackslash}p{1.5cm}"
            ">{\\centering\\arraybackslash}p{3.0cm}"
            ">{\\centering\\arraybackslash}p{2.6cm}"
            ">{\\centering\\arraybackslash}p{1.0cm}"
            ">{\\centering\\arraybackslash}p{0.9cm}@{}")

    def crow(r, label):
        return (f"    {label} & {int(r.n)} & {num(r.change_a)} & {num(r.change_b)} & {num(r.difference)} {ci(r.lo, r.hi)} & "
                f"{int(r.higher_a)}/{int(r.equal)}/{int(r.higher_b)} & {p_fmt(r.p_exact)} & {num(r.r_rb)} \\\\\n")

    def srow(name, label):
        r = s.loc[name]
        return (f"    {label} & {int(r.w1_n)} & {num(r.w1_using_change)} & {num(r.w1_checking_change)} & "
                f"{num(r.w1_difference)} & & {p_fmt(r.w1_difference_p)} & \\\\\n")

    out = ["\\begin{table}[H]\n",
           "  \\caption{Within-person comparison of the change in confidence in using AI tools (C1) with the change in "
           "confidence in identifying errors in AI-generated content (C2). Positive differences mean that confidence "
           "in using AI rose more. The first row is the planned test of the second research question; all other rows "
           "are secondary, sensitivity, or exploratory analyses.}\n",
           "  \\label{tab:contrast}\n", "  \\small\\renewcommand{\\arraystretch}{1.12}\n",
           "  \\begin{adjustwidth}{-\\extralength}{0cm}\n", f"  \\begin{{tabularx}}{{\\fulllength}}{{{cols}}}\n",
           "    \\toprule\n",
           "    \\textbf{Comparison} & \\textbf{$n$} & \\textbf{Change, using} & \\textbf{Change, checking} & "
           "\\textbf{Difference [95\\% CI]} & \\textbf{Using higher/ equal/checking higher} & \\textbf{$p$} & "
           "\\textbf{$r$} \\\\\n", "    \\midrule\n",
           "    \\multicolumn{8}{@{}l}{\\textit{Workshop 1}} \\\\\n",
           crow(c.iloc[0], "Planned comparison: change in C1 minus change in C2"),
           crow(c.iloc[1], "Secondary: mean change on K1, K2, K3, and C1 minus change in C2"),
           "    \\addlinespace[3pt]\\multicolumn{8}{@{}l}{\\textit{Sensitivity analyses of the planned comparison}} \\\\\n",
           srow("Email and full-name linkage only", "Pairs linked by email address and full name only"),
           srow("Complete on every item", "Pairs complete on every item"),
           srow("Pre-survey finished before session start", "Pre-survey finished before the session began"),
           srow("Zeros discarded (Wilcoxon) instead of ranked (Pratt)", "Zero differences discarded instead of ranked"),
           "    \\addlinespace[3pt]\\multicolumn{8}{@{}l}{\\textit{Workshop 2 (exploratory)}} \\\\\n",
           crow(c.iloc[2], "All pairs with both items"),
           crow(c.iloc[3], "Respondents who had not attended Workshop 1"),
           crow(c.iloc[4], "Respondents who had attended Workshop 1"),
           "    \\bottomrule\n", "  \\end{tabularx}\n", "  \\end{adjustwidth}\n",
           "  \\noindent{\\footnotesize{Change is the mean of post minus pre. The difference is the mean within-person "
           "difference between the two changes, with a 95\\% percentile bootstrap interval. $p$ is from a two-sided "
           "exact Wilcoxon signed-rank test on the within-person differences, unadjusted. $r$ is the matched-pairs "
           "rank-biserial correlation. Intervals and counts were not computed for the sensitivity analyses.}}\n",
           "\\end{table}\n"]
    (parts / "t_contrast.tex").write_text("".join(out))

    # ---------------- Workshop 2 baseline by prior attendance
    b = pd.read_csv(tables / "w2_baseline_by_prior_attendance.csv").set_index("item")
    order = [("ANCHOR_C1", "C1 Confidence using AI tools for STEM teaching"),
             ("ANCHOR_C2", "C2 Confidence identifying errors in AI-generated content"),
             ("FORT1", "FORT1 Confidence comparing outputs across LLMs"),
             ("FORT2", "FORT2 Confidence cross-checking against authoritative sources"),
             ("FORT3", "FORT3 Confidence designing adversarial prompts"),
             ("CRAFT_KNOW", "CRAFT Familiarity with the CRAFT cycle"),
             ("W2K1", "W2K1 Understanding of common ways AI produces errors"),
             ("W2K2", "W2K2 Ability to verify AI-generated code"),
             ("W2K3", "W2K3 Familiarity with structured verification frameworks"),
             ("W2C1", "W2C1 Confidence teaching students to evaluate AI content"),
             ("W2C2", "W2C2 Confidence addressing academic integrity concerns")]
    n_att, n_not = int(b.attended_n.iloc[0]), int(b.not_n.iloc[0])
    out = ["\\begin{table}[H]\n",
           "  \\caption{Workshop 2 pre-survey means by attendance at Workshop 1, among consenting pre-survey "
           "respondents (exploratory). Prior attendance comes from the roster, or from the respondent's own report "
           "when the pre-survey carried no name.}\n",
           "  \\label{tab:baseline}\n", "  \\small\\renewcommand{\\arraystretch}{1.1}\n",
           "  \\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X"
           ">{\\centering\\arraybackslash}p{1.9cm}>{\\centering\\arraybackslash}p{1.9cm}"
           ">{\\centering\\arraybackslash}p{1.5cm}>{\\centering\\arraybackslash}p{1.0cm}@{}}\n",
           "    \\toprule\n",
           f"    \\textbf{{Item}} & \\textbf{{Attended ($n={n_att}$)}} & \\textbf{{Did not attend ($n={n_not}$)}} & "
           "\\textbf{Difference} & \\textbf{$p$} \\\\\n", "    \\midrule\n"]
    for code, lab in order:
        r = b.loc[code]
        assert int(r.attended_n) == n_att and int(r.not_n) == n_not
        out.append(f"    {lab} & {num(r.attended_mean)} & {num(r.not_mean)} & {num(r.difference)} & {p_fmt(r.p_perm)} \\\\\n")
    out += ["    \\bottomrule\n", "  \\end{tabularx}\n",
            "  \\noindent{\\footnotesize{$p$ is a permutation $p$-value for the rank-sum statistic (200,000 "
            "relabelings), unadjusted and descriptive.}}\n", "\\end{table}\n"]
    (parts / "t_baseline.tex").write_text("".join(out))

    # ---------------- participants
    pt = pd.read_csv(tables / "participants.csv")

    def val(ch, level, col):
        m = pt[(pt.characteristic == ch) & (pt.level == level)]
        assert len(m) == 1, (ch, level)
        v = m.iloc[0][col]
        return "" if pd.isna(v) else str(int(float(v)))

    pairs2 = pd.read_csv(tables.parent / "data" / "w2_pairs.csv")
    att = int((pairs2.attended_s1 == 1).sum()); notatt = int((pairs2.attended_s1 == 0).sum())
    assert att + notatt == len(pairs2) == 22
    spec = [("Role", "role", [("In-service teacher", "In-service"),
                              ("Pre-service teacher, student teacher or intern", "Pre-service (student teacher or intern)"),
                              ("Pre-service teacher, not yet in a classroom", "Pre-service (not yet in a classroom)")]),
            ("Grade band", "grade_band", [("K--2", "K-2"), ("3--5", "3-5"), ("6--8", "6-8"), ("9--12", "9-12")]),
            ("Years of teaching experience", "experience",
             [("0 (pre-service)", "0 (pre-service)"), ("1--3", "1-3 years"), ("4--7", "4-7 years"),
              ("8--15", "8-15 years"), ("16 or more", "16+ years")]),
            ("Subjects taught (all that apply)", "subject (multi-select)",
             [("Science", "science"), ("Mathematics", "math"), ("Engineering", "engineering"),
              ("Other STEM", "other_stem"), ("Computer science or technology", "computer_science_technology"),
              ("Non-STEM", "non_stem")]),
            ("Noyce Fellow or Scholar", "Noyce Fellow or Scholar", [("Yes", "Yes"), ("Not sure", "Not sure")]),
            ("Use of AI tools for teaching before Workshop 1", "prior AI use for teaching",
             [("Never", "Never"), ("Rarely (tried once or twice)", "Rarely (tried once or twice)"),
              ("Sometimes (monthly)", "Sometimes (monthly)"), ("Often (weekly)", "Often (weekly)"), ("Daily", "Daily")])]
    out = ["\\begin{table}[H]\n",
           "  \\caption{Characteristics of the analyzed respondents, from the pre-surveys and, for Noyce status, the "
           "post-surveys. Values are numbers of respondents.}\n",
           "  \\label{tab:participants}\n", "  \\small\\renewcommand{\\arraystretch}{1.05}\n",
           "  \\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}X"
           ">{\\centering\\arraybackslash}p{2.6cm}>{\\centering\\arraybackslash}p{2.6cm}@{}}\n",
           "    \\toprule\n",
           "    \\textbf{Characteristic} & \\textbf{Workshop 1 ($n=14$)} & \\textbf{Workshop 2 ($n=22$)} \\\\\n",
           "    \\midrule\n"]
    for title, ch, levels in spec:
        out.append(f"    \\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\\n")
        for shown, level in levels:
            a, bb = val(ch, level, "w1_n14"), val(ch, level, "w2_n22")
            if ch == "prior AI use for teaching":
                bb = "--"
            out.append(f"    \\quad {shown} & {a} & {bb} \\\\\n")
        out.append("    \\addlinespace[2pt]\n")
    out.append("    \\multicolumn{3}{@{}l}{\\textit{Attended Workshop 1}} \\\\\n")
    out.append(f"    \\quad Yes & -- & {att} \\\\\n")
    out.append(f"    \\quad No & -- & {notatt} \\\\\n")
    out += ["    \\bottomrule\n", "  \\end{tabularx}\n",
            "  \\noindent{\\footnotesize{A dash marks a question that was not asked in that workshop's surveys.}}\n",
            "\\end{table}\n"]
    (parts / "t_participants.tex").write_text("".join(out))
    print("tables written")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
