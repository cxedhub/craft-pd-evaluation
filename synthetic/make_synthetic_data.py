#!/usr/bin/env python3
"""Write SYNTHETIC survey exports and a SYNTHETIC attendance roster that the analysis scripts can read.

Usage:
    python3 synthetic/make_synthetic_data.py [output dir]        (default: synthetic/exports)

Nothing in these files comes from the study's participants. No real response, name, email address, or time stamp
was used to write this script or to choose its settings. The files copy only the layout that analysis/build_dataset.py
expects: the column names of the four survey exports, the answer options of each question, and the columns of the
attendance roster. Every rating is an independent draw from 1 to 5 with equal chances, before and after alike, so the
results computed from these files show no workshop effect and cannot reproduce the numbers in the article.

What the files are built to exercise:
  * 14 analyzable pairs in the first workshop and 22 in the second. These two sizes are the ones the article
    reports, and gen_tables.py and make_figures.py print them in table heads and figure titles.
  * Respondents who declined research use, a repeated pre-survey, a typed name that is not on the roster, blank
    names, a name typed with a middle initial, a name typed as one word, post-surveys linked by name because the
    email field is empty, and pre-surveys finished after the session began. The counts of these cases were picked
    for this script and are not the study's counts.

The export files carry the names that build_dataset.py looks for (its FILES table). They are written to a folder
that .gitignore keeps out of the repository, so that no file with the name of a real export is ever committed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261215                       # fixed, so every run writes the same synthetic values
N_ROSTER = 40
DAY = {"w1": "2026-04-11", "w2": "2026-04-18"}        # the session days that build_dataset.py expects
FILES = {
    ("w1", "pre"): "WRNN-CRAFT-Workshop-1-PRE_April_19__2026_19_34.xlsx",
    ("w1", "post"): "WRNN-CRAFT-Workshop-1-POST_April_19__2026_19_35.xlsx",
    ("w2", "pre"): "WRNN-CRAFT-Workshop-2-PRE_April_19__2026_19_33.xlsx",
    ("w2", "post"): "WRNN-CRAFT-Workshop-2-POST_April_19__2026_19_33.xlsx",
}
ROSTER_FILE = "SYNTHETIC-attendance-roster.xlsx"
ITEMS = {
    "w1": ["W1K1", "W1K2", "W1K3", "W1C1", "W1C2"],
    "w2": ["W2K1", "W2K2", "W2K3", "W2C1", "W2C2", "ANCHOR_C1", "ANCHOR_C2", "FORT1", "FORT2", "FORT3", "CRAFT_KNOW"],
}
ROLES = ["In-service teacher", "Pre-service teacher (student teacher or intern)",
         "Pre-service teacher (not yet in a classroom)"]
GRADES = ["K-2", "3-5", "6-8", "9-12", "Multiple"]
EXPERIENCE = ["0 (pre-service)", "1-3 years", "4-7 years", "8-15 years", "16+ years"]
SUBJECTS = ["Science", "Math", "Computer Science / Technology", "Engineering", "Other STEM", "Non-STEM"]
PRIOR_USE = ["Never", "Rarely (tried once or twice)", "Sometimes (monthly)", "Often (weekly)", "Daily"]
USE_SINCE = ["Not at all", "Once or twice", "A few times", "Regularly (weekly or more)"]
ACTIONS = ["Compared outputs from two or more LLMs on the same prompt",
           "Cross-checked an AI output against an authoritative source",
           "Used the CRAFT lesson-prompt template",
           "Shared something I learned in W1 with a colleague",
           "Modified a lesson based on an AI-generated artifact"]
AGREE = ["Strongly disagree", "Disagree", "Neither agree nor disagree", "Agree", "Strongly agree"]
CONSENT_YES = "I consent to the use of my responses for research (SYNTHETIC)"
CONSENT_NO = "I do not consent to the use of my responses for research (SYNTHETIC)"
NOTE = "SYNTHETIC DATA. Not a participant's answer."


def made_up_names(rng, n):
    """n two-word names. The first word is always 'Synthetic'; the second is a nonsense word of seven letters."""
    cons, vowels, seen = "bdfgklmnprstvz", "aeiou", []
    while len(seen) < n:
        word = "".join(rng.choice(list(cons)) + rng.choice(list(vowels)) for _ in range(3)) + "x"
        if word not in seen:
            seen.append(word)
    return [f"Synthetic {w.capitalize()}" for w in seen]


def stamp(day, hour, minute):
    return f"{day} {hour:02d}:{minute:02d}:00"


def likert(rng):
    return str(int(rng.integers(1, 6)))            # the scripts read the leading digit of each answer


def common(rng):
    k = int(rng.integers(1, 4))
    return dict(ROLE=None, GRADE_BAND=str(rng.choice(GRADES)), EXPERIENCE=str(rng.choice(EXPERIENCE)),
                SUBJECTS=",".join(sorted(rng.choice(SUBJECTS, size=k, replace=False), key=SUBJECTS.index)))


def with_question_row(rows, columns):
    """Survey exports carry the question text in the row under the column names. build_dataset.py drops that row."""
    head = {c: f"SYNTHETIC export. Question text for {c}." for c in columns}
    return pd.DataFrame([head] + rows, columns=columns)


def main(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    names = made_up_names(rng, N_ROSTER)
    emails = [n.split()[1].lower() + "@example.org" for n in names]
    people = list(range(N_ROSTER))

    # ------------------------------------------------------------------ roster
    attended_s1 = set(range(0, 16))
    attended_s2 = set(range(8, 16)) | set(range(18, 36))          # eight people attend both sessions
    assigned_s1, assigned_s2 = set(range(0, 18)), set(range(18, 40))
    roster = pd.DataFrame({
        "Lottery #": rng.permutation(N_ROSTER) + 1,
        "Name": names, "Email": emails,
        "S1 Assigned [1/0]": [int(p in assigned_s1) for p in people],
        "S1 Attended": ["Yes" if p in attended_s1 else "No" for p in people],
        "S2 Assigned [1/0]": [int(p in assigned_s2) for p in people],
        "S2 Attended": ["Yes" if p in attended_s2 else "No" for p in people],
        "S3 Assigned [1/0]": [int(p >= 30) for p in people],
        "S3 Attended": ["No"] * N_ROSTER,
    })
    roster.to_excel(out_dir / ROSTER_FILE, index=False)

    def typed(p, style):
        first, last = names[p].split()
        return {"full": names[p], "initial": f"{first} Q. {last}", "last": last}[style]

    def role_for(i):
        return ROLES[0] if i % 5 else ROLES[1 + (i // 5) % 2]      # mostly in-service; both other roles occur

    # ------------------------------------------------------------------ one workshop
    def workshop(w, paired, pre_only, declined, returning=()):
        day, its = DAY[w], ITEMS[w]
        next_day = str((pd.Timestamp(day) + pd.Timedelta(days=1)).date())
        pre, post = [], []

        def pre_row(i, name, consent=CONSENT_YES, minute=None, hour=10):
            minute = int(rng.integers(40, 60)) if minute is None else minute
            r = dict(StartDate=stamp(day, hour, max(minute - 6, 0)), EndDate=stamp(day, hour, minute),
                     CONSENT=consent, PARTICIPANT_ID=name)
            r.update(common(rng))
            r["ROLE"] = role_for(i)
            if w == "w1":
                r["W1P1"] = str(rng.choice(PRIOR_USE))
            else:
                came = i in returning
                r["W1_ATTEND"] = "Yes" if came else "No"
                r["W1E1"] = str(rng.choice(USE_SINCE)) if came else ""
                picks = rng.choice(ACTIONS, size=int(rng.integers(0, 4)), replace=False) if came else []
                r["W1E2"] = ",".join(picks) if len(picks) else ("None of the above" if came else "Not applicable")
                r["W1E3"] = NOTE if came and rng.random() < 0.5 else ""
            for it in its:
                r[it] = likert(rng)
            return r

        def post_row(p, by_email=True, later_day=False):
            d = next_day if later_day else day
            r = dict(StartDate=stamp(d, 15, int(rng.integers(0, 30))), EndDate=stamp(d, 15, int(rng.integers(31, 59))),
                     PARTICIPANT_ID=names[p], WRNN_NAME=names[p], WRNN_EMAIL=emails[p] if by_email else "",
                     WRNN_NOYCE=str(rng.choice(["Yes", "No", "Not sure"])))
            for it in its:
                r[it] = likert(rng)
            if w == "w1":
                r["W1P2"], r["Q26"] = likert(rng), int(rng.integers(0, 11))
            else:
                r["W2P1"], r["ANCHOR_P2"], r["Q57"] = likert(rng), likert(rng), int(rng.integers(0, 11))
                r["QID60"] = str(rng.choice(AGREE))
            return r

        for k, p in enumerate(paired):
            style = "initial" if k in (3, 9) else "full"            # two names typed with a middle initial
            late = k in (5, 11, 12)                                 # three pre-surveys finished after the start
            pre.append(pre_row(p, typed(p, style), minute=int(rng.integers(32, 55)) if late else None,
                               hour=11 if late else 10))
            post.append(post_row(p, by_email=k not in (6, 13), later_day=(k == 7)))
        pre.append(dict(pre_row(paired[0], typed(paired[0], "full"), hour=11, minute=58)))   # a repeated pre-survey
        for kind, p in pre_only:
            name = {"roster": typed(p, "last") if p is not None else "", "blank": "", "unknown": "Synthetic Nobodyx"}[kind]
            pre.append(pre_row(p if p is not None else 0, name))
        for p in declined:
            pre.append(pre_row(p, typed(p, "full"), consent=CONSENT_NO))
            post.append(post_row(p))

        order = rng.permutation(len(pre))
        pre = [pre[i] for i in order]
        cols_pre = ["StartDate", "EndDate", "CONSENT", "PARTICIPANT_ID", "ROLE", "GRADE_BAND", "EXPERIENCE", "SUBJECTS"] \
            + (["W1P1"] if w == "w1" else ["W1_ATTEND", "W1E1", "W1E2", "W1E3"]) + its
        cols_post = ["StartDate", "EndDate", "PARTICIPANT_ID", "WRNN_NAME", "WRNN_EMAIL", "WRNN_NOYCE"] + its \
            + (["W1P2", "Q26"] if w == "w1" else ["W2P1", "ANCHOR_P2", "Q57", "QID60"])
        with_question_row(pre, cols_pre).to_excel(out_dir / FILES[(w, "pre")], index=False)
        with_question_row(post, cols_post).to_excel(out_dir / FILES[(w, "post")], index=False)
        return len(pre), len(post)

    n1 = workshop("w1", paired=list(range(0, 14)),
                  pre_only=[("roster", 14), ("roster", 15), ("unknown", None)], declined=[16, 17])
    n2 = workshop("w2", paired=list(range(8, 16)) + list(range(18, 32)),
                  pre_only=[("roster", 32), ("roster", 33), ("blank", None), ("blank", None)], declined=[34],
                  returning=set(range(8, 16)))
    print(f"SYNTHETIC files written to {out_dir}/")
    print(f"  roster: {N_ROSTER} made-up people ({ROSTER_FILE})")
    print(f"  workshop 1: {n1[0]} pre-survey rows, {n1[1]} post-survey rows")
    print(f"  workshop 2: {n2[0]} pre-survey rows, {n2[1]} post-survey rows")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "exports")
