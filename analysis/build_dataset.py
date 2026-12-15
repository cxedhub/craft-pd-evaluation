#!/usr/bin/env python3
"""Build de-identified analysis files for the CRAFT professional development evaluation.

Usage:
    python3 -I build_dataset.py <dir with the four Qualtrics exports> <attendance roster .xlsx> <output dir>

Rules (the study's analysis plan, version 1.0, 24 November 2026):
  * Consent: only respondents who chose "I consent" on that workshop's pre-survey are kept.
    Non-consenting records and post-surveys with no linked consent record never reach an output file.
  * Linkage: a pre-survey and a post-survey form a pair only when both resolve to the same
    attendance-roster entry (post-survey by email, else by name; pre-survey by name).
    No fuzzy matching and no IP-based matching.
  * Repeats: the first record with item responses per person is used.
  * Order: the pre-survey must be finished before the post-survey is started.
  * Outputs hold study IDs only. Names, emails, IP addresses, affiliations, timestamps,
    and free text are not written.
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEED = 4691392
# Each survey export is found by the part of its file name that says which survey it is.
# The folder must hold exactly one file for each pattern.
FILES = {
    "W1_PRE": "*Workshop-1-PRE_*.xlsx",
    "W1_POST": "*Workshop-1-POST_*.xlsx",
    "W2_PRE": "*Workshop-2-PRE_*.xlsx",
    "W2_POST": "*Workshop-2-POST_*.xlsx",
}
# The post-surveys carry three fields filled in from the roster (name, email address, Noyce status).
# Their column names begin with the network's short name, so they are found by their endings and
# read as ROSTER_NAME, ROSTER_EMAIL, and ROSTER_NOYCE.
ROSTER_FIELDS = ("_NAME", "_EMAIL", "_NOYCE")
ITEMS = {
    "w1": ["W1K1", "W1K2", "W1K3", "W1C1", "W1C2"],
    "w2": ["W2K1", "W2K2", "W2K3", "W2C1", "W2C2", "ANCHOR_C1", "ANCHOR_C2",
           "FORT1", "FORT2", "FORT3", "CRAFT_KNOW"],
}
SESSION = {"w1": ("S1", "2026-04-11"), "w2": ("S2", "2026-04-18")}
START_ET = "11:30:00"          # 8:30 AM Pacific on the export clock (Eastern)
SUBJECTS = ["Science", "Math", "Computer Science / Technology", "Engineering", "Other STEM", "Non-STEM"]
W1E2_OPTIONS = {
    "Compared outputs from two or more LLMs on the same prompt": "e2_compared_llms",
    "Cross-checked an AI output against an authoritative source": "e2_crosschecked_source",
    "Used the CRAFT lesson-prompt template": "e2_used_template",
    "Shared something I learned in W1 with a colleague": "e2_shared_colleague",
    "Modified a lesson based on an AI-generated artifact": "e2_modified_lesson",
    "None of the above": "e2_none",
    "Not applicable": "e2_not_applicable",
}
AGREE = {"strongly disagree": 1, "disagree": 2, "neither agree nor disagree": 3, "agree": 4, "strongly agree": 5}


def lik(x):
    m = re.match(r"^\s*(\d+)", str(x))
    return int(m.group(1)) if m else np.nan


def norm(s):
    s = "" if pd.isna(s) else str(s)
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.sub(r"[^a-z\s\-']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def toks(s):
    return [t for t in re.split(r"[\s\-]+", norm(s)) if t]


def find_export(raw_dir, pattern):
    hits = sorted(raw_dir.glob(pattern))
    if len(hits) != 1:
        sys.exit(f"{raw_dir}: expected one file matching {pattern}, found {len(hits)}")
    return hits[0]


def load(path):
    df = pd.read_excel(path, header=0)
    for ending in ROSTER_FIELDS:
        hits = [c for c in df.columns if str(c).endswith(ending)]
        if len(hits) > 1:
            sys.exit(f"{path.name}: more than one column ends in {ending}")
        if hits:
            df = df.rename(columns={hits[0]: "ROSTER" + ending})
    return df.iloc[1:].reset_index(drop=True)      # row 0 holds the question text


def main(raw_dir, roster_path, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    restricted = out_dir.parent / "restricted"
    restricted.mkdir(exist_ok=True)

    # ---------------- roster -> study IDs
    r = pd.read_excel(roster_path, header=0)
    r.columns = [str(c).strip() for c in r.columns]
    rng = np.random.default_rng(SEED)
    r["study_id"] = [f"P{n:02d}" for n in rng.permutation(len(r)) + 1]
    r["nname"] = r["Name"].map(norm)
    r["nemail"] = r["Email"].astype(str).str.lower().str.strip()
    r["first"] = r["Name"].map(lambda s: (toks(s) or [""])[0])
    r["last"] = r["Name"].map(lambda s: (toks(s) or [""])[-1])
    for s in ["S1", "S2", "S3"]:
        r[f"assigned_{s.lower()}"] = r[f"{s} Assigned [1/0]"].astype(int)
        r[f"attended_{s.lower()}"] = (r[f"{s} Attended"].astype(str).str.strip().str.lower() == "yes").astype(int)
    roster_flags = ["assigned_s1", "assigned_s2", "assigned_s3", "attended_s1", "attended_s2", "attended_s3"]

    def rid_by_name(name):
        n, t = norm(name), toks(name)
        if not t:
            return None, "blank"
        hit = r.index[r["nname"] == n].tolist()
        if len(hit) == 1:
            return hit[0], "full name"
        if len(t) >= 2:
            hit = r.index[(r["first"] == t[0]) & (r["last"] == t[-1])].tolist()
            if len(hit) == 1:
                return hit[0], "first and last name"
            hit = r.index[r["last"] == t[-1]].tolist()
            if len(hit) == 1:
                return hit[0], "single name token"
            hit = r.index[r["first"] == t[0]].tolist()
            if len(hit) == 1:
                return hit[0], "single name token"
        else:
            hit = r.index[(r["first"] == t[0]) | (r["last"] == t[0])].tolist()
            if len(hit) == 1:
                return hit[0], "single name token"
        return None, "not on roster"

    def rid_post(row):
        e = str(row.get("ROSTER_EMAIL", "")).lower().strip()
        if "@" in e:
            hit = r.index[r["nemail"] == e].tolist()
            if len(hit) == 1:
                return hit[0], "email"
        for col in ["PARTICIPANT_ID", "ROSTER_NAME"]:
            rid, how = rid_by_name(row.get(col))
            if rid is not None:
                return rid, how
        return None, "not on roster"

    raw = {k: load(find_export(raw_dir, v)) for k, v in FILES.items()}
    flow = {"roster": {
        "people_on_roster": int(len(r)),
        "lottery_numbers_issued_max": int(r["Lottery #"].max()),
        "assigned_s1": int(r.assigned_s1.sum()), "attended_s1": int(r.attended_s1.sum()),
        "assigned_s2": int(r.assigned_s2.sum()), "attended_s2": int(r.attended_s2.sum()),
        "attended_s2_assigned_s2": int((r.attended_s2 & r.assigned_s2).sum()),
        "attended_s1_and_s2": int((r.attended_s1 & r.attended_s2).sum()),
        "attended_s2_not_s1": int((r.attended_s2 & (1 - r.attended_s1)).sum()),
        "assigned_s3": int(r.assigned_s3.sum()), "attended_s3": int(r.attended_s3.sum()),
    }}

    def demographics(pr_row):
        d = {}
        role = str(pr_row.get("ROLE", ""))
        d["role"] = ("In-service" if role.startswith("In-service") else
                     "Pre-service (student teacher or intern)" if "student teacher" in role else
                     "Pre-service (not yet in a classroom)" if role.startswith("Pre-service") else
                     "Other" if role.strip() and role != "nan" else "")
        d["grade_band"] = "" if pd.isna(pr_row.get("GRADE_BAND")) else str(pr_row.get("GRADE_BAND")).strip()
        d["experience"] = "" if pd.isna(pr_row.get("EXPERIENCE")) else str(pr_row.get("EXPERIENCE")).strip()
        subj = "" if pd.isna(pr_row.get("SUBJECTS")) else str(pr_row.get("SUBJECTS"))
        for s in SUBJECTS:
            key = "subj_" + re.sub(r"[^a-z]+", "_", s.lower()).strip("_")
            d[key] = int(s in subj)
        return d

    anon_counter = [0]
    pair_index, pre_index = [], []
    for w, pre_key, post_key in [("w1", "W1_PRE", "W1_POST"), ("w2", "W2_PRE", "W2_POST")]:
        its = ITEMS[w]
        sess, day = SESSION[w]
        start = pd.Timestamp(f"{day} {START_ET}")
        pr, po = raw[pre_key].copy(), raw[post_key].copy()
        pr["has"] = pr[its].notna().any(axis=1)
        po["has"] = po[its].notna().any(axis=1)
        cons = pr["CONSENT"].fillna("").astype(str)
        pr["consent"] = cons.str.startswith("I consent")
        pr["declined"] = cons.str.startswith("I do not")
        x = pr["PARTICIPANT_ID"].map(rid_by_name)
        pr["rid"] = [a for a, _ in x]
        pr["pre_link"] = [b for _, b in x]
        y = po.apply(rid_post, axis=1)
        po["rid"] = [a for a, _ in y]
        po["post_link"] = [b for _, b in y]

        f = {
            "pre_records": int(len(pr)), "pre_with_responses": int(pr.has.sum()),
            "pre_with_responses_consented": int((pr.has & pr.consent).sum()),
            "pre_with_responses_declined": int((pr.has & pr.declined).sum()),
            "post_records": int(len(po)), "post_with_responses": int(po.has.sum()),
            "post_with_responses_on_roster": int((po.has & po.rid.notna()).sum()),
            "post_linked_by_email": int((po.has & (po.post_link == "email")).sum()),
        }

        # ---- consenting pre-survey respondents with responses, one record per person
        pc = pr[pr.has & pr.consent].copy().sort_values("EndDate")
        linked = pc[pc.rid.notna()].drop_duplicates("rid", keep="first")
        unlinked = pc[pc.rid.isna()].copy()
        # unlinked: named respondents not on the roster are de-duplicated by normalized name; blank names kept as distinct records
        unlinked["nn"] = unlinked["PARTICIPANT_ID"].map(norm)
        named = unlinked[unlinked.nn != ""].drop_duplicates("nn", keep="first")
        blank = unlinked[unlinked.nn == ""]
        pcu = pd.concat([linked, named, blank]).sort_values("EndDate")
        f["pre_consenting_people_with_responses"] = int(len(pcu))
        f["pre_consenting_repeat_records_dropped"] = int(len(pc) - len(pcu))
        f["pre_consenting_blank_name"] = int(len(blank))
        f["pre_consenting_named_not_on_roster"] = int(len(named))

        # ---- post-surveys with responses, first record per roster entry
        pod = po[po.has & po.rid.notna()].sort_values("EndDate").drop_duplicates("rid", keep="first")

        rows_pre, rows_pair = [], []
        for idx, prow in pcu.iterrows():
            rec = {}
            if pd.notna(prow.rid):
                rr = r.loc[int(prow.rid)]
                rec["study_id"] = rr.study_id
                for c in roster_flags:
                    rec[c] = int(rr[c])
            else:
                anon_counter[0] += 1
                rec["study_id"] = f"U{anon_counter[0]:02d}"
                for c in roster_flags:
                    rec[c] = ""
            rec["on_roster"] = int(pd.notna(prow.rid))
            rec["pre_link"] = prow.pre_link
            rec.update(demographics(prow))
            pre_end = pd.to_datetime(prow["EndDate"])
            rec["pre_timing"] = ("before session start" if pre_end < start else
                                 "first 30 minutes" if pre_end < start + pd.Timedelta(minutes=30) else
                                 "later")
            if w == "w1":
                rec["prior_ai_use"] = "" if pd.isna(prow.get("W1P1")) else str(prow.get("W1P1")).strip()
            else:
                att = "" if pd.isna(prow.get("W1_ATTEND")) else str(prow.get("W1_ATTEND")).strip()
                rec["w1_attend_selfreport"] = att
                e1 = "" if pd.isna(prow.get("W1E1")) else str(prow.get("W1E1")).strip()
                rec["w1e1_ai_use_since_w1"] = e1
                e2 = "" if pd.isna(prow.get("W1E2")) else str(prow.get("W1E2"))
                for label, key in W1E2_OPTIONS.items():
                    rec[key] = int(label in e2)
                rec["w1e3_answered"] = int(pd.notna(prow.get("W1E3")) and str(prow.get("W1E3")).strip() != "")
            for it in its:
                rec[f"{it}_pre"] = lik(prow[it])
            # pair?
            pair = None
            if pd.notna(prow.rid) and int(prow.rid) in set(pod.rid.astype(int)):
                qrow = pod[pod.rid.astype(int) == int(prow.rid)].iloc[0]
                if pd.to_datetime(prow["EndDate"]) < pd.to_datetime(qrow["StartDate"]):
                    pair = qrow
            rec["analyzed"] = int(pair is not None)
            rows_pre.append(dict(rec))
            pre_index.append(dict(workshop=w, study_id=rec["study_id"], pre_idx=int(idx)))
            if pair is not None:
                pair_index.append(dict(workshop=w, study_id=rec["study_id"], pre_idx=int(idx), post_idx=int(pair.name)))
            if pair is not None:
                prec = dict(rec)
                prec["post_link"] = pair.post_link
                post_end = pd.to_datetime(pair["EndDate"])
                prec["post_timing"] = ("session day" if post_end.date() == pd.Timestamp(day).date() else "later day")
                for it in its:
                    prec[f"{it}_post"] = lik(pair[it])
                noy = "" if pd.isna(pair.get("ROSTER_NOYCE")) else str(pair.get("ROSTER_NOYCE")).strip()
                prec["noyce"] = noy
                if w == "w1":
                    prec["intent_use_ai"] = lik(pair.get("W1P2"))
                    prec["nps"] = pd.to_numeric(pair.get("Q26"), errors="coerce")
                else:
                    prec["intent_verify_ai"] = lik(pair.get("W2P1"))
                    prec["intent_use_ai"] = lik(pair.get("ANCHOR_P2"))
                    prec["nps"] = pd.to_numeric(pair.get("Q57"), errors="coerce")
                    a = "" if pd.isna(pair.get("QID60")) else str(pair.get("QID60")).strip().lower()
                    prec["live_agenda_agree"] = AGREE.get(a, np.nan)
                rows_pair.append(prec)

        pre_df = pd.DataFrame(rows_pre)
        pair_df = pd.DataFrame(rows_pair)
        pre_df.to_csv(out_dir / f"{w}_pre_consenting.csv", index=False)
        pair_df.to_csv(out_dir / f"{w}_pairs.csv", index=False)

        f["analyzed_pairs"] = int(len(pair_df))
        f["analyzed_pairs_complete"] = int(pair_df[[f"{i}_{s}" for i in its for s in ("pre", "post")]].notna().all(axis=1).sum())
        f["analyzed_pre_link"] = {k: int(v) for k, v in pair_df.pre_link.value_counts().items()}
        f["analyzed_post_link"] = {k: int(v) for k, v in pair_df.post_link.value_counts().items()}
        f["consenting_pre_not_analyzed"] = int(len(pre_df) - len(pair_df))
        # pairs excluded for a declined consent (count only, for the flow diagram)
        dec = pr[pr.has & pr.declined & pr.rid.notna()]
        f["pairs_excluded_declined"] = int(sum(int(x) in set(pod.rid.astype(int)) for x in dec.rid))
        f["post_with_responses_no_usable_pre"] = int(len(pod) - len(pair_df) - f["pairs_excluded_declined"])
        f["attended_per_roster"] = int(r[f"attended_{sess.lower()}"].sum())
        f["assigned_per_roster"] = int(r[f"assigned_{sess.lower()}"].sum())
        flow[w] = f

    # study-ID key stays in a restricted folder and is not part of any shared output
    r[["study_id", "Lottery #"]].to_csv(restricted / "id_key.csv", index=False)
    pd.DataFrame(pair_index).to_csv(restricted / "pair_index.csv", index=False)
    pd.DataFrame(pre_index).to_csv(restricted / "pre_index.csv", index=False)
    with open(out_dir / "flow.json", "w") as fh:
        json.dump(flow, fh, indent=2)
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
