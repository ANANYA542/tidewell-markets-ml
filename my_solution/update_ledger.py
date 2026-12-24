"""Record the R003-R005 results and add predictions R006 and R007. Safe to run twice.

    .venv/bin/python my_solution/update_ledger.py

Existing rows keep your own wording; only the result, status and notes are filled in.
A copy of the old ledger is saved to ledger/ledger_backup.csv first.
"""
import csv
import shutil
import sys

PATH = "ledger/ledger.csv"
E="python my_solution/edge_by_strength.py --data data/parquet --start 2023-09-04 --end 2023-09-08"
B=E.replace("edge_by_strength","breakeven")
F="python my_solution/fresh_weeks.py --data data/parquet --calib 2023-09-04:2023-09-08 --fresh 2023-06-05:2023-06-09 2023-11-06:2023-11-10 2024-01-08:2024-01-12"
S="2023-09-04 to 2023-09-08"; W="2023-06-05 to 06-09; 2023-11-06 to 11-10; 2024-01-08 to 01-12"
def r(id,cmd,hyp,app,h,clock,model,tr,te,metric,val,res,st,note):
    return [id,"2026-12-24","",cmd,hyp,app,h,clock,model,tr,te,metric,val]+[""]*12+[res,st,note]
R=[r("R003",E,"Imbalance above 0.5 held 15 s earns about 1.0 bp gross per round trip (range 0.6 to 1.4), so it roughly breaks even against the 1.0 bp fee","edge by signal strength","15000","one trade at a time","rule",S,"","gross bp per round trip","0.41","Wrong: 0.41 +/- 0.03, below the 0.6 floor","done","Basis: Albers et al. 2025 on BTC. The BTC figure did not carry over to ETH in this week"),
r("R004",E,"At a 15 s hold the 0.95 to 0.99 imbalance band earns at least 0.3 bp more per round trip than the 0.5 to 0.8 band","edge by signal strength","15000","one trade at a time","rule",S,"","gross bp gap between bands","0.38","Right: 0.67 vs 0.29, gap 0.38 +/- 0.05","done","Basis: Gould and Bonart for direction. Stronger signals earn more but no band reaches the 1.0 bp fee"),
r("R005",B,"Skill needed to break even first drops below 0.05 at the 300 s hold","break-even map","300000","1 s","none",S,"","shortest hold (s) with skill needed below 0.05","300","Right: 0.043 at 300 s and 0.096 at 60 s","done","The skill-needed formula flatters imbalance: it passes at 30 s and 60 s yet its strongest 1% earns only 0.65 to 0.72 bp"),
r("R006",F,"Imbalance above 0.99 held 15 s earns 0.6 to 1.0 bp gross over the three fresh weeks, so it still loses after the fee","fresh-week check","15000","one trade at a time","rule",S,W,"gross bp per round trip","","","planned","Basis: 0.86 in R003 run. Wrong if below 0.6 or above 1.0"),
r("R007",F,"Following a big 60 s move for 60 s earns less than the 1.0 bp fee over the three fresh weeks","fresh-week check","60000","1 s","rule",S,W,"gross bp per round trip","","","planned","September showed 1.75 bp before spread but counted overlapping seconds many times. Basis: judgement. Wrong if above 1.0")]

with open(PATH, newline="") as fh:
    rows = [x for x in csv.reader(fh) if x]
head, body = rows[0], rows[1:]
if len(head) != 28 or head[0] != "run_id":
    sys.exit("The first line is not the usual header. Nothing was changed; paste `head -3 ledger/ledger.csv` in the chat.")
bad = [x[0] for x in body if len(x) != 28]
if bad:
    sys.exit(f"These rows are broken: {bad}. Nothing was changed; paste `cat ledger/ledger.csv` in the chat.")
shutil.copy(PATH, "ledger/ledger_backup.csv")
FILL = [head.index(c) for c in ("offline_value", "result_vs_hypothesis", "status", "notes")]
have = {x[0]: x for x in body}
for new in R:
    old = have.get(new[0])
    if old is None:
        body.append(new)
        print(new[0], "added")
    elif new[0] in ("R003", "R004", "R005"):
        for i in FILL:
            old[i] = new[i]
        print(new[0], "result filled in")
    else:
        print(new[0], "already there, left alone")
with open(PATH, "w", newline="") as fh:
    csv.writer(fh, lineterminator="\n").writerows([head] + body)
print("Ledger now holds:", ", ".join(f"{x[0]} ({x[head.index('status')]})" for x in body))
