"""Score result.json against human-marked event intervals for the same clip."""
import argparse, json, math
from pathlib import Path
from app import percentile

KINDS=("station_empty_candidate","possible_handheld_phone")

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def evaluate(result,labels):
    duration=float(labels["duration_s"])
    if not math.isfinite(duration) or duration<=0: raise ValueError("invalid duration")
    events=result["events"]
    truth=labels["events"]
    for z in truth:
        if z["kind"] not in KINDS or not 0<=z["start_s"]<z["end_s"]<=duration:
            raise ValueError("invalid reference event")
    if any(z["kind"] not in KINDS or not 0<=z["start_s"]<=z["alert_s"]<=duration+.05 for z in events):
        raise ValueError("invalid prediction or clips do not match")
    res={}
    for kind in KINDS:
        gold=sorted([z for z in truth if z["kind"]==kind],key=lambda z:z["end_s"])
        found=sorted([z for z in events if z["kind"]==kind],key=lambda z:z["alert_s"])
        delays=[]; used=set()
        for a in found:
            for j,z in enumerate(gold):
                if j not in used and z["start_s"]<=a["alert_s"]<=z["end_s"]:
                    used.add(j)
                    delays.append(a["alert_s"]-z["start_s"])
                    break
        tp=len(used); fp=len(found)-tp; fn=len(gold)-tp
        res[kind]={"tp":tp,"fp":fp,"fn":fn,"precision":tp/len(found) if found else None,
                   "recall":tp/len(gold) if gold else None,
                   "p95_time_to_alert_s":percentile(delays,.95),
                   "fp_per_hour_negative_only":fp/(duration/3600) if not gold else None}
    return res

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("result"); a.add_argument("labels")
    o=a.parse_args()
    print(json.dumps(evaluate(read(o.result),read(o.labels)),indent=2))
