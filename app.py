"""Replay annotated detection rows, or scan a local recording. No live or public listeners."""
import argparse, hashlib, html, json, os, sys, time
from pathlib import Path
from dataclasses import asdict
from engine import Config, Engine, replay, seated_candidates

def percentile(values,q):
    if not values: return None
    import math
    s=sorted(values)
    return round(s[max(0,math.ceil(len(s)*q)-1)],2)

def scan(path,weights,device,c,crop_enabled):
    import cv2
    import numpy as np
    from model import YOLOX
    if not path.is_file() or not weights.is_file():
        raise ValueError("a local recording and a local YOLOX-Tiny ONNX file are required")
    m=YOLOX(weights,device)
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("local recording cannot be opened")
    e=Engine(c); counts={}; full=[]; crop_ms=[]; elapsed=[]
    expected=cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps=cap.get(cv2.CAP_PROP_FPS)
    i=0; target=0.; previous=-1.; last_thumb=None; unchanged_since=None; bad=0
    if not 0<fps<=240:
        cap.release()
        raise ValueError("recording FPS unavailable: transcode to constant frame rate and retry")
    t0=time.perf_counter()
    try:
        while True:
            ok,f=cap.read()
            if not ok: break
            pts=cap.get(cv2.CAP_PROP_POS_MSEC)*.001
            t=pts if pts>previous and np.isfinite(pts) else i/fps
            i+=1
            if t<=previous: continue
            previous=t
            if t+1e-6<target: continue
            target=(int((t+1e-6)*c.sample_hz)+1)/c.sample_hz
            thumbnail=cv2.resize(f,(32,18),interpolation=cv2.INTER_AREA)
            if last_thumb is None or not np.array_equal(thumbnail,last_thumb):
                unchanged_since=t
            last_thumb=thumbnail
            black=np.percentile(thumbnail,99)<=12
            stuck=unchanged_since is not None and t-unchanged_since>=1.5
            if black or stuck:
                state=e.step(t,health="unusable_picture")
            else:
                p=time.perf_counter()
                try:
                    d=m.infer(f,(c.person_score,c.phone_score))
                    m1=time.perf_counter()
                    full.append((m1-p)*1000)
                    people=seated_candidates(d,c)
                    if crop_enabled and len(people)==1:
                        h,w=f.shape[:2]
                        x,y,X,Y=people[0].box
                        dx,dy=(X-x)*.15,(Y-y)*.12
                        rect=(max(0,int((x-dx)*w)),max(0,int((y-dy)*h)),
                              min(w,int((X+dx)*w)+1),min(h,int((Y+dy)*h)+1))
                        q=time.perf_counter()
                        d.extend(a for a in m.infer(f,(c.person_score,c.phone_score),rect) if a.kind=="cell phone")
                        crop_ms.append((time.perf_counter()-q)*1000)
                    elapsed.append((time.perf_counter()-p)*1000)
                except (RuntimeError, ValueError, cv2.error):
                    bad+=1
                    state=e.step(t,health="inference_failed")
                    if bad>=3: raise RuntimeError("three inference failures: review model, provider and input")
                else:
                    state=e.step(t,d)
            counts[state]=counts.get(state,0)+1
    finally:
        cap.release()
    if not counts: raise ValueError("no decodable frame")
    if not elapsed: raise ValueError("no usable frames completed inference")
    wall=time.perf_counter()-t0
    timing=lambda x: {"p50_ms":percentile(x,.5),"p95_ms":percentile(x,.95),"n":len(x)}
    with weights.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    return {"frames":counts,"events":e.events,"settings":asdict(c),"provider":m.provider,
            "model_sha256":digest,"mode":"local_recording","crop_enabled":crop_enabled,
            "performance":{"full":timing(full),"crop":timing(crop_ms),"sample_processing":timing(elapsed),
                           "wall_seconds":round(wall,3),"processed_video_s":round(previous+1/fps,3),
                           "decode_frame_count":i,"expected_frame_count":expected if np.isfinite(expected) else None,
                           "decode_ended_early_hint":bool(np.isfinite(expected) and expected>i+1),
                           "inference_failures":bad}}

def write_report(out,r):
    out.mkdir(parents=True,exist_ok=True)
    def atom(path,s):
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(s,encoding="utf-8")
        os.replace(tmp,path)
    atom(out/"result.json",json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    names={"station_empty_candidate":"岗位区域疑似无人","possible_handheld_phone":"疑似手持手机"}
    rows="".join(f"<tr><td>{html.escape(names[z['kind']])}</td><td>{z['start_s']:.2f}s</td><td>{z['alert_s']:.2f}s</td><td>待人工复核</td></tr>" for z in r['events'])
    frames=r["frames"]
    perf=r.get("performance",{}).get("sample_processing",{})
    p95=perf.get("p95_ms")
    mode="合成检测记录 · 不衡量模型精度" if r["mode"]=="fixture" else "本地录像 · 候选告警须人工复核"
    source=html.escape(r.get("provider","模拟输入"))
    cards="".join(f"<div><small>{k}</small><strong>{v}</strong></div>" for k,v in [
      ("候选告警",len(r["events"])),("有效采样",sum(v for k,v in frames.items() if k!="unknown")),
      ("不可用采样",frames.get("unknown",0)),("处理耗时 P95","—" if p95 is None else f"{p95:.1f} ms")])
    atom(out/"index.html",f"""<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1"><title>值守事件复核</title>
<style>body{{font:16px system-ui;background:#eff4f7;color:#102d3c;margin:0}}main{{max-width:1000px;margin:auto;padding:36px 22px}}header{{background:#173e51;color:white;padding:26px;border-radius:14px}}h1{{margin:6px 0 10px}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}}section div,article{{background:white;border-radius:12px;padding:18px}}strong{{display:block;margin-top:9px;font-size:26px}}table{{width:100%;border-collapse:collapse;text-align:left}}th,td{{padding:12px 8px;border-bottom:1px solid #e2eaec}}small,p{{color:inherit}}a{{color:#125678}}</style>
<main><header><small>试点 · {source}</small><h1>值守事件复核</h1>{mode}</header><section>{cards}</section>
<article><h2>候选事件</h2><table><thead><tr><th>事件</th><th>候选起点</th><th>确认时刻</th><th>状态</th></tr></thead><tbody>{rows or '<tr><td colspan=4>无候选事件</td></tr>'}</tbody></table>
<p>时间均为录像或样例内相对时间。报告仅存元数据，复核请在授权环境查阅原录像。</p><a href="result.json">查看结果 JSON</a></article></main></html>""")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config",type=Path); a.add_argument("--out",type=Path,required=True)
    sub=a.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("replay"); p.add_argument("jsonl",type=Path)
    p=sub.add_parser("scan"); p.add_argument("video",type=Path); p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu"); p.add_argument("--no-crop",action="store_true")
    opts=a.parse_args()
    if opts.out.exists() and (not opts.out.is_dir() or any(opts.out.iterdir())):
        a.error('--out must be a new or empty directory')
    c=Config(**json.loads(opts.config.read_text(encoding="utf-8-sig"))) if opts.config else Config()
    if opts.cmd=="replay":
        with opts.jsonl.open(encoding="utf-8-sig") as f:
            r=replay((json.loads(l) for l in f if l.strip()),c)
        r["mode"]="fixture"
    else:
        r=scan(opts.video,opts.weights,opts.device,c,not opts.no_crop)
    write_report(opts.out,r)
    print(json.dumps({"mode":r["mode"],"events":len(r["events"]),"report":str(opts.out/"index.html")},ensure_ascii=True))

if __name__=="__main__":
    try: main()
    except (OSError,RuntimeError,ValueError,ImportError) as e:
        print(f"{type(e).__name__}: {e}",file=sys.stderr)
        raise SystemExit(1)
