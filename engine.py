"""Local-only, anonymous event logic. Times are media seconds, not wall time."""
from dataclasses import dataclass, asdict
import math

@dataclass(frozen=True)
class Config:
    roi: tuple = (0.15, 0.15, 0.86, 0.93)
    absence_s: float = 30
    phone_s: float = 5
    min_hit_ratio: float = .70
    max_gap_s: float = 1.1
    phone_drop_s: float = .75
    sample_hz: float = 4
    person_score: float = .35
    phone_score: float = .33

    def __post_init__(self):
        x,y,X,Y = self.roi
        if not (0 <= x < X <= 1 and 0 <= y < Y <= 1):
            raise ValueError("roi must be normalized x1,y1,x2,y2")
        vals = (self.absence_s,self.phone_s,self.max_gap_s,self.phone_drop_s,self.sample_hz)
        if not all(math.isfinite(v) and v > 0 for v in vals):
            raise ValueError("time and frequency settings must be finite and positive")
        if not 1 <= self.sample_hz <= 10 or self.max_gap_s <= 1/self.sample_hz:
            raise ValueError("check sample rate and gap")
        if not all(0 < v <= 1 for v in (self.min_hit_ratio,self.person_score,self.phone_score)):
            raise ValueError("confidence and ratios must be in (0,1]")

@dataclass(frozen=True)
class Detection:
    kind: str
    box: tuple
    score: float

def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])

def iou(a,b):
    i=intersection(a,b)
    return i / max(1e-9,area(a)+area(b)-i)

def seated_candidates(d,c):
    # Body overlap works for seated and partly occluded people; retain only the configured station.
    return [e for e in d if e.kind=='person' and e.score>=c.person_score
            and area(e.box)>0 and intersection(e.box,c.roi)/area(e.box)>=.5]

def associated(p,f):
    # Cheap spatial prefilter only. A phone on a desk inside this zone can still fool it.
    x,y,X,Y=p; w=X-x; h=Y-y
    a,b,A,B=f; u=(a+A)*.5; v=(b+B)*.5
    return (x-.04*w <= u <= X+.04*w and y+.23*h <= v <= y+.73*h
            and 0 < area(f) <= .12*area(p) and intersection(p,f)>=.55*area(f))

class Engine:
    def __init__(self,c=Config()):
        self.c=c
        self.last=None
        self.events=[]
        self.reset()

    def reset(self):
        self.empty_start=None
        self.empty_sent=False
        self.p_start=None
        self.p_last=None
        self.p_hit=0.
        self.p_sent=False
        self.actor=None
        self.prior_hit=False

    def emit(self,kind,start,t):
        self.events.append({"kind":kind,"start_s":round(start,3),"alert_s":round(t,3),
                            "state":"pending_review"})

    def step(self,t,detections=(),health="ok"):
        if not math.isfinite(t) or t<0 or (self.last is not None and t<=self.last):
            raise ValueError("timestamps must be finite and strictly increasing")
        dt=0 if self.last is None else t-self.last
        if dt>self.c.max_gap_s:
            self.reset()
        self.last=t
        if health!="ok":
            self.reset()
            return "unknown"
        c=self.c
        people=seated_candidates(detections,c)
        if not people:
            if self.empty_start is None: self.empty_start=t
            if not self.empty_sent and t-self.empty_start+1e-9>=c.absence_s:
                self.emit("station_empty_candidate",self.empty_start,t)
                self.empty_sent=True
        else:
            self.empty_start=None
            self.empty_sent=False

        # Ambiguous scenes opt out of phone association; another occupant is not identity or authorization.
        p=people[0].box if len(people)==1 else None
        hit=p is not None and any(f.kind=="cell phone" and f.score>=c.phone_score
                                    and associated(p,f.box) for f in detections)
        if (p is None or (self.actor is not None and iou(p,self.actor)<.4)
                or (self.p_last is not None and t-self.p_last>c.phone_drop_s)):
            self.p_start=self.p_last=None
            self.p_hit=0.
            self.p_sent=self.prior_hit=False
        if hit:
            if self.p_start is None:
                self.p_start=t
            if self.prior_hit: self.p_hit+=dt
            self.p_last=t
            length=t-self.p_start
            if not self.p_sent and length+1e-9>=c.phone_s and self.p_hit/length>=c.min_hit_ratio:
                self.emit("possible_handheld_phone",self.p_start,t)
                self.p_sent=True
        self.actor=p
        self.prior_hit=hit
        return "occupied" if people else "empty_candidate"

def replay(rows,c):
    e=Engine(c)
    counts={}
    for r in rows:
        d=[Detection(z['kind'],tuple(z['box']),float(z['score'])) for z in r.get('detections',[])]
        if any(not (0<=a.box[0]<a.box[2]<=1 and 0<=a.box[1]<a.box[3]<=1 and 0<=a.score<=1) for a in d):
            raise ValueError("invalid detection geometry or score")
        s=e.step(float(r['t']),d,r.get('health','ok'))
        counts[s]=counts.get(s,0)+1
    return {"frames":counts,"events":e.events,"settings":asdict(c)}
