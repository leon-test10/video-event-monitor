import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from engine import Config, Detection, Engine
import numpy as np
from model import decode

root=Path(__file__).resolve().parent.parent
P=Detection("person",(.28,.27,.68,.88),.92)
P2=Detection("person",(.67,.48,.80,.92),.90)
OUT=Detection("person",(.00,.26,.12,.86),.9)
F=Detection("cell phone",(.45,.55,.50,.64),.91)
DESK=Detection("cell phone",(.77,.72,.82,.79),.91)
EAR=Detection("cell phone",(.45,.28,.50,.36),.91)
S=Detection("cell phone",F.box,.19)

class Rules(unittest.TestCase):
    def run_steps(self,frames):
        e=Engine(Config(absence_s=2,phone_s=2))
        for i,frame in enumerate(frames):
            if frame is None: e.step(i/4,health="unusable")
            else: e.step(i/4,frame)
        return e.events

    def test_phone(self):
        e=self.run_steps([[P,F]]*17)
        self.assertEqual(e,[dict(kind="possible_handheld_phone",start_s=0,alert_s=2,state="pending_review")])

    def test_absence(self):
        self.assertEqual(self.run_steps([[OUT]]*9)[0]["kind"],"station_empty_candidate")

    def test_reset_on_return(self):
        self.assertEqual(self.run_steps([[]]*8+[[P]]+[[]]*8),[])

    def test_outage_not_absence(self):
        self.assertEqual(self.run_steps([[]]*6+[None]*20+[[]]*7),[])

    def test_long_gap_resets(self):
        e=Engine(Config(absence_s=2,phone_s=2))
        e.step(0,[]); e.step(10,[]); e.step(10.25,[])
        self.assertEqual(e.events,[])

    def test_gap_does_not_count_as_phone(self):
        e=Engine(Config(absence_s=2,phone_s=2))
        e.step(0,[P,F]); e.step(10,[P,F]); e.step(10.25,[P,F])
        self.assertEqual(e.events,[])

    def test_no_desk_phone_or_ear_call(self):
        for d in (DESK,EAR,S):
            self.assertEqual(self.run_steps([[P,d]]*15),[])

    def test_ambiguous_two_people(self):
        self.assertEqual(self.run_steps([[P,P2,F]]*15),[])

    def test_isolated_phone_frames(self):
        self.assertEqual(self.run_steps([[P,F] if i%4==0 else [P] for i in range(24)]),[])

    def test_short_detector_dropout_not_reset(self):
        self.assertEqual(len(self.run_steps([[P,F]]*6+[[P]]+[[P,F]]*8)),1)

    def test_timestamps_and_config(self):
        with self.assertRaises(ValueError): Config(roi=(0,0,1,2))
        with self.assertRaises(ValueError): Config(sample_hz=100)
        e=Engine(); e.step(1)
        with self.assertRaises(ValueError): e.step(1)

class Adapter(unittest.TestCase):
    def test_decode_person_phone_transform_and_nms(self):
        raw=np.zeros((1,3549,85),np.float32)
        for idx in (0,1):
            raw[0,idx,:5]=[24-idx,24,2.3,2.3,.9]
            raw[0,idx,5]=.8
        raw[0,2,:5]=[24-2,25,.8,1.4,.9];raw[0,2,72]=.9
        objs=decode(raw,1,416,416,(100,100),(616,616))
        self.assertEqual(sorted(d.kind for d in objs),["cell phone","person"])
        self.assertAlmostEqual(sum(objs[0].box[::2])/2,292/616)

    def test_model_shape_fail_closed(self):
        with self.assertRaises(ValueError):decode(np.zeros((1,6,85)),1,416,416)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,"app.py","--out",tmp,"replay","examples/detections.jsonl"],cwd=root,check=True,capture_output=True)
            r=json.loads((Path(tmp)/"result.json").read_text(encoding="utf-8"))
            labels=[e["kind"] for e in r["events"]]
            self.assertEqual(labels,["possible_handheld_phone","station_empty_candidate"])
            self.assertIn("不可用采样",(Path(tmp)/"index.html").read_text(encoding="utf-8"))

if __name__=="__main__":
    unittest.main()
