"""Local inference and candidate events for a human reviewer."""
from pathlib import Path
import os
import time
import cv2
import numpy as np


def identify(vector, roster, threshold=.55, margin=.07):
    if not roster:
        return None
    scores = sorted(((float(vector @ ref), key) for key, ref in roster.items()), reverse=True)
    if scores[0][0] < threshold or (len(scores)>1 and scores[0][0]-scores[1][0]<margin):
        return None
    return scores[0][1]


def eye_offset(frame, points):
    left,right = points[:2]
    width = max(1,int(np.linalg.norm(left-right)*.25))
    if width<7:
        return None
    values=[]
    for x,y in np.int32([left,right]):
        if x<width or y<width or x+width>=frame.shape[1] or y+width>=frame.shape[0]:
            return None
        patch=frame[y-width//2:y+width//2,x-width:x+width]
        gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
        if gray.std()<8:
            return None
        _,cols=np.where(gray<=np.percentile(gray,14))
        values.append(float(cols.mean()-width+.5)/width)
    return float(np.mean(values))


class Gate:
    def __init__(self):
        self.start={}
        self.last={}
        self.previous=None

    def step(self,signals,now):
        if self.previous is not None and now-self.previous>3:
            self.start.clear()
        self.previous=now
        self.start={s:self.start.get(s,now) for s in signals}
        ready=[]
        for s,begin in self.start.items():
            if now-begin>=1.4 and now-self.last.get(s,-100)>=12:
                ready.append(s)
                self.last[s]=now
        return ready


def contains(box, point):
    x,y=point
    return box[0]<=x<=box[2] and box[1]<=y<=box[3]


class Vision:
    def __init__(self,root):
        root=Path(root).resolve()
        folder=root/'models'/'buffalo_l'
        for name in ['det_10g.onnx','w600k_r50.onnx','1k3d68.onnx']:
            if not (folder/name).is_file():
                raise FileNotFoundError(folder/name)
        weights=root/'yolov8n.pt'
        if not weights.is_file():
            raise FileNotFoundError(weights)
        os.environ['YOLO_OFFLINE']='true'
        os.environ['YOLO_AUTOINSTALL']='false'
        from insightface.app import FaceAnalysis
        from ultralytics import YOLO
        self.faces=FaceAnalysis(name='buffalo_l',root=str(root),
            allowed_modules=['detection','recognition','landmark_3d_68'],providers=['CPUExecutionProvider'])
        self.faces.prepare(ctx_id=-1,det_size=(640,640))
        self.objects=YOLO(str(weights),task='detect')
        self.reset()

    def reset(self):
        self.gate=Gate()
        self.positions={}

    def enroll(self,frame):
        if frame is None:
            raise ValueError('Invalid photo')
        faces=self.faces.get(frame)
        if len(faces)!=1:
            raise ValueError('Use a photo of exactly one face')
        return faces[0].normed_embedding.astype('<f4').tobytes()

    def scan(self,frame,roster):
        now=time.monotonic()
        result=self.objects.predict(frame,classes=[0,67],conf=.48,verbose=False,device='cpu')[0]
        people,phones=[],[]
        for b in result.boxes:
            box=b.xyxy[0].cpu().numpy()
            if int(b.cls.item())==0:
                people.append(box)
            else:
                phones.append((box[:2]+box[2:])/2)
        signals=set()
        present={}
        positions={}
        for face in self.faces.get(frame):
            sid=identify(face.normed_embedding,roster)
            if sid is None or sid in present:
                continue
            x,y,x2,y2=face.bbox
            center=np.array([(x+x2)/2,(y+y2)/2])
            scale=max(1,x2-x)
            bodies=[b for b in people if contains(b,center)]
            body=None
            if len(bodies)==1:
                b=bodies[0]
                body=(b[:2]+b[2:])/2
                if any(contains(b,p) and sum(contains(q,p) for q in people)==1 for p in phones):
                    signals.add((sid,'Possible phone nearby'))
            pitch,yaw,roll=face.pose
            gaze=eye_offset(frame,face.kps)
            if abs(yaw)>27 or (gaze is not None and abs(gaze)>.35):
                signals.add((sid,'Looking away'))
            if abs(roll)>24 or abs(pitch)>32:
                signals.add((sid,'Head tilt'))
            if sid in self.positions:
                prev,old_body,old_time=self.positions[sid]
                if now-old_time<2 and (np.linalg.norm(center-prev)>.19*scale or
                        (body is not None and old_body is not None and np.linalg.norm(body-old_body)>.24*scale)):
                    signals.add((sid,'Rapid head or body motion'))
            positions[sid]=(center,body,now)
            present[sid]=(center,scale,yaw)
        for sid,(center,size,yaw) in present.items():
            if any(other!=sid and abs(yaw)>20 and abs(angle)>20 and angle*yaw<0
                   and np.linalg.norm(center-p)<3.6*max(size,width)
                   for other,(p,width,angle) in present.items()):
                signals.add((sid,'Possible interaction'))
            cv2.putText(frame,sid,tuple(np.int32(center)),cv2.FONT_HERSHEY_SIMPLEX,.6,(40,220,180),2)
        self.positions=positions
        for b in phones:
            cv2.circle(frame,tuple(np.int32(b)),15,(0,160,255),2)
        return set(present),self.gate.step(signals,now)
