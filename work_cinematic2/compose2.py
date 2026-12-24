# v2: hook of outfit details -> drop into the full look -> one outfit detail per cut, 120 BPM grid (12 frames = 1 beat)
import numpy as np, subprocess, sys
from PIL import Image, ImageFilter
S=sys.argv[1]; OUT=sys.argv[2]; ONLY=[int(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else None
FPS=24; W,H=1080,1920; w,h=720,1280; K=W/w
def load(name):
    raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/interp/{name}.mp4','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
def ss(p): p=min(max(p,0),1); return p*p*(3-2*p)
def eo(p): p=min(max(p,0),1); return 1-(1-p)**3            # ease-out

def tmap(n,t0,sp0,sp1,k0=0,k1=1):
    """source time per output frame: speed goes sp0 -> sp1 between fractions k0..k1 of the shot"""
    t=[t0]
    for k in range(n-1):
        p=((k+.5)/n-k0)/max(1e-6,k1-k0); t.append(t[-1]+(sp0+(sp1-sp0)*ss(p))/FPS)
    return t

# n frames, source, time map args, zoom from/to, centre from/to, punch-in amount, transition in ('cut','flash','blur')
C=[]
def shot(n,src,t,z,c,c2=None,punch=0.05,tr='cut'):
    a=C[-1]['b']+1 if C else 0
    C.append(dict(a=a,b=a+n-1,n=n,src=src,t=tmap(n,*t),z=z,c=c,c2=c2 or c,punch=punch,tr=tr))
# --- HOOK (3s)
shot(24,'f4',(0.02,1.9,0.75,.1,.7),(1.32,1.02),(.62,.52),(.50,.45),0)            # hand grabs the collar, eyes meet the camera
shot(12,'f2',(2.62,1.3,1.1),(1.42,1.50),(.55,.66))                                # belt pull
shot(12,'f4',(5.05,1.1,1.0),(1.50,1.60),(.72,.68))                                # collar button and wool texture
shot(12,'f2',(0.60,1.0,1.0),(1.50,1.58),(.30,.88))                                # bag
shot(12,'f1',(1.95,1.15,1.1),(1.50,1.60),(.50,.30))                               # sunglasses coming down
# --- DROP: the full look
shot(36,'f3',(0.62,2.3,0.55,.05,.45),(1.00,1.05),(.50,.50),None,.16,'flash')      # full look walking (bag stays in the same hand)
shot(24,'f4',(1.40,0.75,0.75),(1.00,1.06),(.50,.45))                              # collar + button, close
shot(36,'f1',(2.32,0.95,0.52,.1,.6),(1.12,1.20),(.50,.40),None,.05)                # sunglasses off
shot(24,'f2',(3.80,0.78,0.78),(1.50,1.58),(.68,.62))                              # belt knot, framed so the bag never slides through the shot
shot(36,'f3',(3.56,1.0,0.55,.1,.7),(1.40,1.48),(.50,.41),None,.12,'blur')         # full look, hand through hair
shot(24,'f2',(0.95,0.80,0.80),(1.04,1.12),(.45,.60))                              # coat + bag
shot(24,'f4',(4.25,0.85,0.75),(1.00,1.06),(.50,.45))                              # smile, coat fabric
shot(36,'f3',(4.95,0.80,0.75),(1.46,1.54),(.50,.42),None,.05)                     # the coat in motion, framed head to hem (no boots)
shot(24,'f4',(6.90,0.85,0.75),(1.05,1.00),(.50,.45))                              # laugh
shot(66,'f3',(6.22,0.90,0.18,.10,.70),(1.42,1.32),(.48,.44),None,.12,'blur')      # side + back of the coat, over the shoulder
NF=C[-1]['b']+1
LIM={'f1':3.46,'f2':4.60,'f3':7.62,'f4':9.9}
if __name__=='__main__' and OUT=='plan':
    for s in C: print(s['a'],s['b'],s['src'],round(s['t'][0],2),round(s['t'][-1],2),'OVER' if s['t'][-1]>LIM[s['src']] else '')
    print('NF',NF,NF/FPS); sys.exit()
SRC={n:load(n) for n in LIM}

def grade(fr):
    x=fr.astype(np.float32)/255
    s=x-0.058*np.sin(2*np.pi*x); y=0.018+0.962*s
    l=y.mean(2); ws=(1-l)**2; wh=l**2
    y[...,0]+=0.022*wh-0.016*ws; y[...,1]+=0.004*ws; y[...,2]+=-0.024*wh+0.026*ws
    r,g,b=y[...,0],y[...,1],y[...,2]
    yel=np.clip((np.minimum(r,g)-b)/0.30,0,1)
    y[...,1]-=0.020*yel
    sat=(1.00-0.12*yel)[...,None]
    l=(0.2126*r+0.7152*g+0.0722*b)[...,None]
    return np.clip((l+(y-l)*sat)*255,0,255).astype(np.uint8)
yy,xx=np.mgrid[0:H,0:W]
rr=np.sqrt(((xx-W/2)/(W/2))**2*0.8+((yy-H/2)/(H/2))**2)
VIG=(1-0.30*np.clip((rr-0.5)/0.9,0,1)**1.5).astype(np.float32)[...,None]
TINT=np.array([1.0,0.84,0.66],np.float32)
LEAK=(np.exp(-(((xx-W*0.85)/(W*0.9))**2+((yy-H*0.25)/(H*0.55))**2))[...,None]*np.array([255,176,96],np.float32)).astype(np.float32)

def view(img,z,cx,cy):
    hw=w/(2*z); hh=h/(2*z)
    sx=min(max(cx*w,hw),w-hw); sy=min(max(cy*h,hh),h-hh); a=1/(K*z)
    return img.transform((W,H),Image.AFFINE,(a,0,sx-W/2*a,0,a,sy-H/2*a),resample=Image.BICUBIC)
def frame(f):
    i=next(j for j,s in enumerate(C) if s['a']<=f<=s['b']); s=C[i]; k=f-s['a']; p=k/(s['n']-1)
    v=SRC[s['src']]; n=len(v); x=min(max(min(s['t'][k],LIM[s['src']]),0)*48,n-1); j=int(x); fr=x-j
    img=v[j] if (fr<1e-3 or j+1>=n) else (v[j]*(1-fr)+v[j+1]*fr+0.5).astype(np.uint8)
    img=Image.fromarray(grade(img))
    pz=eo(p) if i==0 else p
    z=(s['z'][0]+(s['z'][1]-s['z'][0])*pz)*(1+s['punch']*(1-eo(k/9)))
    cx=s['c'][0]+(s['c2'][0]-s['c'][0])*pz; cy=s['c'][1]+(s['c2'][1]-s['c'][1])*pz
    # zoom blur around the energetic transitions only
    nxt=C[i+1]['tr'] if i+1<len(C) else 'cut'; blur=0
    if s['tr']!='cut' and k<5: blur=0.10*(1-k/5)
    if nxt!='cut' and s['b']-f<4: q=1-(s['b']-f)/4; blur=max(blur,0.10*q); z*=1+0.10*q*q
    if blur>0.005:
        arr=np.mean([np.asarray(view(img,z*(1+blur*m/8),cx,cy)).astype(np.float32) for m in range(9)],0)
    else:
        arr=np.asarray(view(img,z,cx,cy).filter(ImageFilter.UnsharpMask(radius=1.6,percent=int(45+60*max(0,z-1.1)),threshold=2))).astype(np.float32)
    sm=np.asarray(Image.fromarray(np.clip(arr,0,255).astype(np.uint8)).resize((W//4,H//4),Image.BILINEAR)).astype(np.float32)/255
    l=sm.mean(2,keepdims=True); m=np.clip((l-0.68)/0.32,0,1)*l
    bl=Image.fromarray((np.repeat(m,3,2)*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14)).resize((W,H),Image.BILINEAR)
    arr=(arr+np.asarray(bl).astype(np.float32)*0.16*TINT)*VIG
    if s['tr']=='flash' and k<11: arr+=(LEAK*0.60+30)*(1-k/11)**2
    if f>=NF-16: arr*=max(0,(NF-1-f)/15)**1.3
    return np.clip(arr,0,255).astype(np.uint8)
if ONLY:
    for f in ONLY: Image.fromarray(frame(f)).save(f'{OUT}_{f:03d}.jpg',quality=88)
    sys.exit()
out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
   '-i',f'{S}/work/sound2.wav','-vf','noise=alls=3:allf=t,format=yuv420p',
   '-c:v','libx264','-preset','slow','-crf','18','-maxrate','16M','-bufsize','32M','-profile:v','high','-r',str(FPS),'-g','48',
   '-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart','-shortest',OUT],stdin=subprocess.PIPE)
for f in range(NF): out.stdin.write(frame(f).tobytes())
out.stdin.close(); out.wait(); print('done',OUT,NF)
