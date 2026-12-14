import numpy as np, subprocess, sys, math
from PIL import Image, ImageFilter
S=sys.argv[1]; OUT=sys.argv[2]
FPS=24; W,H=1080,1920; w,h=720,1280; K=W/w; NF=410; D=12

def load(name):
    raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/interp/{name}.mp4','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
SRC={n:load(n) for n in ['n1a','n1b','n2','n3']}

def ss(p): p=min(max(p,0),1); return p*p*(3-2*p)
# ---- speed maps: src time (s, relative to the interp file) for output frame offset k
def const(t0,sp): return lambda k: t0+k/FPS*sp
def ramp(t0,sp1,t_sw,sp2,rf=12):
    k_sw=(t_sw-t0)/sp1*FPS
    def f(k):
        if k<=k_sw: return t0+k/FPS*sp1
        # smooth speed ramp sp1->sp2 over rf frames, integrated
        d=k-k_sw; acc=0.0; step=0.25; x=0.0
        while x<d:
            dx=min(step,d-x); acc+=(sp1+(sp2-sp1)*ss((x+dx/2)/rf))*dx/FPS; x+=dx
        return t_sw+acc
    return f

SH=[ # a,b inclusive output frames; src file; time map; zoom from/to; centre
 dict(a=0,  b=69, src='n1a',tm=const(0.00,0.65),z=(1.00,1.06),c=(.50,.50)),  # leaning on the car, sunglasses
 dict(a=58, b=129,src='n2', tm=const(3.10,0.75),z=(1.05,1.00),c=(.50,.50)),  # gloves + double-breasted detail
 dict(a=118,b=197,src='n3', tm=const(2.00,0.75),z=(1.00,1.05),c=(.50,.55)),  # sitting on the hood
 dict(a=186,b=236,src='n1b',tm=const(1.90,0.70),z=(1.06,1.00),c=(.50,.40)),  # face, sunglasses, smile
 dict(a=225,b=294,src='n1a',tm=const(3.30,0.55),z=(1.00,1.05),c=(.50,.50)),  # turn: profile -> look back -> face camera
 dict(a=283,b=359,src='n2', tm=const(7.20,0.75),z=(1.04,1.00),c=(.50,.50)),  # skirt + boots
 dict(a=348,b=409,src='n3', tm=const(8.62,0.50),z=(1.00,1.05),c=(.50,.50)),  # final pose, hands on hips (after the glitchy spin)
]

# ---- cinematic grade
def grade(fr):
    x=fr.astype(np.float32)/255
    s=x-0.035*np.sin(2*np.pi*x); y=0.04+0.925*s
    l=y.mean(2); ws=(1-l)**2; wh=l**2
    y[...,0]+=0.022*wh-0.012*ws; y[...,1]+=0.004*ws-0.002*wh; y[...,2]+=-0.028*wh+0.022*ws
    r,g,b=y[...,0],y[...,1],y[...,2]
    red=np.clip((r-np.maximum(g,b))/0.22,0,1)[...,None]
    sat=0.88+0.18*red
    l=(0.2126*r+0.7152*g+0.0722*b)[...,None]
    y=l+(y-l)*sat
    return np.clip(y*255,0,255).astype(np.uint8)

yy,xx=np.mgrid[0:H,0:W]
rr=np.sqrt(((xx-W/2)/(W/2))**2*0.8+((yy-H/2)/(H/2))**2)
VIG=(1-0.27*np.clip((rr-0.5)/0.9,0,1)**1.5).astype(np.float32)[...,None]
TINT=np.array([1.0,0.82,0.62],np.float32)

def shot_frame(s,f):
    v=SRC[s['src']]; n=len(v); k=f-s['a']
    x=min(max(s['tm'](k),0)*48,n-1); i=int(x); fr=x-i
    img=v[i] if (fr<1e-3 or i+1>=n) else (v[i]*(1-fr)+v[i+1]*fr+0.5).astype(np.uint8)
    p=k/max(1,s['b']-s['a']); z=s['z'][0]+(s['z'][1]-s['z'][0])*p
    if f>s['b']-D: z*=1+0.025*ss((f-(s['b']-D))/D)
    if f<s['a']+D and s['a']>0: z*=1+0.025*(1-ss(k/D))
    cx,cy=s['c']; hw=w/(2*z); hh=h/(2*z)
    sx=min(max(cx*w,hw),w-hw); sy=min(max(cy*h,hh),h-hh); a=1/(K*z)
    im=Image.fromarray(grade(img)).transform((W,H),Image.AFFINE,(a,0,sx-W/2*a,0,a,sy-H/2*a),resample=Image.BICUBIC)
    return np.asarray(im.filter(ImageFilter.UnsharpMask(radius=1.4,percent=40,threshold=2))).astype(np.float32)

def bloom(arr):
    small=Image.fromarray(np.clip(arr,0,255).astype(np.uint8)).resize((W//4,H//4),Image.BILINEAR)
    sa=np.asarray(small).astype(np.float32)/255; l=sa.mean(2,keepdims=True)
    m=np.clip((l-0.70)/0.30,0,1)*l
    bl=Image.fromarray((np.repeat(m,3,2)*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14)).resize((W,H),Image.BILINEAR)
    return arr+np.asarray(bl).astype(np.float32)*0.16*TINT

out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
   '-i',f'{S}/work/sound2.wav',
   '-vf','noise=alls=3:allf=t,format=yuv420p',
   '-c:v','libx264','-preset','slow','-crf','18','-maxrate','16M','-bufsize','32M','-profile:v','high','-r',str(FPS),'-g','48',
   '-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart','-shortest',OUT],stdin=subprocess.PIPE)
for f in range(NF):
    act=[s for s in SH if s['a']<=f<=s['b']]
    if len(act)==1: arr=shot_frame(act[0],f)
    else:
        o,i=act; al=ss((f-i['a']+0.5)/(o['b']-i['a']+1))
        arr=shot_frame(o,f)*(1-al)+shot_frame(i,f)*al
    arr=bloom(arr)*VIG
    if f<3: arr*= (f+1)/4
    if f>=NF-18: arr*= max(0,(NF-1-f)/17)**1.3
    out.stdin.write(np.clip(arr,0,255).astype(np.uint8).tobytes())
out.stdin.close(); out.wait(); print('done',OUT)
