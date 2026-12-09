import numpy as np, subprocess, sys, math
from PIL import Image, ImageFilter
S=sys.argv[1]; OUT=sys.argv[2]
FPS=24; W,H=1080,1920; w,h=720,1280; K=W/w; NF=428; D=9   # dissolve length (frames)

def load(name):
    raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/interp/{name}.mp4','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
SRC={n:load(n) for n in ['A48','v1_48','v2_48','C48','E48','D48','F48']}

xs=np.arange(256)/255.0
curve=xs-0.03*np.sin(2*np.pi*xs); curve=0.024+curve*(0.985-0.024)
LUT=(np.stack([np.clip(curve*1.012,0,1),curve,np.clip(curve*0.975+0.006,0,1)],1)*255+0.5).astype(np.uint8)
def grade(fr):
    g=np.empty_like(fr)
    for c in range(3): g[...,c]=LUT[fr[...,c],c]
    f=g.astype(np.float32); l=f.mean(2,keepdims=True)
    return np.clip(l+(f-l)*1.05,0,255).astype(np.uint8)
yy,xx=np.mgrid[0:H,0:W]
r=np.sqrt(((xx-W/2)/(W/2))**2*0.85+((yy-H/2)/(H/2))**2)
VIG=(1-0.22*np.clip((r-0.55)/0.85,0,1)**1.6).astype(np.float32)[...,None]
def ss(p): p=min(max(p,0),1); return p*p*(3-2*p)

# shots: first frame, last frame (inclusive), source, src start (s), speed, zoom from->to, centre x,y
SH=[
 dict(a=0,  b=33, src='A48',  t0=0.00, sp=1.00, z=(1.00,1.07), c=(.50,.50)),  # zipper macro (synced to zip sound)
 dict(a=25, b=76, src='v1_48',t0=0.00, sp=0.80, z=(1.05,1.00), c=(.50,.50)),  # walk to camera - stops before bg morph at 1.75s
 dict(a=68, b=123,src='v2_48',t0=7.20, sp=0.80, z=(1.00,1.03), c=(.50,.45)),  # collar + zip close-up
 dict(a=115,b=170,src='C48',  t0=0.125,sp=0.78, z=(1.04,1.00), c=(.50,.50)),  # full look standing, hand in pocket
 dict(a=162,b=206,src='E48',  t0=0.00, sp=0.75, z=(1.04,1.00), c=(.50,.50)),  # sleeve / cropped hem detail
 dict(a=198,b=276,src='v1_48',t0=7.20, sp=0.85, z=(1.00,1.05), c=(.50,.40)),  # back view -> look over shoulder
 dict(a=268,b=324,src='D48',  t0=0.00, sp=0.875,z=(1.05,1.00), c=(.50,.52)),  # sitting, crossing legs
 dict(a=316,b=371,src='v2_48',t0=3.50, sp=0.85, z=(1.00,1.03), c=(.50,.45)),  # medium, hand in pocket
 dict(a=363,b=427,src='F48',  t0=0.00, sp=0.585,z=(1.00,1.06), c=(.50,.38)),  # portrait, eye contact
]
def shot_frame(s,f):
    v=SRC[s['src']]; n=len(v)
    t=s['t0']+(f-s['a'])/FPS*s['sp']; x=min(t*48,n-1); i=int(x); fr=x-i
    if fr<1e-3 or i+1>=n: img=v[i]
    else: img=(v[i]*(1-fr)+v[i+1]*fr+0.5).astype(np.uint8)
    p=(f-s['a'])/max(1,s['b']-s['a'])
    z=s['z'][0]+(s['z'][1]-s['z'][0])*p
    # soft zoom drift in/out of dissolves
    if f>s['b']-D: z*=1+0.02*ss((f-(s['b']-D))/D)
    if f<s['a']+D and s['a']>0: z*=1+0.02*(1-ss((f-s['a'])/D))
    cx,cy=s['c']; hw=w/(2*z); hh=h/(2*z)
    sx=min(max(cx*w,hw),w-hw); sy=min(max(cy*h,hh),h-hh); a=1/(K*z)
    im=Image.fromarray(grade(img)).transform((W,H),Image.AFFINE,(a,0,sx-W/2*a,0,a,sy-H/2*a),resample=Image.BICUBIC)
    return np.asarray(im.filter(ImageFilter.UnsharpMask(radius=1.6,percent=50,threshold=2))).astype(np.float32)

out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
   '-f','f32le','-ar','48000','-ac','2','-i',f'{S}/work/music2.f32',
   '-vf','noise=alls=2:allf=t,format=yuv420p','-af','volume=2dB,alimiter=limit=0.86:level=false',
   '-c:v','libx264','-preset','slow','-crf','18','-maxrate','16M','-bufsize','32M','-profile:v','high','-r',str(FPS),'-g','48',
   '-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart','-shortest',OUT],stdin=subprocess.PIPE)
for f in range(NF):
    act=[s for s in SH if s['a']<=f<=s['b']]
    if len(act)==1: arr=shot_frame(act[0],f)
    else:
        o,i=act; al=ss((f-i['a']+0.5)/(o['b']-i['a']+1))
        arr=shot_frame(o,f)*(1-al)+shot_frame(i,f)*al
    arr=arr*VIG
    if f>=NF-10: arr*= (NF-1-f)/10*0.85+0.15 if f<NF-1 else 0.12
    out.stdin.write(np.clip(arr,0,255).astype(np.uint8).tobytes())
out.stdin.close(); out.wait(); print('done',OUT)
