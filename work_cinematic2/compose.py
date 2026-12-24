import numpy as np, subprocess, sys
from PIL import Image, ImageFilter
S=sys.argv[1]; OUT=sys.argv[2]; ONLY=[int(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else None
FPS=24; W,H=1080,1920; w,h=720,1280; K=W/w; NF=361; D=12

# 48fps interpolated segments and the source time (s) each one starts at
SEG={'m3a':50/24,'m3b':146/24,'m4a':0.0,'m4b':6.5,'m1a':36/24,'m2a':40/24}
def load(name):
    raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/interp/{name}.mp4','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
SRC={n:load(n) for n in SEG}

def ss(p): p=min(max(p,0),1); return p*p*(3-2*p)
def const(t0,sp): return lambda k: t0+k/FPS*sp
def ramp(t0,sp1,t_sw,sp2,rf=18,tmax=1e9):
    k_sw=(t_sw-t0)/sp1*FPS
    def f(k):
        if k<=k_sw: return t0+k/FPS*sp1
        d=k-k_sw; acc=0.0; step=0.25; x=0.0
        while x<d:
            dx=min(step,d-x); acc+=(sp1+(sp2-sp1)*ss((x+dx/2)/rf))*dx/FPS; x+=dx
        return min(t_sw+acc,tmax)
    return f

# a,b inclusive output frames; time maps use absolute source seconds
SH=[
 dict(a=0,  b=74, src='m3a',tm=const(2.30,0.70),z=(1.00,1.06),c=(.50,.50)),  # walking under the arcade, hand through hair
 dict(a=63, b=126,src='m4a',tm=const(0.30,0.65),z=(1.06,1.00),c=(.50,.50)),  # close-up: hand on the funnel collar
 dict(a=115,b=180,src='m1a',tm=const(1.75,0.62),z=(1.00,1.06),c=(.50,.42)),  # sunglasses off (ends before the glasses glitch at 3.54s)
 dict(a=169,b=238,src='m2a',tm=const(1.90,0.80),z=(1.05,1.00),c=(.50,.55)),  # belt tie detail
 dict(a=227,b=296,src='m4b',tm=const(6.70,0.65),z=(1.00,1.05),c=(.50,.45)),  # close-up laugh
 dict(a=285,b=360,src='m3b',tm=ramp(6.25,0.55,7.20,0.20,tmax=7.62),z=(1.04,1.00),c=(.50,.50)),  # turn, look over the shoulder (ends before the body flip at 7.75s)
]

def grade(fr):
    x=fr.astype(np.float32)/255
    s=x-0.035*np.sin(2*np.pi*x); y=0.035+0.93*s
    l=y.mean(2); ws=(1-l)**2; wh=l**2
    y[...,0]+=0.016*wh-0.010*ws; y[...,1]+=0.004*ws; y[...,2]+=-0.022*wh+0.024*ws
    r,g,b=y[...,0],y[...,1],y[...,2]
    yel=np.clip((np.minimum(r,g)-b)/0.30,0,1)
    y[...,1]-=0.018*yel                     # push the arcade yellow toward amber
    sat=(0.90-0.10*yel)[...,None]
    l=(0.2126*r+0.7152*g+0.0722*b)[...,None]
    y=l+(y-l)*sat
    return np.clip(y*255,0,255).astype(np.uint8)

yy,xx=np.mgrid[0:H,0:W]
rr=np.sqrt(((xx-W/2)/(W/2))**2*0.8+((yy-H/2)/(H/2))**2)
VIG=(1-0.27*np.clip((rr-0.5)/0.9,0,1)**1.5).astype(np.float32)[...,None]
TINT=np.array([1.0,0.84,0.66],np.float32)

def shot_frame(s,f):
    v=SRC[s['src']]; n=len(v); k=f-s['a']
    x=min(max(s['tm'](k)-SEG[s['src']],0)*48,n-1); i=int(x); fr=x-i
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
    return arr+np.asarray(bl).astype(np.float32)*0.14*TINT

def frame(f):
    act=[s for s in SH if s['a']<=f<=s['b']]
    if len(act)==1: arr=shot_frame(act[0],f)
    else:
        o,i=act; al=ss((f-i['a']+0.5)/(o['b']-i['a']+1))
        arr=shot_frame(o,f)*(1-al)+shot_frame(i,f)*al
    arr=bloom(arr)*VIG
    if f<3: arr*=(f+1)/4
    if f>=NF-18: arr*=max(0,(NF-1-f)/17)**1.3
    return np.clip(arr,0,255).astype(np.uint8)

if ONLY:
    for f in ONLY: Image.fromarray(frame(f)).save(f'{OUT}_{f:03d}.jpg',quality=90)
    sys.exit()
out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
   '-i',f'{S}/work/sound.wav','-vf','noise=alls=3:allf=t,format=yuv420p',
   '-c:v','libx264','-preset','slow','-crf','18','-maxrate','16M','-bufsize','32M','-profile:v','high','-r',str(FPS),'-g','48',
   '-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart','-shortest',OUT],stdin=subprocess.PIPE)
for f in range(NF): out.stdin.write(frame(f).tobytes())
out.stdin.close(); out.wait(); print('done',OUT)
