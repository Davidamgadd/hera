import numpy as np, subprocess, sys, math
from PIL import Image, ImageFilter
S=sys.argv[1]; WITH_TEXT = sys.argv[2]=='text'; OUT=sys.argv[3]
FPS=24; W,H=1080,1920; w,h=720,1280; K=W/w; NF=334

def load(i):
    raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/src/v{i}.mp4','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
V={i:load(i) for i in (1,2,3)}

# ---- grade LUT (subtle contrast S-curve, lifted blacks, warm highlights)
xs=np.arange(256)/255.0
curve=xs+0.06*np.sin(2*np.pi*xs)*(-0.5)          # gentle S
curve=0.024+curve*(0.985-0.024)
lut=np.stack([np.clip(curve*1.012,0,1),curve,np.clip(curve*0.975+0.006,0,1)],1)
LUT=(lut*255+0.5).astype(np.uint8)
def grade(fr):
    g=np.empty_like(fr)
    for c in range(3): g[...,c]=LUT[fr[...,c],c]
    f=g.astype(np.float32); l=f.mean(2,keepdims=True)
    return np.clip(l+(f-l)*1.05,0,255).astype(np.uint8)

yy,xx=np.mgrid[0:H,0:W]
r=np.sqrt(((xx-W/2)/(W/2))**2*0.85+((yy-H/2)/(H/2))**2)
VIG=(1-0.22*np.clip((r-0.55)/0.85,0,1)**1.6).astype(np.float32)[...,None]

def eo(p): p=min(max(p,0),1); return 1-(1-p)**3
def eob(p):
    p=min(max(p,0),1); c1=1.70158; c3=c1+1; return 1+c3*(p-1)**3+c1*(p-1)**2

# shot list: (start, end, video, src_in_sec, zoom_from, zoom_to, cx, cy, kind)
SH=[
 (0,  32, 3,0.00, 1.04,1.10, .50,.50,'slam'),
 (32, 37, 3,2.45, 1.12,1.00, .50,.40,'quick'),
 (37, 44, 2,5.40, 1.12,1.00, .50,.40,'quick'),
 (44, 49, 3,6.30, 1.12,1.00, .50,.50,'quick'),
 (49, 61, 2,8.00, 1.10,1.00, .50,.45,'quick'),
 (61, 72, 1,9.20, 1.00,1.22, .50,.20,'build'),
 (72, 119,1,0.00, 1.00,1.035,.50,.50,'drop'),
 (119,143,2,0.30, 1.00,1.05, .50,.45,'bump'),
 (143,166,2,3.70, 1.05,1.00, .50,.45,'none'),
 (166,190,1,3.40, 1.00,1.04, .50,.50,'bump'),
 (190,214,1,8.10, 1.00,1.06, .50,.40,'none'),
 (214,237,3,5.05, 1.00,1.05, .50,.55,'bump'),
 (237,261,3,7.05, 1.06,1.00, .50,.50,'none'),
 (261,284,2,7.00, 1.00,1.05, .50,.45,'bump'),
 (284,296,3,1.55, 1.04,1.00, .50,.45,'none'),
 (296,334,3,8.42, 1.00,1.07, .50,.38,'end'),
]
FLASH={72:.85,73:.55,74:.30,75:.12, 32:.22,37:.22,44:.22,49:.22,61:.22, 296:.40,297:.22,298:.09}

T={n:Image.open(f'{S}/text/{n}.png').convert('RGBA') for n in ['hook1','hook2','lab1','lab2','lab3','cta']}
# text events: name, in, out(excl), center_y, anim
TX=[('hook1',0,72,976,'slam'),('hook2',32,72,1240,'pop'),
    ('lab1',122,164,1340,'slide'),('lab2',169,212,1340,'slide'),('lab3',217,259,1340,'slide'),
    ('cta',300,334,1385,'pop')]

def place_text(img,f):
    for n,a,b,cy,an in TX:
        if not (a<=f<b): continue
        t=T[n]; p=f-a; q=b-1-f
        sc=1.0; op=1.0; dy=0
        if an=='slam': sc=1.10-0.10*eo(p/5)
        if an=='pop':  sc=0.55+0.45*eob(p/6); op=min(1,p/2+0.34)
        if an=='slide': dy=int(34*(1-eo(p/6))); op=min(1,(p+1)/5)
        if n!='cta' and q<3: op*= (q+1)/4; sc*=1+0.06*(3-q)/3
        tt=t if abs(sc-1)<1e-3 else t.resize((max(1,int(t.width*sc)),max(1,int(t.height*sc))),Image.LANCZOS)
        if op<1:
            al=tt.getchannel('A').point(lambda v:int(v*op)); tt=tt.copy(); tt.putalpha(al)
        img.alpha_composite(tt,((W-tt.width)//2,int(cy-tt.height/2+dy)))

out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
   '-f','f32le','-ar','48000','-ac','2','-i',f'{S}/work/music.f32',
   '-vf','noise=alls=2:allf=t,format=yuv420p','-af','volume=2dB,alimiter=limit=0.86:level=false',
   '-c:v','libx264','-preset','slow','-crf','18','-maxrate','16M','-bufsize','32M','-profile:v','high','-r',str(FPS),'-g','48',
   '-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart','-shortest',OUT],stdin=subprocess.PIPE)

for f in range(NF):
    st,en,vi,si,z0,z1,cx,cy,kind=next(s for s in SH if s[0]<=f<s[1])
    p=f-st; L=en-st; prog=p/max(1,L-1)
    src=V[vi][min(len(V[vi])-1,int(round(si*FPS))+p)]
    if kind=='build': s=z0+(z1-z0)*prog**2
    elif kind=='slam': s=(1.22-0.18*eo(p/7)) if p<7 else 1.04+(z1-1.04)*(p-7)/(L-8)
    else: s=z0+(z1-z0)*eo(prog) if kind=='quick' else z0+(z1-z0)*prog
    if kind=='drop': s*=1+0.12*(1-eo(p/7))
    if kind=='bump': s*=1+0.05*(1-eo(p/5))
    dx=dy=0.0
    if kind=='drop' and p<9:
        a=16*math.exp(-p/2.5); dx=a*math.sin(p*2.3); dy=a*math.cos(p*3.1)
    # source window centre (in source px), clamp inside frame
    hw=w/(2*s); hh=h/(2*s)
    sx=min(max(cx*w-dx/(K*s),hw),w-hw); sy=min(max(cy*h-dy/(K*s),hh),h-hh)
    a=1/(K*s)
    img=Image.fromarray(grade(src)).transform((W,H),Image.AFFINE,(a,0,sx-W/2*a,0,a,sy-H/2*a),resample=Image.BICUBIC)
    img=img.filter(ImageFilter.UnsharpMask(radius=1.6,percent=55,threshold=2))
    arr=np.asarray(img).astype(np.float32)*VIG
    fl=FLASH.get(f,0)
    if fl: arr=arr*(1-fl)+255*fl
    img=Image.fromarray(np.clip(arr,0,255).astype(np.uint8)).convert('RGBA')
    if WITH_TEXT: place_text(img,f)
    out.stdin.write(img.convert('RGB').tobytes())
out.stdin.close(); out.wait(); print('done',OUT)
