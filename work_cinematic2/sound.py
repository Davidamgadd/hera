# per-shot source ambience, time-stretched with the shot speed so footsteps stay in sync; no voices
import numpy as np, subprocess, sys
S=sys.argv[1]; SR=48000; FPS=24; NF=361
def piece(src,t0,t1,sp):
    af=f"atrim={t0}:{t1},asetpts=PTS-STARTPTS,highpass=f=50,rubberband=tempo={sp}:transients=crisp:detector=percussive"
    raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/src/{src}','-vn','-ac','2','-ar',str(SR),'-af',af,'-f','f32le','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.float32).reshape(-1,2).copy()
# (src, src start, src end, speed, output start frame, fade-in frames, fade-out frames)
P=[('m3.mp4',2.30,4.46,0.70,0,0,12),
   ('m4.mp4',0.30,2.01,0.65,63,12,12),
   ('m1.mov',1.75,3.43,0.62,115,12,12),
   ('m2.mov',1.90,4.20,0.80,169,12,12),
   ('m4.mp4',3.00,4.90,0.65,227,12,12),   # ambience from before the laugh: no voice
   ('m3.mp4',6.25,7.62,0.43,285,12,0)]
N=int(NF/FPS*SR); mix=np.zeros((N,2),np.float32)
for src,t0,t1,sp,f0,fi,fo in P:
    x=piece(src,t0,t1,sp); st=int(f0/FPS*SR)
    x*=0.05/max(1e-6,np.sqrt((x**2).mean()))          # even out the level between clips
    L=min(len(x),N-st); x=x[:L]
    if fi: n=int(fi/FPS*SR); x[:n]*=np.sin(np.linspace(0,np.pi/2,n))[:,None]**2
    if fo: n=min(L,int(fo/FPS*SR)); x[-n:]*=np.cos(np.linspace(0,np.pi/2,n))[:,None]**2
    mix[st:st+L]+=x
fi=int(0.15*SR); mix[:fi]*=np.linspace(0,1,fi)[:,None]
fo=int(0.9*SR); mix[-fo:]*=np.cos(np.linspace(0,np.pi/2,fo))[:,None]
mix.tofile(f'{S}/work/sound.f32'); print('secs',N/SR)
