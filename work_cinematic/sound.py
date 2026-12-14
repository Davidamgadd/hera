# per-shot source audio, time-stretched by the shot speed with rubberband so steps stay in sync
import numpy as np, subprocess, sys
S=sys.argv[1]; SR=48000; FPS=24; NF=446
def piece(src,t0,t1,sp):
    af=f"atrim={t0}:{t1},asetpts=PTS-STARTPTS,rubberband=tempo={sp}:transients=crisp:detector=percussive"
    raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/src/{src}.mp4','-vn','-ac','2','-ar',str(SR),'-af',af,'-f','f32le','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.float32).reshape(-1,2).copy()
# (src file, src start, src end, speed, output start frame, fade-in frames, fade-out frames)
P=[('n1',0.00,1.896,0.65,0,0,12),('n2',3.10,5.35,0.75,58,12,12),('n3',2.00,4.50,0.75,118,12,12),
   ('n1',6.90,8.3875,0.70,186,12,12),('n3',5.20,7.20,0.75,225,12,12),('n2',7.20,9.606,0.75,277,12,12),
   ('n3',7.25,8.62,0.50,342,12,6),('n3',8.50,9.95,0.80,402.25,6,0)]
N=int(NF/FPS*SR); mix=np.zeros((N,2),np.float32)
for src,t0,t1,sp,f0,fi,fo in P:
    x=piece(src,t0,t1,sp); st=int(f0/FPS*SR)
    # trim to the shot's visible span (next piece's dissolve end)
    L=min(len(x),N-st)
    x=x[:L]
    if fi: n=int(fi/FPS*SR); x[:n]*=np.sin(np.linspace(0,np.pi/2,n))[:,None]**2
    if fo: n=min(L,int(fo/FPS*SR)); x[-n:]*=np.cos(np.linspace(0,np.pi/2,n))[:,None]**2
    mix[st:st+L]+=x
fi=int(0.15*SR); mix[:fi]*=np.linspace(0,1,fi)[:,None]
fo=int(1.0*SR); mix[-fo:]*=np.cos(np.linspace(0,np.pi/2,fo))[:,None]
mix.tofile(f'{S}/work/sound.f32'); print('secs',N/SR)
