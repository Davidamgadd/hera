import numpy as np, subprocess, sys
S=sys.argv[1]; SR=48000
raw=subprocess.run(['ffmpeg','-v','error','-i',f'{S}/src/v3.mp4','-vn','-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True,check=True).stdout
x=np.frombuffer(raw,np.float32).reshape(-1,2)
B=[3.002,4.967,6.931,8.896]
pieces=[(0,B[0]),(B[0],B[1]),(B[1],B[2]),(B[2],B[3]),(B[1],B[2]),(B[2],B[3]),(B[1],B[2]),(B[2],B[3]),(B[3],len(x)/SR)]
xf=int(0.006*SR)
out=np.zeros((0,2),np.float32)
for a,b in pieces:
    seg=x[int(a*SR):int(b*SR)].copy()
    if len(out)==0: out=seg; continue
    # equal-power crossfade centered on junction: extend new piece backwards by xf
    pre=x[max(0,int(a*SR)-xf):int(a*SR)]
    if len(pre)<xf: pre=np.vstack([np.zeros((xf-len(pre),2),np.float32),pre])
    t=np.linspace(0,1,xf)[:,None]
    out[-xf:]=out[-xf:]*np.cos(t*np.pi/2)+pre*np.sin(t*np.pi/2)
    out=np.vstack([out,seg])
N=int(round(428/24*SR)); out=out[:N]
fo=int(0.9*SR); out[-fo:]*= (np.cos(np.linspace(0,np.pi/2,fo))**1.5)[:,None]
out.astype(np.float32).tofile(f'{S}/work/music2.f32')
print('audio secs',len(out)/SR)
