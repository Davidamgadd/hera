# original 120 BPM track synthesised from scratch, locked to the edit: hook hits on every cut, drop at 3.0s
import numpy as np, subprocess, sys
from scipy.signal import butter, sosfilt, fftconvolve
S=sys.argv[1]; NF=int(sys.argv[2]); SR=48000; N=int(NF/24*SR); T=N/SR; rng=np.random.default_rng(7)
def bus(): return np.zeros((N,2))
def add(b,x,t,g=1,pan=0.):
    i=int(round(t*SR)); 
    if i<0: x=x[-i:]; i=0
    n=min(len(x),N-i)
    if n<=0: return
    if x.ndim==1: x=np.stack([x*np.sqrt((1-pan)/2),x*np.sqrt((1+pan)/2)],1)*1.0
    b[i:i+n]+=x[:n]*g
def filt(x,f,kind,o=2): return sosfilt(butter(o,f,kind,fs=SR,output='sos'),x,axis=0)
def t_(d): return np.arange(int(d*SR))/SR
def kick():
    t=t_(.34); f=46+95*np.exp(-t*34); x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*10.5)
    return np.tanh(1.7*x)*np.minimum(1,(0.34-t)/.03)
def hat(d=.045): t=t_(.12); return filt(rng.standard_normal(len(t)),8000,'high')*np.exp(-t/d*1.6)*.35
def clap():
    t=t_(.28); e=sum(np.where(t>=o,np.exp(-(t-o)*c),0) for o,c in((0,140),(.011,140),(.023,24)))
    return filt(rng.standard_normal(len(t)),[900,3800],'band')*e*.55
def boom(d=1.3):
    t=t_(d); f=34+50*np.exp(-t*7); return np.tanh(1.4*np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*3.2))*np.minimum(1,(d-t)/.05)
def pluck(f,d=.9):
    t=t_(d); m=np.sin(2*np.pi*f*2*t)*1.1*np.exp(-t*9)
    return np.sin(2*np.pi*f*t+m)*np.exp(-t*5.2)*np.minimum(1,t/.003)*np.minimum(1,(d-t)/.05)
def noise_sweep(d,f0,f1,shape):
    n=int(d*SR); x=rng.standard_normal(n); out=np.zeros(n); w=2048; win=np.hanning(w)
    for i in range(0,n-w,w//2):
        fc=f0*(f1/f0)**(i/n); X=np.fft.rfft(x[i:i+w]*win); fr=np.fft.rfftfreq(w,1/SR)
        out[i:i+w]+=np.fft.irfft(X*np.exp(-(np.log2(np.maximum(fr,20)/fc)/.75)**2))
    return out*shape(np.linspace(0,1,n))
m2f=lambda m:440*2**((m-69)/12)
def pad(notes,d,cut):
    t=t_(d); L=np.zeros(len(t)); R=np.zeros(len(t))
    for m in notes:
        for dt in(-.07,.0,.06):
            f=m2f(m+dt); ph=rng.random(); s=2*((f*t+ph)%1)-1
            L+=s*(1 if dt<=0 else .4); R+=s*(1 if dt>=0 else .4)
    x=filt(np.stack([L,R],1)/len(notes)/3,cut,'low',4); a=np.minimum(1,t/.12)*np.minimum(1,(d-t)/.15)
    return x*a[:,None]
DROP=3.0; OUT=14.0; BEAT=.5
dr,ba,pa,pl,fx=bus(),bus(),bus(),bus(),bus()
# hook: hit on each cut (0,1.0,1.5,2.0,2.5)
for t,m in((0,59),(1.0,66),(1.5,62),(2.0,69),(2.5,66)):
    add(fx,boom(.7),t,.55); add(pl,pluck(m2f(m+12)),t,.5); add(pl,pluck(m2f(m)),t,.35)
add(pa,pad([47,54,59,62],3.0,420),0,.8)
add(fx,noise_sweep(1.15,500,7000,lambda u:u**2.2),DROP-1.2,1.0)                 # riser, stops just before the drop
add(fx,boom(1.6),DROP,1.0); t=t_(1.6); add(fx,filt(rng.standard_normal(len(t)),4500,'high')*np.exp(-t*3.2),DROP,.16)
for tw in(8.0,14.0): add(fx,noise_sweep(.7,400,4500,lambda u:np.sin(np.pi*u**1.6)**2),tw-.5,.75)
add(fx,boom(1.8),OUT,.9)
# beat
nb=int((OUT-DROP)/BEAT); kt=[]
for i in range(nb):
    t0=DROP+i*BEAT; kt.append(t0); add(dr,kick(),t0,.95)
    add(dr,hat(),t0+.25,.55,.15)
    for q in(.125,.375): add(dr,hat(.02),t0+q,.22,-.25)
    if i%2==1: add(dr,clap(),t0,.5)
CH=[([47,54,57,62,66],35),([43,50,57,59,66],31)]                                 # Bm7 / Gmaj9
for b in range(6):
    t0=DROP+b*2; notes,root=CH[b%2]; d=min(2.05,T-t0)
    add(pa,pad(notes,d,650+130*b),t0,.95)
    if t0<OUT:
        for o,ln in((.25,.2),(.75,.2),(1.125,.12),(1.25,.2),(1.75,.22)):
            if t0+o<OUT:
                t=t_(ln); f=m2f(root); x=np.tanh(1.8*(np.sin(2*np.pi*f*t)+.35*np.sin(4*np.pi*f*t)))*np.minimum(1,t/.005)*np.minimum(1,(ln-t)/.03); add(ba,x,t0+o,.42)
        for o,m in((0,78),(.75,74),(1.5,73 if b%2==0 else 71)): 
            if t0+o<OUT: add(pl,pluck(m2f(m)),t0+o,.24,(-.3,.3,0)[int(o/.75)])
for o,m in((0,78),(.5,74),(1.0,71)): add(pl,pluck(m2f(m),1.4),OUT+o,.30)
# side-chain pads/bass from the kick, space on plucks/claps
sc=np.ones(N)
for k in kt:
    i=int(k*SR); n=min(int(.26*SR),N-i); sc[i:i+n]=np.minimum(sc[i:i+n],.25+.75*np.linspace(0,1,n)**1.3)
pa*=sc[:,None]; ba*=sc[:,None]
ir=rng.standard_normal((int(1.6*SR),2))*np.exp(-np.arange(int(1.6*SR))/SR*3.6)[:,None]; ir=filt(filt(ir,350,'high'),6000,'low'); ir/=np.sqrt((ir**2).sum(0))
def rev(b): return np.stack([fftconvolve(b[:,c],ir[:,c])[:N] for c in(0,1)],1)
dr+=filt(dr,2500,'high')*.7                                                      # brighter hats and claps for phone speakers
mix=dr+ba*.9+pa*.9+pl*1.45+fx*.8+rev(pl)*.6+rev(fx)*.10
# quiet street ambience from the walking clip (no tones or voices in 0.2-6.8s)
r=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss','0.2','-t','6.6','-i',f'{S}/src/m3.mp4','-vn','-ac','2','-ar',str(SR),'-af','highpass=f=60','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2).astype(float)
X=int(.5*SR); amb=bus(); f=np.sin(np.linspace(0,np.pi/2,X))[:,None]; p=0
while p<N:
    y=r.copy(); y[:X]*=f if p else 1; y[-X:]*=f[::-1]; add(amb,y,p/SR); p+=len(r)-X
amb*=.05/np.sqrt((amb**2).mean())
fade=np.ones(N); n=int(1.1*SR); fade[-n:]=np.cos(np.linspace(0,np.pi/2,n))**1.2
fi=int(.004*SR); fade[:fi]*=np.linspace(0,1,fi)
mus=np.tanh((mix+amb*.35)*.62)*fade[:,None]
mus.astype(np.float32).tofile(f'{S}/work/music.f32'); (amb*fade[:,None]).astype(np.float32).tofile(f'{S}/work/amb.f32'); print(T,abs(mus).max())
