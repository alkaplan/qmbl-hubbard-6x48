import numpy as np
d=np.load('modes_probe.npz'); T=d['T'].astype(float); med=d['med']; lp=d['lp']
L=288; LX,LY=6,48; c=np.median(med); hi=med>=c+1
up,dn=T[:,:L],T[:,L:]; sz=(up-dn).reshape(-1,LX,LY); dbl=(up*dn).sum(1)
stag=(sz*((-1.0)**(np.arange(LX)[:,None]+np.arange(LY)[None,:]))).mean(1)
dom=np.array([stag[:,6*k+1:6*k+5].mean(1) for k in range(8)]).T
ref=np.sign(np.median(dom[hi],0)); mis=(np.sign(dom)!=ref).sum(1)
print('ref domain signs',ref)
for k in range(9):
    s=mis==k
    if s.any(): print(f' mismatched domains {k}: {s.sum():3d} chains, log|psi| median {np.median(med[s])-c:+.2f}, high {hi[s].sum()}')
print('corr(med,|stag|)',np.round(np.corrcoef(med,np.abs(dom).mean(1))[0,1],3),' corr(med,n_double)',np.round(np.corrcoef(med,dbl)[0,1],3))
print('within-chain std logpsi',np.round(lp.std(0).mean(),2),' std of chain medians',np.round(med.std(),2))
h=len(lp)//2; print('corr of chain medians, 1st vs 2nd half', np.round(np.corrcoef(np.median(lp[:h],0),np.median(lp[h:],0))[0,1],3))
