import os, io, zipfile, time, statistics
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from scipy.linalg import svd
from sklearn.utils.extmath import randomized_svd
from skimage.metrics import structural_similarity, peak_signal_noise_ratio, mean_squared_error
from skimage.transform import resize
from pathlib import Path
out=Path(__file__).resolve().parent
raw=(out/'data'/'grace_hopper.jpg').read_bytes()
rgb=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'),dtype=float)
A=(.299*rgb[:,:,0]+.587*rgb[:,:,1]+.114*rgb[:,:,2])/255.
print('A',A.shape, np.min(A),np.max(A))
U,s,Vt=svd(A,full_matrices=False,lapack_driver='gesdd')
E=np.cumsum(s*s)/np.sum(s*s)
ks={t:int(np.searchsorted(E,t)+1) for t in [.90,.95,.99]};print('k thresholds',ks)
# figure1: rank-one terms individually, use signed diverging colormap for components with consistent center
fig,axs=plt.subplots(2,4,figsize=(12,6)); selected=[1,2,3,4]
for j,k in enumerate(selected):
 term=s[k-1]*np.outer(U[:,k-1],Vt[k-1]); lim=np.max(np.abs(term));axs[0,j].imshow(term,cmap='coolwarm',vmin=-lim,vmax=lim);axs[0,j].set_title(f'Rank-one component {k}\n$\\sigma_{k}$={s[k-1]:.2f}')
 rec=(U[:,:k]*s[:k])@Vt[:k];axs[1,j].imshow(np.clip(rec,0,1),cmap='gray',vmin=0,vmax=1);axs[1,j].set_title(f'Cumulative reconstruction k={k}')
 for ax in (axs[0,j],axs[1,j]):ax.axis('off')
fig.suptitle('Grace Hopper: signed SVD layers (top) and partial sums (bottom)',fontsize=13);fig.tight_layout();fig.savefig(out/'q1_components.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,3.8));axes[0].semilogy(np.arange(1,len(s)+1),s);axes[0].set(xlabel='Component index',ylabel='Singular value (log scale)',title='Singular value spectrum');axes[0].grid(alpha=.25)
axes[1].plot(np.arange(1,len(s)+1),100*E);axes[1].set(xlabel='Rank k',ylabel='Cumulative energy (%)',title='Retained squared-Frobenius energy',ylim=(75,100),xlim=(0,100));axes[1].grid(alpha=.25)
for threshold,k in ks.items():axes[1].scatter([k],[E[k-1]*100],label=f'{int(threshold*100)}%: k={k}')
axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'q2_spectrum_energy.png',dpi=160);plt.close(fig)
rows=[]
for k in sorted(set([1,5,10,15,20,30,50,100]+list(ks.values()))):
 R=(U[:,:k]*s[:k])@Vt[:k]
 rows.append((k,float(E[k-1]*100),float(mean_squared_error(A,R)),float(peak_signal_noise_ratio(A,R,data_range=1)),float(structural_similarity(A,R,data_range=1))))
print('metrics',rows)
fig,axes=plt.subplots(1,3,figsize=(12.2,3.5));vv=np.array(rows);labels=['MSE (lower better)','PSNR, dB (higher better)','SSIM (higher better)']
for i,ax in enumerate(axes):ax.plot(vv[:,0],vv[:,i+2],marker='o',markersize=3);ax.set(xlabel='Rank k',ylabel=labels[i]);ax.grid(alpha=.3)
fig.tight_layout();fig.savefig(out/'q3_metrics.png',dpi=150);plt.close(fig)
# benchmark fixed size, k=15, warm up and median 3 repeats
sizes=[128,256,384]
bench=[]
for n in sizes:
 X=resize(A,(n,n),anti_aliasing=True,preserve_range=True)
 # warm up
 _=svd(X,full_matrices=False,lapack_driver='gesdd')
 _=randomized_svd(X,n_components=15,n_oversamples=10,n_iter=4,random_state=0)
 res=[]
 for how in ('full','randomized'):
  times=[]
  for rep in range(3):
   start=time.perf_counter()
   if how=='full': uu,ss,vv=svd(X,full_matrices=False,lapack_driver='gesdd');uu,ss,vv=uu[:,:15],ss[:15],vv[:15,:]
   else: uu,ss,vv=randomized_svd(X,n_components=15,n_oversamples=10,n_iter=4,random_state=0)
   times.append(time.perf_counter()-start)
  approx=(uu*ss)@vv
  rel=np.linalg.norm(X-approx)/np.linalg.norm(X)
  res.append((statistics.median(times),rel))
 bench.append((n,*res[0],*res[1]))
print('benchmarks',bench)
fig,ax=plt.subplots(figsize=(6,3.5));v=np.array(bench);ax.plot(v[:,0],v[:,1],marker='o',label='Full SVD');ax.plot(v[:,0],v[:,3],marker='o',label='Randomized rank-15 SVD');ax.set(xlabel='Image side length n (n x n)',ylabel='Median runtime (seconds)',title='Full vs. randomized SVD (3 timed repeats)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'q4_benchmark.png',dpi=150);plt.close(fig)
# Q5 128x128 noisy; theory square SVHT threshold lambda = 4/sqrt(3) sqrt(n) sigma
n=128;X=resize(A,(n,n),anti_aliasing=True,preserve_range=True);sig=.05;rng=np.random.default_rng(0);Y=X+rng.normal(0,sig,(n,n))
uy,sy,vy=svd(Y,full_matrices=False);tau=4/np.sqrt(3)*np.sqrt(n)*sig;khard=int(np.sum(sy>tau)); comps=[]
for k in sorted(set([5,10,15,khard,30,50])):
 if k<1:continue
 R=np.clip((uy[:,:k]*sy[:k])@vy[:k],0,1)
 comps.append((k,float(mean_squared_error(X,R)),float(peak_signal_noise_ratio(X,R,data_range=1)),float(structural_similarity(X,R,data_range=1))))
print('denoise threshold',tau,'k',khard,'noisy',mean_squared_error(X,Y),peak_signal_noise_ratio(X,Y,data_range=1),structural_similarity(X,Y,data_range=1),'results',comps)
fig,axes=plt.subplots(1,4,figsize=(11,3)); im=[X,Y,np.clip((uy[:,:khard]*sy[:khard])@vy[:khard],0,1),np.clip((uy[:,:15]*sy[:15])@vy[:15],0,1)]; titles=['Clean reference','Gaussian noise ($\\sigma$=0.05)',f'Hard threshold, k={khard}','Fixed rank k=15']
for ax,I,title in zip(axes,im,titles):ax.imshow(I,cmap='gray',vmin=0,vmax=1);ax.set_title(title,fontsize=10);ax.axis('off')
fig.tight_layout();fig.savefig(out/'q5_denoising.png',dpi=150);plt.close(fig)
import json
(out/'results.json').write_text(json.dumps({'thresholds':ks,'metrics':rows,'benchmark':bench,'noise_threshold':tau,'noise_rank':khard,'noise_before':{'mse':float(mean_squared_error(X,Y)),'psnr':float(peak_signal_noise_ratio(X,Y,data_range=1)),'ssim':float(structural_similarity(X,Y,data_range=1))},'denoise':comps},indent=2))
