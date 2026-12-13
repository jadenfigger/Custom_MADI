from estimate import *
import matplotlib.pyplot as plt
g=c.Geom('sub-002','ses-01','real')
def load(n):
 im=nib.load(out/f'sub-002_A8_{n}.nii.gz')
 assert np.allclose(im.affine,g.affine)
 x=im.get_fdata()
 assert np.isfinite(x).all() and not x[~g.keep].any()
 return x
k,p,s,av,V,sk=map(load,['kio','kappa','kappa_sd','AV','V','kio_sd'])
np.testing.assert_allclose(k,nib.load(out.parent/'adc_vs_madi/sub-002_ses-01_adc_screen/A8_kio_masked.nii.gz').get_fdata(),rtol=.0001,atol=.0005)
print('prior',np.average(kap,weights=q),np.sqrt(np.average((kap-np.average(kap,weights=q))**2,weights=q)))
for arr in [k,p,s,av,V]:print(np.percentile(arr[g.keep],[1,5,50,95,99]))
data=[]
for reg,idx in dict(whole=np.flatnonzero(g.keep),**g.region_idx()).items():
 a,b,d,e,v,f=[x.ravel()[idx] for x in (k,p,s,av,V,sk)]
 data.append([reg,len(a),*map(np.median,(a,b,d,e,v,f)),spearmanr(a,b).statistic,spearmanr(b,v).statistic,np.median(abs(b-a/e))])
df=pd.DataFrame(data,columns=['region','n','kio','kappa','sd_kappa','AV','V','sd_kio','rank_k_p','rank_p_V','median_plugin_err'])
df.to_csv(out/'regions.csv',index=False)
print(df.round(3).to_string(index=False))
fig,axes=plt.subplots(3,3,figsize=(10,10),facecolor='#111923')
x,y,_=np.where(g.keep)
for j,(im,title,cm,hi) in enumerate([(k,'Outward rate  (s⁻¹)','viridis',130),(p,'Permeability  (µm/s)','viridis',np.ceil(np.percentile(p[g.keep],99)/10)*10),(s,'Permeability SD  (µm/s)','magma',np.ceil(np.percentile(s[g.keep],99)/5)*5)]):
 for r,z0 in enumerate([59,70,81]):
  ax=axes[r,j]
  m=ax.imshow(np.ma.masked_where(~g.keep[:,:,z0],im[:,:,z0]).T,origin='lower',interpolation='nearest',cmap=cm,vmin=0,vmax=hi)
  ax.set(xlim=(x.min()-3,x.max()+3),ylim=(y.min()-3,y.max()+3),xticks=[],yticks=[],facecolor='black')
  if not r:ax.set_title(title,color='white',pad=10,fontsize=13)
  if not j:ax.set_ylabel(f'z = {z0}',color='white')
fig.subplots_adjust(left=.05,right=.99,top=.88,bottom=.09,hspace=.035,wspace=.03)
for ax in axes[-1]:
 pos=ax.get_position()
 cb=fig.colorbar(ax.images[0],cax=fig.add_axes([pos.x0,.06,pos.width,.014]),orientation='horizontal')
 cb.ax.tick_params(colors='white')
fig.text(.5,.96,'CDMD   /   sub-002   •   session 1   •   A8',ha='center',color='white',fontsize=17)
fig.text(.5,.925,'Posterior means and uncertainty   •   ADC ≤ 1.5 µm²/ms   •   independent color scales',ha='center',color='#b9cada',fontsize=11)
fig.savefig(out/'comparison.png',dpi=125)
