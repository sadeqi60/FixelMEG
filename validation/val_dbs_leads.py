"""Ground truth for electrode reconstruction and directional orientation (fxcore::dbs::leads, orientation).

Two directional electrodes (shaft bloom, contacts and an asymmetric marker 10.75 mm from the tip, FixeLead's artefact
model) are drawn into a pseudo-CT of the MNE `sample` subject (HU from T1 tissue classes, bone = T1-dark head voxels)
in pre-op space, moved by a random rigid motion onto a 0.5x0.5x1 mm grid, and reconstructed with `fxcli dbsleads`
(normalise ants_syn, rigid co-registration to the T1 with skull, detection, DiODe v3). Errors: tip distance,
axis angle and segment-A rotation.

Usage: python val_dbs_leads.py FXCLI SAMPLE_MRI_DIR TEMPLATE_2MM N_CASES [ORIENT_METHOD]
"""
import json, subprocess, sys, tempfile, numpy as np, nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import map_coordinates, gaussian_filter
FX, D, TPL = sys.argv[1], sys.argv[2], sys.argv[3]
W = tempfile.mkdtemp() + '/'
b = nib.load(D + '/brain.mgz'); bn = nib.Nifti1Image(np.asarray(b.dataobj).astype(np.float32), b.affine); nib.save(bn, W + 'brain.nii.gz')
for f, o in [('T1', 1), ('aseg', 0), ('seghead', 0)]:
    i = nib.load(D + '/' + f + '.mgz'); i = nib.Nifti1Image(np.asarray(i.dataobj).astype(np.float32), i.affine)
    nib.save(resample_from_to(i, bn, order=o), W + f + '1mm.nii.gz')
t1 = nib.load(W + 'T11mm.nii.gz'); T = t1.get_fdata().astype(np.float32)
br = np.asarray(bn.dataobj) > 0; head = np.asarray(nib.load(W + 'seghead1mm.nii.gz').dataobj) > 0
ct = np.full(T.shape, -1000, np.float32)
outer = head & ~br
ct[outer] = np.where(T[outer] < 45, 1000.0, np.where(T[outer] > 120, -90.0, 40.0))
ct[br] = np.interp(T[br], [0, 30, 75, 110, 255], [0, 8, 38, 28, 28])
ct = gaussian_filter(ct, 0.7) + np.random.default_rng(0).normal(0, 6, ct.shape).astype(np.float32)
c_nat = nib.affines.apply_affine(t1.affine, np.argwhere(br).mean(0))


def rot(a, b_, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b_), np.sin(b_), np.cos(c), np.sin(c)
    return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])

def basis(ring, arc):
    r,a=np.radians(ring),np.radians(arc); d=np.array([np.sin(a),np.cos(r)*np.cos(a),np.sin(r)*np.cos(a)]); d/=np.linalg.norm(d)
    if d[1]<-0.999999: q=(1,0,0,0)
    else:
        x,y,z,w=d[2],0,-d[0],1+d[1]; l=np.sqrt(x*x+y*y+z*z+w*w); q=(x/l,y/l,z/l,w/l)
    qx,qy,qz,qw=q
    def rv(v):
        vx,vy,vz=v; tx=2*(qy*vz-qz*vy); ty=2*(qz*vx-qx*vz); tz=2*(qx*vy-qy*vx)
        return np.array([vx+qw*tx+(qy*tz-qz*ty),vy+qw*ty+(qz*tx-qx*tz),vz+qw*tz+(qx*ty-qy*tx)])
    return d,rv((0,0,1)),rv((1,0,0))
res=[]
for seed in range(int(sys.argv[4])):
    rng=np.random.default_rng(200+seed)
    img=ct.copy()
    aff=t1.affine; ijk=np.indices(img.shape).reshape(3,-1).T
    truth=[]
    for sgn in (-1,1):
        tip=c_nat+np.array([sgn*12+rng.uniform(-2,2),-5+rng.uniform(-3,3),-12+rng.uniform(-2,2)])
        ring=rng.uniform(55,80); arc=sgn*rng.uniform(5,20); rotd=rng.uniform(-180,180); mk=10.75
        d,u0,v0=basis(ring,arc); mdir=np.cos(np.radians(rotd))*u0+np.sin(np.radians(rotd))*v0
        # voxels near the line
        lo=np.floor(np.linalg.inv(aff)@np.r_[np.minimum(tip,tip+d*60)-8,1])[:3].astype(int); hi=np.ceil(np.linalg.inv(aff)@np.r_[np.maximum(tip,tip+d*60)+8,1])[:3].astype(int)
        lo,hi=np.maximum(np.minimum(lo,hi),0),np.minimum(np.maximum(lo,hi)+1,img.shape)
        sub=np.indices(hi-lo).reshape(3,-1).T+lo; xyz=nib.affines.apply_affine(aff,sub)
        v=xyz-tip; proj=v@d; perp=v-np.outer(proj,d); rad=np.linalg.norm(perp,axis=1)
        val=img[sub[:,0],sub[:,1],sub[:,2]].copy()
        on=(proj>=-0.6)&(proj<=60)
        val=np.where(on&(rad<1.55),np.maximum(val,2900-rad*520),val)
        ca=(perp@mdir)/np.maximum(rad,1e-4); aw=np.exp(-((proj-mk)**2)/2.2)
        mm=on&(np.abs(proj-mk)<=2.2)&(rad>=0.2)&(rad<=5.2)
        add=np.where(rad<2.6,950*aw*ca*np.exp(-((rad-1.5)**2)/1.4),340*aw*(0.75*ca+0.25*(2*ca*ca-1))*np.exp(-((rad-3.3)**2)/2.5))
        val=np.where(mm,val+add,val)
        img[sub[:,0],sub[:,1],sub[:,2]]=val
        truth.append(dict(side='left' if sgn<0 else 'right',tip=tip,dir=d,rot=rotd))
    R=rot(*np.deg2rad(rng.uniform(-10,10,3))); t=rng.uniform(-10,10,3)
    sp=np.array([0.5,0.5,1.0]); sh=(400,400,180); org=c_nat-np.array(sh)*sp/2
    a2=np.diag([*sp,1.]); a2[:3,3]=org
    q=np.indices(sh).reshape(3,-1).T*sp+org; p=(q-t)@R
    vv=nib.affines.apply_affine(np.linalg.inv(aff),p).T
    post=map_coordinates(img,vv,order=1,cval=-1000).reshape(sh).astype(np.float32)
    nib.save(nib.Nifti1Image(post,a2),W+'lead_ct.nii.gz')
    o=json.loads(subprocess.run([FX,'dbsleads',W+'T11mm.nii.gz,'+W+'brain.nii.gz',TPL,W+'lead_ct.nii.gz','1','Boston',sys.argv[5] if len(sys.argv)>5 else 'diode_v3'],capture_output=True,text=True).stdout)
    for tr in truth:
        L=[l for l in o['leads']['leads'] if l['side']==tr['side']]
        if not L: res.append((np.nan,np.nan,np.nan)); print(seed,tr['side'],'MISSING'); continue
        L=L[0]; te=np.linalg.norm(np.array(L['tip']['preop'])-tr['tip']); ae=np.degrees(np.arccos(np.clip(np.dot(L['dir'],tr['dir']),-1,1)))
        # orientation: compare in the detected basis (angles relative to u0 of detected dir) by projecting true marker dir
        dd,u0,v0=basis(L['ring_deg'],L['arc_deg'])
        dT,uT,vT=basis(np.degrees(np.arctan2(tr['dir'][2],tr['dir'][1])),np.degrees(np.arcsin(tr['dir'][0])))
        m=np.cos(np.radians(tr['rot']))*uT+np.sin(np.radians(tr['rot']))*vT
        true_in_det=np.degrees(np.arctan2(m@v0,m@u0))
        oe=abs((L['rotation_deg']-true_in_det+180)%360-180)
        res.append((te,ae,oe)); print(seed,tr['side'],f'tip {te:.2f} mm  axis {ae:.2f} deg  rotation {oe:.1f} deg (conf {L["orientation_conf"]})',flush=True)
r=np.array(res)
json.dump({'orient_method': sys.argv[5] if len(sys.argv)>5 else 'diode_v3', 'tip_mean_mm': float(np.nanmean(r[:,0])), 'tip_max_mm': float(np.nanmax(r[:,0])), 'axis_mean_deg': float(np.nanmean(r[:,1])), 'rotation_mean_deg': float(np.nanmean(r[:,2])), 'rotation_median_deg': float(np.nanmedian(r[:,2])), 'rotation_max_deg': float(np.nanmax(r[:,2])), 'n_leads': int(len(r)), 'missing': int(np.isnan(r[:,0]).sum())}, open(sys.argv[6] if len(sys.argv)>6 else 'val_dbs_leads.json','w'), indent=1)
print('mean tip %.2f mm (max %.2f), axis %.2f deg, rotation %.1f deg (median %.1f, max %.1f); time %.1f s'%(np.nanmean(r[:,0]),np.nanmax(r[:,0]),np.nanmean(r[:,1]),np.nanmean(r[:,2]),np.nanmedian(r[:,2]),np.nanmax(r[:,2]),o['secs']))
