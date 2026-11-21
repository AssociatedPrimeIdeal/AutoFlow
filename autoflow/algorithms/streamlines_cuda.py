"""Optional CUDA RK4 for instantaneous and temporal particle trajectories.

Instantaneous flow uses the sampled VTK voxel domain. Temporal pathlines
sample the normalized periodic array directly, with one thread per seed
and release phase. Positions use double precision; importing this module
does not import CuPy or initialize a CUDA context.
"""

from functools import lru_cache

import numpy as np
import pyvista as pv

from ..task_control import check_cancelled


_TEMPORAL_SOURCE = r'''
__device__ bool temporal_sample(const float *flow, const unsigned char *mask,
    int nx, int ny, int nz, int nt, int mask_time, const double *spacing,
    const double *origin, const double *p, double phase, double *v) {
    int lo[3], hi[3], shape[3]={nx,ny,nz}; double f[3];
    for (int d=0;d<3;d++) {
        double x=(p[d]-origin[d])/spacing[d];
        if (!isfinite(x) || x<0. || x>shape[d]) return false;
        x=fmin(x,shape[d]-1.); lo[d]=(int)floor(x);
        hi[d]=min(lo[d]+1,shape[d]-1); f[d]=x-lo[d]; v[d]=0.;
    }
    phase=fmod(phase,(double)nt); if (phase<0.) phase+=nt;
    int first=(int)floor(phase); double tf=phase-first;
    for (int t=0;t<2;t++) for (int z=0;z<2;z++)
    for (int y=0;y<2;y++) for (int x=0;x<2;x++) {
        int it=(first+t)%nt;
        long long at=((long long)(x?hi[0]:lo[0])*ny+(y?hi[1]:lo[1]))*nz+(z?hi[2]:lo[2]);
        if (!mask[at*mask_time+(mask_time==1?0:it)]) continue;
        double w=(t?tf:1.-tf)*(x?f[0]:1.-f[0])*(y?f[1]:1.-f[1])*(z?f[2]:1.-f[2]);
        for (int d=0;d<3;d++) {
            float value=flow[(at*nt+it)*3+d];
            if (isfinite(value)) v[d]+=10.*w*value;
        }
    }
    return true;
}
extern "C" __global__ void temporal_rk4(const float *flow, const unsigned char *mask,
    int nx,int ny,int nz,int nt,int mask_time,const double *spacing,const double *origin,
    const double *seeds,int nseeds,int offset,int tracks,int launch,
    const double *times,int nsamples,double rr,double peak,double spatial_step,double threshold,
    float *points,float *vectors,int *counts) {
    int row=blockDim.x*blockIdx.x+threadIdx.x; if(row>=tracks) return;
    int track=offset+row, cohort=track/nseeds, seed=track%nseeds;
    double p[3], k1[3], k2[3], k3[3], k4[3], tmp[3];
    for(int d=0;d<3;d++) p[d]=seeds[seed*3+d];
    int count=0;
    for(int s=0;s<nsamples;s++) {
        double phase=launch+cohort+times[s]/rr*nt;
        if(!temporal_sample(flow,mask,nx,ny,nz,nt,mask_time,spacing,origin,p,phase,k1)) break;
        double speed=sqrt(k1[0]*k1[0]+k1[1]*k1[1]+k1[2]*k1[2]);
        if(threshold>0. && speed<=threshold) break;
        for(int d=0;d<3;d++) {
            long long at=((long long)row*nsamples+s)*3+d;
            points[at]=p[d]; vectors[at]=k1[d];
        }
        count++;
        if(s+1==nsamples) break;
        double duration=times[s+1]-times[s];
        int substeps=max(1,(int)ceil(duration*peak/spatial_step));
        double h=duration/substeps, hp=.5*h/rr*nt;
        bool active=true;
        for(int sub=0;sub<substeps;sub++) {
            double at=launch+cohort+(times[s]+sub*h)/rr*nt;
            if(!temporal_sample(flow,mask,nx,ny,nz,nt,mask_time,spacing,origin,p,at,k1)) {active=false;break;}
            for(int d=0;d<3;d++) tmp[d]=p[d]+.5*h*k1[d];
            if(!temporal_sample(flow,mask,nx,ny,nz,nt,mask_time,spacing,origin,tmp,at+hp,k2)) {active=false;break;}
            for(int d=0;d<3;d++) tmp[d]=p[d]+.5*h*k2[d];
            if(!temporal_sample(flow,mask,nx,ny,nz,nt,mask_time,spacing,origin,tmp,at+hp,k3)) {active=false;break;}
            for(int d=0;d<3;d++) tmp[d]=p[d]+h*k3[d];
            if(!temporal_sample(flow,mask,nx,ny,nz,nt,mask_time,spacing,origin,tmp,at+2*hp,k4)) {active=false;break;}
            double end_speed=sqrt(k4[0]*k4[0]+k4[1]*k4[1]+k4[2]*k4[2]);
            if(threshold>0. && end_speed<=threshold) {active=false;break;}
            for(int d=0;d<3;d++) p[d]+=h/6.*(k1[d]+2*k2[d]+2*k3[d]+k4[d]);
        }
        if(!active) break;
    }
    counts[row]=count;
}
'''


@lru_cache(maxsize=1)
def _temporal_kernel():
    import cupy as cp
    return cp.RawKernel(_TEMPORAL_SOURCE, 'temporal_rk4', options=('--std=c++11',))


def trace_temporal_pathlines(source, seeds, cohorts, times, launch, threshold, spatial_step,
                             progress_callback=None):
    """Optional bounded CUDA batch; return host samples in the CPU schema."""
    import cupy as cp
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError('No CUDA device available')
    seeds = np.ascontiguousarray(seeds, np.float64)
    nsamples, nseeds = len(times), len(seeds)
    tracks = cohorts*nseeds
    free, _ = cp.cuda.runtime.memGetInfo()
    mask = source._mask
    if mask is None:
        mask = np.ones(source._flow.shape[:3], np.uint8)
    required = source._flow.nbytes+mask.nbytes+min(tracks, 4096)*nsamples*24
    if required > .5*free and not hasattr(source, '_cuda_pathline_field'):
        raise RuntimeError('Insufficient free GPU memory for temporal pathlines')
    kernel = _temporal_kernel()
    continuous = cohorts > 1 or bool(getattr(source, '_continuous_release', False))
    samples = []
    with cp.cuda.Stream(non_blocking=True) as stream:
        if not hasattr(source, '_cuda_pathline_field'):
            source._cuda_pathline_field = (cp.asarray(np.ascontiguousarray(source._flow)),
                cp.asarray(np.ascontiguousarray(mask, dtype=np.uint8)),
                cp.asarray(source._spacing), cp.asarray(source._origin))
        field = source._cuda_pathline_field
        gpu_seeds, gpu_times = cp.asarray(seeds), cp.asarray(times)
        for offset in range(0, tracks, 4096):
            check_cancelled()
            count = min(4096, tracks-offset)
            points = cp.empty((count, nsamples, 3), cp.float32)
            vectors = cp.empty_like(points)
            lengths = cp.empty(count, cp.int32)
            kernel(((count+127)//128,), (128,), (field[0], field[1],
                *[np.int32(n) for n in source._flow.shape[:4]],
                np.int32(mask.shape[3] if mask.ndim == 4 else 1), field[2], field[3],
                gpu_seeds, np.int32(nseeds), np.int32(offset), np.int32(count), np.int32(launch),
                gpu_times, np.int32(nsamples), np.float64(source._rr_seconds), np.float64(source.peak_speed()),
                np.float64(spatial_step), np.float64(threshold), points, vectors, lengths))
            keep = cp.arange(nsamples)[None, :] < lengths[:, None]
            row, sample = cp.asnumpy(cp.nonzero(keep)[0]), cp.asnumpy(cp.nonzero(keep)[1])
            xyz, values = cp.asnumpy(points[keep]), cp.asnumpy(vectors[keep])
            ids = offset+row
            age, cohort = times[sample], ids//nseeds
            for cycle in ((0, 1) if continuous else (0,)):
                phase = age/source._rr_seconds+cohort/cohorts-(1 if continuous else 0)+cycle
                select = phase <= 1.+1e-9
                samples.append(dict(points=xyz[select], vectors=values[select], phase=phase[select],
                    age=age[select], seed=(ids % nseeds)[select], injection=(cohort+cycle*cohorts)[select],
                    source=np.zeros(np.count_nonzero(select), np.int64)))
            if progress_callback is not None:
                progress_callback(min(tracks, offset+count), tracks)
        stream.synchronize()
    return samples


_SOURCE = r'''
struct Field {
    const float *v; const unsigned char *mask;
    const double *ax, *ay, *az;
    int nx, ny, nz;
};

__device__ int locate(const double *axis, int n, double x) {
    if (!isfinite(x) || x < axis[0] || x > axis[n]) return -1;
    int lo=0, hi=n;
    while (lo+1 < hi) {
        int mid=(lo+hi)/2;
        if (x < axis[mid]) hi=mid; else lo=mid;
    }
    return lo;
}

__device__ bool sample(Field f, const double *p, double *v, double &length) {
    int i=locate(f.ax,f.nx,p[0]), j=locate(f.ay,f.ny,p[1]), k=locate(f.az,f.nz,p[2]);
    if (i<0 || j<0 || k<0) return false;
    if (!f.mask[(i*f.ny+j)*f.nz+k]) {
        // Closed voxel faces belong to either adjacent active cell. This
        // also permits seeds placed exactly on the segmentation boundary.
        int ii=i,jj=j,kk=k; bool found=false;
        for (int a=0;a<2 && !found;a++) for (int b=0;b<2 && !found;b++) for (int c=0;c<2 && !found;c++) {
            if ((a && (i==0 || fabs(p[0]-f.ax[i])>1e-10)) ||
                (b && (j==0 || fabs(p[1]-f.ay[j])>1e-10)) ||
                (c && (k==0 || fabs(p[2]-f.az[k])>1e-10))) continue;
            if (f.mask[((i-a)*f.ny+j-b)*f.nz+k-c]) { ii=i-a;jj=j-b;kk=k-c;found=true; }
        }
        if (!found) return false;
        i=ii;j=jj;k=kk;
    }
    double dx=f.ax[i+1]-f.ax[i], dy=f.ay[j+1]-f.ay[j], dz=f.az[k+1]-f.az[k];
    double x=(p[0]-f.ax[i])/dx, y=(p[1]-f.ay[j])/dy, z=(p[2]-f.az[k])/dz;
    length=sqrt(dx*dx+dy*dy+dz*dz);
    v[0]=v[1]=v[2]=0.;
    // vtkVoxel point order matters near low-speed fixed points: retain the
    // same accumulation order instead of introducing different roundoff.
    for (int c=0;c<2;c++) for (int b=0;b<2;b++) for (int a=0;a<2;a++) {
        double w=(a?x:1-x)*(b?y:1-y)*(c?z:1-z);
        long long at=(((long long)(i+a)*(f.ny+1)+j+b)*(f.nz+1)+k+c)*3;
        for (int d=0;d<3;d++) v[d]+=w*f.v[at+d];
    }
    return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]);
}

__device__ double norm(const double *v) {
    return sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
}

__device__ bool direction(Field f, const double *p, double *v) {
    double length;
    if (!sample(f,p,v,length)) return false;
    double speed=norm(v);
    if (speed>0.) for (int d=0;d<3;d++) v[d]/=speed;
    return true;
}

extern "C" __global__ void trace(
    const float *vectors, const unsigned char *mask,
    const double *ax, const double *ay, const double *az,
    int nx, int ny, int nz, const double *seeds, int nseeds,
    int offset, int tracks, int max_steps, double step_mm,
    double terminal, double max_length,
    float *points, float *out_vectors, double *times, int *counts, int *reasons) {
    int tid=blockDim.x*blockIdx.x+threadIdx.x;
    if (tid>=tracks) return;
    int track=offset+tid, seed=track%nseeds;
    double sign=track<nseeds?1.:-1.;
    Field f={vectors,mask,ax,ay,az,nx,ny,nz};
    double p[3], v[3], length;
    for (int d=0;d<3;d++) p[d]=seeds[seed*3+d];
    int count=0, reason=4;
    double elapsed=0., propagation=0.;
    long long base=(long long)tid*(max_steps+2);
    if (!sample(f,p,v,length)) { counts[tid]=0; reasons[tid]=1; return; }
    for (int d=0;d<3;d++) { points[base*3+d]=(float)p[d]; out_vectors[base*3+d]=(float)v[d]; }
    times[base]=0.; count=1;
    double speed=norm(v);
    for (int step=0;propagation<max_length;step++) {
        if (step>max_steps) { reason=5; break; }
        if (speed==0. || speed<=terminal) { reason=6; break; }
        double h=sign*fmin(step_mm>0.?step_mm:.5*length,max_length-propagation);
        double a[3],b[3],c[3],d[3],q[3],next[3],nv[3],next_length;
        for (int t=0;t<3;t++) a[t]=v[t]/speed;
        for (int t=0;t<3;t++) q[t]=p[t]+h*.5*a[t];
        if (!direction(f,q,b)) { reason=1; break; }
        for (int t=0;t<3;t++) q[t]=p[t]+h*.5*b[t];
        if (!direction(f,q,c)) { reason=1; break; }
        for (int t=0;t<3;t++) q[t]=p[t]+h*c[t];
        if (!direction(f,q,d)) { reason=1; break; }
        for (int t=0;t<3;t++) next[t]=p[t]+h*(a[t]/6.+b[t]/3.+c[t]/3.+d[t]/6.);
        if (!sample(f,next,nv,next_length)) { reason=1; break; }
        double next_speed=norm(nv);
        if ((speed+next_speed)*.5<=terminal) { reason=6; break; }
        elapsed+=h/speed; propagation+=fabs(h);
        bool different=false;
        for (int t=0;t<3;t++) if (points[(base+count-1)*3+t]!=(float)next[t]) different=true;
        if (different) {
            for (int t=0;t<3;t++) {
                points[(base+count)*3+t]=(float)next[t];
                out_vectors[(base+count)*3+t]=(float)nv[t];
            }
            times[base+count]=elapsed; count++;
        }
        for (int t=0;t<3;t++) { p[t]=next[t]; v[t]=nv[t]; }
        speed=next_speed; length=next_length;
        if (speed==0. || speed<=terminal) { reason=6; break; }
    }
    counts[tid]=count; reasons[tid]=reason;
}
'''


@lru_cache(maxsize=1)
def _kernel():
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("No CUDA device available")
    return cp.RawKernel(_SOURCE, "trace", options=("--std=c++11", "--fmad=false"))


def trace_sampled_volume(volume, seeds, shape, spacing, origin, *, max_steps,
                         terminal_speed, integration_step_mm=None):
    """Return VTK-compatible polylines or raise for the caller's CPU fallback."""
    import cupy as cp
    kernel = _kernel()
    shape = tuple(int(x) for x in shape)
    axes = [np.asarray(float(origin[d]) + np.arange(shape[d]+1)*float(spacing[d]),
                       dtype=volume.points.dtype).astype(np.float64) for d in range(3)]
    if any(np.any(np.diff(axis) <= 0) for axis in axes):
        raise RuntimeError("Voxel coordinates cannot be represented by a CUDA regular grid")
    # Preserve VTK's sampled field, including its cell-to-point boundary rules.
    # Reading raw velocity voxels here would silently change interpolation.
    indices = np.rint((np.asarray(volume.points, float)-origin)/spacing).astype(np.int64)
    if np.any(indices < 0) or np.any(indices > np.asarray(shape)):
        raise RuntimeError("Sampled points are outside the voxel grid")
    vectors = np.zeros(tuple(n+1 for n in shape)+(3,), np.float32)
    vectors[tuple(indices.T)] = volume.point_data["vector"]
    mask = np.zeros(shape, np.uint8)
    centers = np.asarray(volume.cell_centers().points)
    cells = np.rint((centers-origin)/spacing-.5).astype(np.int64)
    visible = np.ones(volume.n_cells, bool)
    if "vtkGhostType" in volume.cell_data:
        visible &= (np.asarray(volume.cell_data["vtkGhostType"]) & 32) == 0
    mask[tuple(cells[visible].T)] = 1
    if not np.all(np.isfinite(vectors)):
        raise RuntimeError("CUDA integration requires finite sampled vectors")
    source = np.ascontiguousarray(seeds, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or not np.all(np.isfinite(source)):
        raise ValueError("CUDA seeds must be a finite (N, 3) array")
    max_steps = int(max_steps)
    if max_steps < 0 or max_steps > 1_000_000:
        raise ValueError("CUDA maximum steps must be between 0 and 1000000")
    capacity = max_steps+2
    nseeds = len(source)
    # Bound temporary trajectory storage to 32 MiB and a fraction of free VRAM.
    free, _ = cp.cuda.runtime.memGetInfo()
    batch = min(2048, max(1, min(32*1024**2, int(free)//8)//(capacity*32)))
    outputs, lengths, stop_reasons = [], [], []
    with cp.cuda.Stream(non_blocking=True) as stream:
        field = [cp.asarray(x) for x in (vectors,mask,*axes,source)]
        for offset in range(0, nseeds*2, batch):
            check_cancelled()
            tracks = min(batch, nseeds*2-offset)
            points = cp.empty((tracks,capacity,3),cp.float32)
            values = cp.empty_like(points)
            times = cp.empty((tracks,capacity),cp.float64)
            counts = cp.empty(tracks,cp.int32)
            reasons = cp.empty_like(counts)
            kernel(((tracks+127)//128,),(128,),(
                *field[:5], *[np.int32(n) for n in shape], field[5], np.int32(nseeds),
                np.int32(offset),np.int32(tracks),np.int32(max_steps),
                np.float64(integration_step_mm or 0.), np.float64(terminal_speed),
                np.float64(4.*volume.length), points,values,times,counts,reasons))
            keep = (cp.arange(capacity)[None,:] < counts[:,None]).ravel()
            outputs.append((cp.asnumpy(points.reshape(-1,3)[keep]),
                            cp.asnumpy(values.reshape(-1,3)[keep]),
                            cp.asnumpy(times.ravel()[keep])))
            lengths.append(cp.asnumpy(counts))
            stop_reasons.append(cp.asnumpy(reasons))
        stream.synchronize()
    counts = np.concatenate(lengths)
    starts = np.r_[0,np.cumsum(counts,dtype=np.int64)]
    valid = np.flatnonzero(counts>1)
    mesh = pv.PolyData()
    mesh.points = np.concatenate([x[0] for x in outputs])
    if not mesh.n_points:
        return None
    offsets = np.r_[0,np.cumsum(counts[valid],dtype=np.int64)]
    # Points from one-point traces remain in the point arrays, as in VTK.
    connectivity = np.concatenate([np.arange(starts[i],starts[i+1],dtype=np.int64) for i in valid]) if len(valid) else np.empty(0,np.int64)
    mesh.lines = pv.CellArray.from_arrays(offsets,connectivity)
    vectors = np.concatenate([x[1] for x in outputs])
    mesh.point_data["vector"] = vectors
    for component,name in enumerate(("u","v","w")):
        mesh.point_data[name] = vectors[:,component]
    mesh.point_data["Velocity"] = np.linalg.norm(vectors,axis=1).astype(np.float32)
    mesh.point_data["IntegrationTime"] = np.concatenate([x[2] for x in outputs])
    if len(valid):
        mesh.cell_data["SeedIds"] = (valid%nseeds).astype(np.int32)
        mesh.cell_data["ReasonForTermination"] = np.concatenate(stop_reasons)[valid]
    mesh.set_active_scalars("Velocity")
    return mesh
