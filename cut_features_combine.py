import polars as pl, numpy as np
D="/root/.cache/kagglehub/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"
OUT="/root/nflbd"

def load_tracking():
    ct=pl.read_csv(f"{D}/combine_tracking.csv", infer_schema_length=5000, null_values=["NA",""],
                   schema_overrides={"time":pl.String})
    ct=ct.with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f", strict=False).alias("ts"))
    return ct.filter(pl.col("entity_type")=="PLAYER").with_columns(
        (pl.col("ts").cast(pl.Int64)/1e6).alias("tsec"))

def wrap(d):  # degrees to [-180,180]
    return (d+180.0)%360.0-180.0

def cod_features(ct):
    rows=[]
    cod=ct.filter(pl.col("drill_type").is_in(["THREE_CONE_DRILL","SHORT_SHUTTLE"]))
    for (pid,dt_,dtyp,dn,att),g in cod.group_by(["nfl_id","draft_year","drill_type","drill_name","attempt"], maintain_order=True):
        g=g.sort("tsec")
        if g.height<20: continue
        t=g["tsec"].to_numpy(); s=g["s"].to_numpy(); d=g["dir"].to_numpy()
        if np.isnan(t).any() or np.isnan(s).any(): continue
        dd=np.abs(wrap(np.diff(d))); sp=np.abs(np.diff(s))/np.maximum(np.diff(t),1e-3)
        # smooth over 3 frames
        k=np.ones(3)/3
        dds=np.convolve(dd,k,mode="same")
        # cut candidates: local maxima in smoothed heading change
        cuts=[]
        for i in range(2,len(dds)-9):
            if dds[i]>=dds[i-1] and dds[i]>=dds[i+1] and dds[i]>=8.0:
                if cuts and i-cuts[-1]<4: continue
                cuts.append(i)
        recs=[]
        for i in cuts:
            pre=s[max(0,i-5):i+1]; post=s[i:i+9]
            if len(pre)<3 or len(post)<5: continue
            pk=pre.max()
            if pk<1.5: continue
            j=int(np.argmin(post)); mn=post[j]
            rec=None
            for q in range(j,min(j+15,len(s))):
                if s[q]>=0.8*pk: rec=t[q]-t[i+j]; break
            recs.append((pk,mn,mn/pk,rec,dds[i]))
        if not recs: continue
        A=np.array([[r[0],r[1],r[2],np.nan if r[3] is None else r[3],r[4]] for r in recs],dtype=float)
        rows.append(dict(nfl_id=int(pid), draft_year=int(dt_), drill_type=dtyp, drill_name=dn, attempt=int(att),
            n_cuts=len(recs), approach_peak=float(np.median(A[:,0])), cut_min=float(np.median(A[:,1])),
            retention=float(np.median(A[:,2])), rec_time=float(np.nanmedian(A[:,3])) if not np.all(np.isnan(A[:,3])) else np.nan,
            cut_deg=float(np.median(A[:,4])), top_speed=float(s.max()), mean_speed=float(s.mean())))
    f=pl.DataFrame(rows)
    agg=f.group_by(["nfl_id","draft_year"]).agg(
        pl.col("retention").mean().alias("cod_retention"),
        pl.col("rec_time").mean().alias("cod_rec_time"),
        pl.col("cut_min").mean().alias("cod_cut_min"),
        pl.col("approach_peak").mean().alias("cod_approach_peak"),
        pl.col("cut_deg").mean().alias("cod_cut_deg"),
        pl.col("n_cuts").sum().alias("cod_n_cuts"),
        pl.col("drill_type").n_unique().alias("cod_n_drills"))
    return f, agg

def dash_features(ct):
    rows=[]
    fd=ct.filter(pl.col("drill_type")=="FORTY_YARD_DASH")
    for (pid,dt_,att),g in fd.group_by(["nfl_id","draft_year","attempt"], maintain_order=True):
        g=g.sort("tsec")
        if g.height<20: continue
        t=g["tsec"].to_numpy(); s=g["s"].to_numpy()
        t0=t[0]; rel=t-t0
        top=s.max(); t90=rel[np.argmax(s>=0.9*top)] if (s>=0.9*top).any() else np.nan
        # early acceleration: speed at 1.0s and 2.0s; accel slope in first 0.5s
        def at(x):
            i=np.argmin(np.abs(rel-x)); return float(s[i])
        b=np.polyfit(rel[rel<=0.6], s[rel<=0.6], 1)[0] if (rel<=0.6).sum()>3 else np.nan
        rows.append(dict(nfl_id=int(pid), draft_year=int(dt_), attempt=int(att), dash_top_speed=float(top),
            dash_t90=float(t90), dash_s1=at(1.0), dash_s2=at(2.0), dash_accel0=float(b),
            dash_dur=float(rel[-1])))
    f=pl.DataFrame(rows)
    return f.group_by(["nfl_id","draft_year"]).agg([
        pl.col("dash_top_speed").median().alias("dash_top_speed"),
        pl.col("dash_t90").median().alias("dash_t90"),
        pl.col("dash_s1").median().alias("dash_s1"),
        pl.col("dash_s2").median().alias("dash_s2"),
        pl.col("dash_accel0").median().alias("dash_accel0")])

ct=load_tracking()
cod_raw, cod = cod_features(ct)
dash = dash_features(ct)
print("cod attempts:", cod_raw.height, "players:", cod.height)
print(cod.describe())
print("dash players:", dash.height)
print(dash.describe())
cod_raw.write_parquet(f"{OUT}/cod_attempts.parquet")
cod.write_parquet(f"{OUT}/feat_cod.parquet")
dash.write_parquet(f"{OUT}/feat_dash.parquet")
