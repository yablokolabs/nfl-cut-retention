import polars as pl, numpy as np, sys
D="/root/.cache/kagglehub/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027"
season=sys.argv[1]
p=pl.read_csv(f"{D}/player_play.csv", infer_schema_length=0, null_values=["NA",""])
keep=set(p["nfl_id"].cast(pl.Int64).unique().to_list())

lf=(pl.scan_csv(f"{D}/game_tracking_{season}.csv", null_values=["NA",""])
      .with_columns(pl.col("nfl_id").cast(pl.Int64),
                    pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%S%.f", strict=False).alias("ts"))
      .with_columns((pl.col("ts").cast(pl.Int64)/1e6).alias("t"))
      .filter(pl.col("nfl_id").is_in(list(keep)))
      .select(["game_id","play_id","nfl_id","t","x","y","s","a","dir","event"]))
g=lf.collect()
print(season,"rows",g.height,"players",g["nfl_id"].n_unique())

def wrap(d): return (d+180.0)%360.0-180.0
rows=[]
for (gid,pid,nid),gg in g.group_by(["game_id","play_id","nfl_id"], maintain_order=True):
    gg=gg.sort("t")
    if gg.height<25: continue
    t=gg["t"].to_numpy(); s=gg["s"].to_numpy(); d=gg["dir"].to_numpy()
    if np.isnan(s).any() or np.isnan(t).any() or np.isnan(d).any(): continue
    # crop to ball_snap -> pass_forward if available
    ev=gg["event"].to_list()
    i0=0
    for i,e in enumerate(ev):
        if e=="ball_snap": i0=i; break
    i1=len(ev)
    for i,e in enumerate(ev):
        if e in ("pass_forward","pass_shovel","qb_sack","rush_attempt") and i>i0: i1=i; break
    t=t[i0:i1]; s=s[i0:i1]; d=d[i0:i1]
    if len(t)<20: continue
    dd=np.abs(wrap(np.diff(d)))
    dds=np.convolve(dd,np.ones(3)/3,mode="same")
    cuts=[]
    for i in range(2,len(dds)-9):
        if dds[i]>=dds[i-1] and dds[i]>=dds[i+1] and dds[i]>=8.0:
            if cuts and i-cuts[-1]<4: continue
            cuts.append(i)
    rec=[]
    for i in cuts:
        pre=s[max(0,i-5):i+1]; post=s[i:i+9]
        if len(pre)<3 or len(post)<5: continue
        pk=pre.max()
        if pk<2.0: continue
        mn=post.min()
        rec.append(mn/pk)
    if not rec: continue
    rows.append(dict(nfl_id=int(nid), game_id=int(gid), play_id=int(pid), n_cuts=len(rec),
                     game_retention=float(np.median(rec)), game_cuts_per_s=len(rec)/max(0.1,(t[-1]-t[0])),
                     game_top_speed=float(s.max()), game_mean_speed=float(s.mean())))
gf=pl.DataFrame(rows)
print("traces",gf.height,"players",gf["nfl_id"].n_unique())
agg=(gf.group_by("nfl_id").agg(
        pl.col("game_retention").median().alias("g_retention"),
        pl.col("game_cuts_per_s").mean().alias("g_cuts_per_s"),
        pl.col("game_top_speed").median().alias("g_top_speed"),
        pl.col("game_mean_speed").median().alias("g_mean_speed"),
        pl.len().alias("g_n_plays"),
        pl.col("n_cuts").sum().alias("g_n_cuts")).filter(pl.col("g_n_plays")>=20))
print("players >=20 traces:",agg.height)
agg.write_parquet(f"feat_game_{season}.parquet")
gf.write_parquet(f"game_traces_{season}.parquet")
print(agg.describe())
