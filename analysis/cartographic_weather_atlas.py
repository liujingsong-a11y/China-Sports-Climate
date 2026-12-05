"""Cartographic comparison on a real CARTO basemap, with common Loubar thresholds.
Source cells are already privacy-screened. No interpolation or invented locations.
"""
import sys, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
import contextily as cx
import requests, io, hashlib
from PIL import Image, ImageOps
import mercantile

OUT=Path(sys.argv[2]);OUT.mkdir(exist_ok=True,parents=True)
SRC=Path(sys.argv[1]);RES=int(sys.argv[3]) if len(sys.argv)>3 else 2000
COL=["#d73027","#fc8d34","#f6d548","#66b85b","#3678b5","#aeb7bb"]
CITIES=["Nanning","Nanjing"]; MODES=["rain","temperature"]
LABELS={"rain":["Dry (<0.1 mm)","Rain (≥5 mm)"],"temperature":["Lower temperature quartile","Upper temperature quartile"]}
def read(city,mode):
    name=f"{mode}_{city}_cycling_cells.csv" if RES==2000 and (SRC/f"{mode}_{city}_cycling_cells.csv").exists() else f"{mode}_{city}_{RES}_cells.csv"
    p=SRC/name
    if not p.exists():return None
    d=pd.read_csv(p)
    if len(d)<5:return None
    assert (d[["count0","count1"]]>=10).all().all() and np.allclose(d.difference_pp,100*(d.p1-d.p0))
    g=gpd.GeoDataFrame(d,geometry=[box(x*RES,y*RES,(x+1)*RES,(y+1)*RES) for x,y in zip(d.grid_x,d.grid_y)],crs=6933)
    return g

def loubar(v,maxlevels=5):
    # Threshold = tangent intercept of empirical Lorenz curve. Apply iteratively.
    # Pool paired weather conditions, so identical values always get identical levels.
    a=np.asarray(v,float); a=a[np.isfinite(a)&(a>0)]; cuts=[]
    for i in range(maxlevels):
        if len(a)<2 or np.allclose(a,a[0]):break
        a=np.sort(a); n=len(a); f=1-a.mean()/a.max()
        # Strictly above the empirical quantile at the tangent intercept.
        # Keep all ties in the same level; never force five classes.
        k=min(n-1,max(0,math.floor(n*f)))
        t=float(a[k])
        if not np.any(a>t): t=float(a[-2])
        if not np.any(a>t) or not np.any(a<=t):break
        cuts.append(t);a=a[a<=t]
    return cuts

def classify(a,cuts):
    return np.array([next((i for i,t in enumerate(cuts) if p>t),len(cuts)) for p in a])

def lorenz(a):
    a=np.sort(np.asarray(a,float)); return np.arange(len(a)+1)/len(a),np.r_[0,np.cumsum(a)/a.sum()]

def base_for(city,gs):
    # Project to Web Mercator only for display, while original cells are equal-area.
    g=gpd.GeoSeries(pd.concat([v.geometry for v in gs if v is not None]),crs=6933).to_crs(3857)
    x0,y0,x1,y1=g.total_bounds; w=max(x1-x0,y1-y0)*1.24; xx=(x0+x1)/2;yy=(y0+y1)/2
    bounds=(xx-w/2,yy-w/2,xx+w/2,yy+w/2)
    # Request a small bounded map mosaic from the public OSM tile service.
    # Cache and honor attribution; do not use Carto placeholder tiles.
    lo,la=mercantile.lnglat(bounds[0],bounds[1]); hi,ha=mercantile.lnglat(bounds[2],bounds[3])
    tiles=list(mercantile.tiles(lo,la,hi,ha,13))
    if not 1<=len(tiles)<=36:raise RuntimeError("Unexpected tile count")
    xlo=min(t.x for t in tiles); xhi=max(t.x for t in tiles)
    ylo=min(t.y for t in tiles); yhi=max(t.y for t in tiles)
    cache=OUT/"basemap_cache";cache.mkdir(exist_ok=True)
    mosaic=Image.new("RGB",((xhi-xlo+1)*256,(yhi-ylo+1)*256))
    receipt=[]
    sess=requests.Session()
    sess.headers.update({"User-Agent":"ChinaSportsClimateResearchAtlas/1.0 (+https://github.com/liujingsong-a11y/China-Sports-Climate)"})
    for t in tiles:
        u=f"https://tile.openstreetmap.org/{t.z}/{t.x}/{t.y}.png"
        p=cache/f"{t.z}_{t.x}_{t.y}.png"
        if not p.exists():
            r=sess.get(u,timeout=20); r.raise_for_status()
            if "image/png" not in r.headers.get("Content-Type",""):raise RuntimeError("Non-PNG tile")
            p.write_bytes(r.content)
        data=p.read_bytes();tile=Image.open(io.BytesIO(data)).convert("RGB")
        if tile.size!=(256,256):raise RuntimeError("Unexpected tile dimensions")
        # Muted but still legible geographic detail.
        gray=ImageOps.grayscale(tile).convert("RGB")
        tile=Image.blend(gray,Image.new("RGB",tile.size,"white"),.27)
        mosaic.paste(tile,((t.x-xlo)*256,(t.y-ylo)*256))
        receipt.append({"url":u,"sha256":hashlib.sha256(data).hexdigest()})
    west=mercantile.xy_bounds(mercantile.Tile(xlo,ylo,13))
    east=mercantile.xy_bounds(mercantile.Tile(xhi,yhi,13))
    extent=(west.left,east.right,east.bottom,west.top)
    img=np.asarray(mosaic)
    if np.std(img)<2:raise RuntimeError("Basemap has insufficient visual content")
    (OUT/f"basemap_{city}.json").write_text(json.dumps({"provider":"OpenStreetMap standard tiles, grayscale for display","bounds_3857":bounds,"extent_3857":extent,"tiles":receipt},indent=2))
    return bounds,img,extent

def draw():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.linewidth":.65,"pdf.fonttype":42,"svg.fonttype":"none"})
    data={(c,m):read(c,m) for c in CITIES for m in MODES}
    bases={c:base_for(c,[data[c,m] for m in MODES]) for c in CITIES if any(data[c,m] is not None for m in MODES)}
    summary=[]
    for mode in MODES:
        cities=[c for c in CITIES if data[c,mode] is not None]
        if not cities:continue
        fig=plt.figure(figsize=(7.2,2.73*len(cities)),facecolor="white")
        gspec=fig.add_gridspec(len(cities),3,left=.035,right=.98,bottom=.075,top=.94,wspace=.26,hspace=.23,width_ratios=[1,1,.78])
        for i,c in enumerate(cities):
            d=data[c,mode];bounds,img,extent=bases[c]; d=d.to_crs(3857)
            cuts=loubar(np.r_[d.p0,d.p1],4)
            for j in (0,1):
                ax=fig.add_subplot(gspec[i,j])
                ax.imshow(img,extent=extent,interpolation="bilinear",zorder=0)
                cls=classify(d[f"p{j}"],cuts)
                for k in sorted(set(cls)):
                    d[cls==k].plot(ax=ax,color=COL[k],edgecolor="white",linewidth=.45,alpha=.65,zorder=2)
                ax.set_xlim(bounds[0],bounds[2]);ax.set_ylim(bounds[1],bounds[3]);ax.set_aspect("equal");ax.axis("off")
                ax.text(0,1.025,chr(97+3*i+j),transform=ax.transAxes,fontweight="bold",fontsize=10)
                ax.text(.11,1.025,LABELS[mode][j],transform=ax.transAxes,fontsize=8)
                ax.text(.035,.96,c,transform=ax.transAxes,va="top",fontweight="bold",bbox=dict(facecolor="white",alpha=.9,edgecolor="none",pad=2))
                # Scale bar: local ground approximation in Web Mercator.
                lon,lat=gpd.GeoSeries([d.geometry.union_all().centroid],crs=3857).to_crs(4326).iloc[0].coords[0]
                length=2000/math.cos(math.radians(lat))
                x=bounds[0]+.055*(bounds[2]-bounds[0]);y=bounds[1]+.055*(bounds[3]-bounds[1])
                ax.plot([x,x+length],[y,y],color="#333333",lw=1.5)
                ax.text(x+length/2,y+.012*(bounds[3]-bounds[1]),"2 km",ha="center",fontsize=6,bbox=dict(facecolor="white",alpha=.8,edgecolor="none",pad=.3))
                ax.text(.99,.012,"© OpenStreetMap contributors",transform=ax.transAxes,ha="right",fontsize=3.5,color="#444444",bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=.3))
            ax=fig.add_subplot(gspec[i,2]);ax.plot([0,1],[0,1],ls="--",lw=.65,color="#aaaaaa")
            for j,color in [(0,"#3779ad"),(1,"#d75a3e")]:
                x,y=lorenz(d[f"p{j}"]);ax.plot(x,y,color=color,lw=1.4,label=LABELS[mode][j])
            ax.set(xlim=(0,1),ylim=(0,1),xlabel="Supported cells (fraction)",ylabel="Cumulative occupancy")
            ax.set_aspect("equal");ax.spines[["right","top"]].set_visible(False)
            ax.text(0,1.04,chr(99+3*i),transform=ax.transAxes,fontweight="bold",fontsize=10)
            line_legend=ax.legend(handles=[Line2D([0],[0],color="#3779ad",lw=1.4,label="Dry / lower"),Line2D([0],[0],color="#d75a3e",lw=1.4,label="Rain / upper")],loc="lower right",frameon=False,fontsize=5.7); ax.add_artist(line_legend)
            # Different city-specific thresholds are printed in a small map key and saved numerically.
            handles=[Patch(facecolor=COL[k],label=f">{100*t:.1f}%" if k==0 else f"{100*t:.1f}–{100*cuts[k-1]:.1f}%") for k,t in enumerate(cuts)]
            handles.append(Patch(facecolor=COL[len(cuts)],label=f"≤{100*cuts[-1]:.1f}%" if cuts else "All"))
            ax.legend(handles=handles,loc="upper left",fontsize=6,frameon=False,handlelength=1)
            summary.append(dict(city=c,mode=mode,resolution_m=RES,n_cells=len(d),cuts=cuts))
        for ext in ("png","pdf","svg"):fig.savefig(OUT/f"{mode}_{RES}m.{ext}",dpi=600)
        plt.close(fig)
    (OUT/f"thresholds_{RES}m.json").write_text(json.dumps(summary,indent=2))
    if not summary:raise RuntimeError("No map met the minimum five-cell threshold")
if __name__=="__main__":draw()
