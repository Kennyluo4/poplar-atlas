"""Specimen-specific serial sections for the BioPoplar atlas."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
DATA = ASSETS / "serial_sections.csv.gz"
OFFLINE = ASSETS / "Serial_sections_interactive.html"
ORGANS = {"Shoot apex": "sam", "Axillary bud": "bud"}
MARKERS = {
    "PtXaAlbH.10G030700": "KNAT2", "PtXaAlbH.10G060600": "KCS2",
    "PtXaTreH.02G052300": "PDF1", "PtXaTreH.01G212400": "CER5",
    "PtXaTreH.01G204900": "PCNA2", "PtXaAlbH.01G152100": "CYCA2;3",
    "PtXaAlbH.10G130200": "MYB38", "PtXaTreH.10G136900": "MYB38",
    "PtXaTreH.10G194200": "SMR1", "PtXaAlbH.10G187700": "SMR1",
    "PtXaAlbH.10G166200": "MATL16", "PtXaTreH.10G173100": "MATL16",
    "PtXaTreH.01G106100": "PXY", "PtXaAlbH.01G031600": "4CL1",
}
DOMAIN_COLORS = {"Cortex":"#B89951", "Epidermis":"#35795C", "Leaf primordium":"#B27CB3",
                 "Meristem":"#BC415C", "Vasculature":"#397BA3", "Pith":"#9A877C",
                 "Bud primordium":"#B27CB3", "Bud procambium":"#BC415C", "Bud scale":"#9A877C",
                 "Phloem":"#EC9567", "Xylem":"#617EB6"}
CLUSTER_COLORS = ["#396B85","#F18C55","#3A9766","#B95575","#8071A9","#AE8552","#459C9E",
                  "#93963F","#B3789F","#8DA7B6","#955A45","#79885E","#5D6293","#BD9F79","#767676"]
SCALE = [[0,"#D8DBDA"],[.12,"#C3D5CD"],[.35,"#82B8A2"],[.65,"#357C68"],[1,"#123D32"]]


def gene_label(gene):
    symbol = MARKERS.get(gene.split(".v5")[0])
    return f"{symbol} · {gene}" if symbol else gene


@st.cache_data(show_spinner=False)
def coordinates():
    return pd.read_csv(DATA, dtype={"cluster":str})


@st.cache_data(show_spinner=False)
def ranked_genes(organ):
    catalog = pd.read_csv(ASSETS / "serial_gene_catalog.csv.gz")
    return catalog.loc[(catalog.organ == organ) & (catalog["rank"] <= 2000), "gene"].tolist()


def draw(frame, mode, gene, ceiling, palette, specimen, planes):
    fig = go.Figure()
    if mode == "Gene expression":
        groups = [(gene_label(gene),frame.sort_values("value"))]
    else:
        groups = frame.groupby("domain" if mode == "Tissue domain" else "cluster",sort=True)
    for name, part in groups:
        marker = {"size":3.3,"opacity":.96}
        hover = "%{text}<br>%{customdata[0]} · %{customdata[1]}<br>Cluster %{customdata[2]}"
        if mode == "Gene expression":
            marker.update(color=part.value, colorscale=SCALE,cmin=0,cmax=max(ceiling,.001),
                          showscale=True,colorbar={"title":"SCT expression","thickness":12})
            hover += "<br>SCT expression %{marker.color:.2f}"
        else:
            marker["color"] = palette[name]
        fig.add_trace(go.Scatter3d(x=part.x,y=part.y,z=part.plane,mode="markers",name=str(name),
                                   marker=marker,text=part.spot_id,customdata=part[["section","domain","cluster"]],
                                   hovertemplate=hover+"<extra></extra>"))
    fig.update_layout(height=590,margin=dict(l=0,r=0,b=0,t=8),showlegend=mode!="Gene expression",
                      scene=dict(xaxis_title="X (spot pitches)",yaxis_title="Y (spot pitches)",
                                 zaxis=dict(title="Section order",tickvals=planes,range=[min(planes)-.4,max(planes)+.4]),
                                 aspectmode="manual",aspectratio=dict(x=1,y=1,z=.75)),
                      uirevision=specimen,legend=dict(orientation="h"))
    # Equal physical scaling within the plane; vertical spacing is illustrative.
    return fig


def show_serial_sections(adata, tissue):
    stack = coordinates()
    organ = ORGANS[tissue]
    stack = stack[stack.organ==organ]
    idx = adata.obs_names.get_indexer(stack.spot_id)
    if (idx<0).any() or not adata.obs_names.is_unique:
        st.error("The registered spot IDs do not match this expression dataset.")
        return
    controls, display = st.columns([1,2.6],gap="large")
    with controls:
        specimen = st.selectbox("Plant",stack.specimen.unique(),key=f"serial_plant_{organ}")
        all_spots = stack[stack.specimen==specimen]
        planes = sorted(all_spots.plane.unique().tolist())
        visible = st.multiselect("Visible sections",all_spots.section.unique(),
                                 default=all_spots.section.unique(),key=f"serial_sections_{specimen}")
        mode = st.radio("Colour by",["Tissue domain","Cluster","Gene expression"],key="serial_mode")
        gene = None; ceiling = 0; palette = DOMAIN_COLORS
        if mode=="Gene expression":
            first = [gene_id for gene_id in ranked_genes(organ) if gene_id in adata.var_names]
            featured = set(first)
            names = first + sorted(gene_id for gene_id in adata.var_names if gene_id not in featured)
            st.caption(f"Search all {len(names):,} atlas genes. The first {len(first):,} are ranked by mean SCT expression across retained spots in this organ.")
            gene = st.selectbox("Search gene ID or marker name",names,
                                format_func=gene_label,key=f"serial_gene_{organ}")
        elif mode=="Cluster":
            palette={c:CLUSTER_COLORS[i%len(CLUSTER_COLORS)] for i,c in enumerate(sorted(stack.cluster.unique()))}
        st.caption("Section order is provisional. Vertical spacing is illustrative. Rotate or zoom to inspect a section.")
        if organ=="bud":
            st.caption("These sections share plant P3. Their assignment to a single bud is provisional.")
        st.download_button("Download offline 3D viewer", data=OFFLINE.read_bytes,
                           file_name=OFFLINE.name, mime="text/html", on_click="ignore",
                           help="Includes the top 2,000 genes per organ by mean expression and the named markers.")
    with display:
        if not visible:
            st.info("Select a section to view.");return
        data=all_spots[all_spots.section.isin(visible)].copy()
        if gene:
            vec=adata[:,gene].X
            vals=np.asarray(vec.toarray() if hasattr(vec,"toarray") else vec).ravel()[idx]
            lookup=pd.Series(vals,index=stack.spot_id)
            data["value"]=lookup.loc[data.spot_id].to_numpy()
            ceiling=float(np.max(vals))
            if not (data.value>0).any():
                st.caption("No expression above the atlas export threshold in the selected sections.")
        fig=draw(data,mode,gene,ceiling,palette,specimen,planes)
        extent=max(np.ptp(all_spots.x),np.ptp(all_spots.y))*1.06
        for axis in ("x","y"):
            center=(all_spots[axis].max()+all_spots[axis].min())/2
            fig.update_layout(**{"scene_"+axis+"axis_range":[center-extent/2,center+extent/2]})
        st.plotly_chart(fig,width="stretch",key="serial_chart")
        st.caption(f"{len(data):,} measured spots · {len(visible)} sections. Expression uses the same processed SCT matrix as the 2D explorer.")
        if len(stack) < adata.n_obs:
            st.caption(f"The 3D stacks include {len(stack):,} of the {adata.n_obs:,} spots in this organ’s expression export after filtering for at least 50 genes and 50 UMIs per spot.")
