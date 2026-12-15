import streamlit as st, pandas as pd, plotly.express as px
import core

st.set_page_config(page_title="Nusantara Trip Lab", page_icon="🌴", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(120deg,#0E9AA7 0%,#3DA5D9 50%,#E4572E 100%);padding:28px 34px;border-radius:20px;color:#fff;margin-bottom:14px}
.hero h1{margin:0;font-size:2.3rem;color:#fff}.hero p{margin:4px 0 0;opacity:.95;font-size:1.05rem}
.card{background:#fff;border-radius:16px;padding:16px 18px;border-left:7px solid #0E9AA7;box-shadow:0 2px 10px #0001;margin-bottom:10px}
.card h4{margin:0 0 4px}.persona{background:#17324D;color:#fff;border-radius:18px;padding:20px 24px}
.persona h2{color:#FFD166;margin:0}.small{opacity:.8;font-size:.9rem}
</style>""", unsafe_allow_html=True)

@st.cache_data
def get_df(): return core.load()
@st.cache_resource(show_spinner="🌴 Warming up the models (first load only, ~30s)…")
def get_models():
    d = get_df(); return core.train_classifiers(d), core.train_regressors(d), core.Recommender(d)

df = get_df()
(cls_res, clfs, best_c, cm, base), (reg_res, regs, best_r), rec = get_models()
PERSONA = {"Couples": ("💞", "Romantic Wanderer", "sunsets, scenic spots & slow mornings"),
           "Family": ("👨‍👩‍👧", "Memory Maker", "easy-going places the whole crew will love"),
           "Friends": ("🎒", "Squad Explorer", "adventure, photos & shared stories"),
           "Solo": ("🧭", "Free Spirit", "culture, nature & your own pace"),
           "Business": ("💼", "Bleisure Pro", "quick, high-reward escapes between meetings")}
st.markdown("""<div class="hero"><h1>🌴 Nusantara Trip Lab</h1>
<p>Bali · Malang · Yogyakarta — discover your travel persona, get matched attractions, and explore what 52,930 visits reveal.</p></div>""", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["🧭 Trip Matcher", "📊 Insight Atlas", "🧪 Model Lab"])

# ---------------- TAB 1: predictor + recommender ----------------
with tab1:
    L, R = st.columns([1, 1.4], gap="large")
    with L:
        st.subheader("Tell us about your trip")
        month = st.select_slider("Travel month", options=list(range(1, 13)), value=7, format_func=lambda m: core.MONTHS[m - 1])
        year = st.slider("Travel year", 2013, 2025, 2019)
        names = dict(zip(rec.items.Attraction, rec.items.AttractionId))
        liked_n = st.multiselect("Places you've loved before (any of the 30)", list(names), max_selections=6)
        types = st.multiselect("Vibes you enjoy", sorted(rec.items.AttractionType.unique()))
        rating = st.slider("How easily do you give 5 stars?", 1, 5, 4)
        override = st.selectbox("Already know who you're travelling with?", ["Let the AI guess"] + core.MODES)
        go = st.button("✨ Match my trip", type="primary", width="stretch")
    with R:
        if go:
            liked = [names[n] for n in liked_n]
            proba = core.predict_mode_proba(clfs[best_c], rec.items, liked, month, year, rating)
            mode = proba.idxmax() if override == "Let the AI guess" else override
            e, title, blurb = PERSONA[mode]
            st.markdown(f'<div class="persona"><span class="small">YOUR TRAVEL PERSONA</span><h2>{e} {title}</h2>'
                        f'<div>Likely travelling as <b>{mode}</b> — you\'ll love {blurb}.</div></div>', unsafe_allow_html=True)
            pf = proba.mul(100).round(1).reset_index(); pf.columns = ["Mode", "Probability %"]
            st.plotly_chart(px.bar(pf, x="Probability %", y="Mode", orientation="h", color="Mode", height=230,
                                   color_discrete_sequence=px.colors.qualitative.Safe).update_layout(showlegend=False, margin=dict(t=10, b=0)),
                            width="stretch")
            top = rec.recommend(liked, types, mode, k=5)
            top["Pred"] = core.predict_rating(regs[best_r], rec.items, top.AttractionId.tolist(), mode, month, year)
            st.subheader(f"Top 5 for a {core.MONTHS[month-1]} {mode.lower()} trip")
            for i, r in top.iterrows():
                st.markdown(f'<div class="card"><h4>#{i+1} {r.Attraction} <span class="small">· {r.AttractionType} · {r.Destination}</span></h4>'
                            f'{"★"*round(r.Pred)}{"☆"*(5-round(r.Pred))} predicted {r.Pred:.1f}/5 &nbsp;|&nbsp; match <b>{int(r.Match)}%</b><br>'
                            f'<span class="small">💡 {r.Why}</span></div>', unsafe_allow_html=True)
        else:
            st.info("👈 Pick a month, a few places or vibes you like, and hit **Match my trip**.")

# ---------------- TAB 2: EDA dashboard ----------------
with tab2:
    c1, c2 = st.columns([2, 1])
    yr = c1.slider("Years", int(df.VisitYear.min()), int(df.VisitYear.max()), (2013, 2019))
    dest = c2.multiselect("Destination", sorted(df.Destination.unique()), default=sorted(df.Destination.unique()))
    f = df[df.VisitYear.between(*yr) & df.Destination.isin(dest)]
    k = st.columns(4)
    k[0].metric("Visits", f"{len(f):,}"); k[1].metric("Travellers", f"{f.UserId.nunique():,}")
    k[2].metric("Avg rating", f"{f.Rating.mean():.2f} ⭐"); k[3].metric("Peak month", core.MONTHS[f.VisitMonth.value_counts().idxmax() - 1])
    a, b = st.columns(2)
    a.plotly_chart(px.pie(f, names="VisitMode", hole=.55, title="Who travels? (visit mode)", color_discrete_sequence=px.colors.qualitative.Safe), width="stretch")
    t = f.groupby("AttractionType").Rating.agg(["mean", "count"]).reset_index().sort_values("mean")
    b.plotly_chart(px.bar(t, x="mean", y="AttractionType", color="count", orientation="h", title="Avg rating by attraction type (colour = visits)",
                          range_x=[3.5, 5], color_continuous_scale="Sunset"), width="stretch")
    a, b = st.columns(2)
    hm = pd.crosstab(f.Destination, f.VisitMonth, normalize="index").mul(100).round(1); hm.columns = core.MONTHS
    a.plotly_chart(px.imshow(hm, text_auto=True, color_continuous_scale="YlOrRd", title="Seasonality: % of each destination's visits by month"), width="stretch")
    y = df.groupby("VisitYear").size().reset_index(name="Visits")
    b.plotly_chart(px.area(y, x="VisitYear", y="Visits", title="Visits by year — note the 2020 COVID collapse").update_traces(line_color="#E4572E"), width="stretch")
    a, b = st.columns(2)
    mt = pd.crosstab(f.AttractionType, f.VisitMode, normalize="index").mul(100).round(0)
    a.plotly_chart(px.imshow(mt, text_auto=True, color_continuous_scale="Teal", title="Who visits what? (% of each type's visitors)"), width="stretch")
    top = f.groupby("Attraction").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).nlargest(10, "Visits").reset_index()
    b.plotly_chart(px.bar(top.sort_values("Visits"), x="Visits", y="Attraction", color="Rating", orientation="h", title="Top 10 attractions",
                          color_continuous_scale="Sunset"), width="stretch")
    geo = f.groupby("Destination").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
    geo["lat"] = geo.Destination.map({"Bali": -8.41, "Malang (East Java)": -7.98, "Yogyakarta": -7.80})
    geo["lon"] = geo.Destination.map({"Bali": 115.19, "Malang (East Java)": 112.63, "Yogyakarta": 110.36})
    st.plotly_chart(px.scatter_geo(geo, lat="lat", lon="lon", size="Visits", color="Rating", hover_name="Destination", color_continuous_scale="Sunset",
                                   title="Destination hotspots").update_geos(fitbounds="locations", showcountries=True, showland=True, landcolor="#FDEBD0"), width="stretch")

# ---------------- TAB 3: model lab ----------------
with tab3:
    st.subheader("Visit-mode classifier")
    a, b = st.columns([1.2, 1])
    a.dataframe(cls_res.round(3), hide_index=True, width="stretch")
    a.caption(f"Best by macro-F1: **{best_c}**. Majority-class baseline accuracy = {base:.1%}; we optimise macro-F1 (balanced weights) so small classes like Business aren't ignored.")
    b.plotly_chart(px.imshow(cm.round(2), x=core.MODES, y=core.MODES, text_auto=True, color_continuous_scale="Teal",
                             labels=dict(x="Predicted", y="Actual"), title=f"{best_c} — recall per class"), width="stretch")
    st.subheader("Rating regressor")
    a, b = st.columns([1.2, 1])
    a.dataframe(reg_res.round(3), hide_index=True, width="stretch")
    b.plotly_chart(px.bar(reg_res, x="Model", y="RMSE", color="Model", title="RMSE (lower is better)").update_layout(showlegend=False), width="stretch")
    st.subheader("Recommender")
    st.markdown("Hybrid score = **30% collaborative** (item-item cosine on mean-centred ratings) + **30% content** (type/destination) + **20% quality** (Bayesian avg rating) + **20% visit-mode fit**. "
                "Offline leave-one-out hit-rate@5 and the full evaluation are in the EDA notebook.")
    st.warning("The User table (continent/country/city per traveller) wasn't in the data, so models use attraction + time features only. Adding user geography is the biggest upgrade path.")
