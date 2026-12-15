import html, random
import streamlit as st, pandas as pd, plotly.express as px
import core

st.set_page_config(page_title="Nusantara Trip Lab", page_icon="🌴", layout="wide")
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#2EC4B6", "#FF7A59", "#FFD166", "#4CC9F0", "#B388EB", "#06D6A0"]
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
html,body,[class*="css"]{font-family:'Poppins',sans-serif}
.stApp{background:radial-gradient(circle at 12% 0%,#133a63 0%,#0B1426 42%,#070D1A 100%)}
.hero{background:linear-gradient(120deg,#0b7285,#3b5bdb,#c2255c,#f08c00);background-size:300% 300%;animation:g 14s ease infinite;
 padding:30px 36px;border-radius:24px;color:#fff;margin-bottom:16px;box-shadow:0 12px 40px #3b5bdb55;border:1px solid #ffffff30}
@keyframes g{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
.hero h1{margin:0;font-size:2.5rem;font-weight:800;color:#fff}.hero p{margin:6px 0 0;font-size:1.05rem;opacity:.95}
.chip{display:inline-block;background:#ffffff26;border:1px solid #ffffff33;border-radius:20px;padding:4px 14px;margin:10px 8px 0 0;font-size:.85rem;font-weight:600}
[data-testid="stMetric"]{background:linear-gradient(145deg,#16264a,#101c36);border-radius:16px;padding:12px 16px;border:1px solid #ffffff1a;border-top:4px solid #2EC4B6;box-shadow:0 6px 20px #0006}
.stTabs [data-baseweb="tab"]{font-weight:600;font-size:1.05rem}
.card{background:linear-gradient(145deg,#16264a,#101c36);border:1px solid #ffffff1a;border-left:6px solid #2EC4B6;border-radius:18px;padding:14px 18px;margin-bottom:12px;box-shadow:0 6px 20px #0006;transition:.2s;color:#EAF2FF}
.card:hover{transform:translateY(-3px);border-left-color:#FFD166;box-shadow:0 10px 28px #2EC4B633}.card h4{margin:0 0 4px;font-weight:600;color:#fff}
.pill{display:inline-block;background:#2EC4B622;color:#7ff3e6;border:1px solid #2EC4B655;border-radius:12px;padding:2px 10px;font-size:.78rem;margin-right:6px}
.small{opacity:.78;font-size:.88rem}.persona{color:#fff;border-radius:22px;padding:22px 26px;box-shadow:0 10px 30px #0008;margin-bottom:12px;border:1px solid #ffffff30}
.persona h2{color:#fff;margin:2px 0 4px;font-weight:800}
</style>""", unsafe_allow_html=True)

def show(fig, h=None):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_family="Poppins", font_color="#EAF2FF", height=h, margin=dict(t=50, b=10, l=10, r=10))
    if any("geo" in t.type or t.type == "choropleth" for t in fig.data):
        fig.update_geos(bgcolor="rgba(0,0,0,0)", showland=True, landcolor="#1B2A49", showcountries=True, countrycolor="#33466F", showocean=False, showframe=False, showcoastlines=False)
    st.plotly_chart(fig, width="stretch")

@st.cache_data
def get_df(): return core.load()
@st.cache_data
def get_world(): return core.load_world()
@st.cache_resource(show_spinner="🌴 Warming up the models (first load only, ~30s)…")
def get_models():
    d = get_df(); return core.train_classifiers(d), core.train_regressors(d), core.Recommender(d)

df, world = get_df(), get_world()
(cls_res, clfs, best_c, cm, base), (reg_res, regs, best_r), rec = get_models()
v_rating, v_lift = core.vibe_stats(df)
PERSONA = {"Couples": ("💞", "Romantic Wanderer", "sunsets, scenic spots & slow mornings", "linear-gradient(135deg,#E4572E,#FF8FA3)"),
           "Family": ("👨‍👩‍👧", "Memory Maker", "easy-going places the whole crew will love", "linear-gradient(135deg,#0E9AA7,#5ED3C3)"),
           "Friends": ("🎒", "Squad Explorer", "adventure, photos & shared stories", "linear-gradient(135deg,#6A4C93,#3DA5D9)"),
           "Solo": ("🧭", "Free Spirit", "culture, nature & your own pace", "linear-gradient(135deg,#17324D,#0E9AA7)"),
           "Business": ("💼", "Bleisure Pro", "quick, high-reward escapes between meetings", "linear-gradient(135deg,#2B2D42,#8D99AE)")}
TYPE_E = {"Beaches": "🏖️", "Ancient Ruins": "🏛️", "Ballets": "🩰", "Caverns & Caves": "🦇", "Flea & Street Markets": "🛍️", "Historic Sites": "🏰",
          "History Museums": "🖼️", "National Parks": "🌲", "Nature & Wildlife Areas": "🦜", "Neighborhoods": "🏘️", "Points of Interest & Landmarks": "📸",
          "Religious Sites": "🛕", "Spas": "💆", "Speciality Museums": "🎨", "Volcanos": "🌋", "Water Parks": "🎢", "Waterfalls": "💦"}
VIBE_E = {"Beach": "🏖️", "Museum": "🖼️", "Temple": "🛕", "Market": "🛍️", "Park": "🌲"}
MODE_E = {"Business": "💼", "Couples": "💞", "Family": "👨‍👩‍👧", "Friends": "🎒", "Solo": "🧭"}

st.markdown(f"""<div class="hero"><h1>🌴 Nusantara Trip Lab</h1>
<p>Find your travel persona, get matched attractions, and explore the world — powered by real traveller data.</p>
<span class="chip">🧳 {len(df):,} rated visits</span><span class="chip">📍 {len(world):,} attractions</span>
<span class="chip">🌍 {world.Country.nunique()} countries</span><span class="chip">🤖 3 ML models</span></div>""", unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs(["🧭 Trip Matcher", "🌍 World Explorer", "📊 Insight Atlas", "🧪 Model Lab"])

# ---------------- TAB 1: persona + recommender ----------------
with tab1:
    L, R = st.columns([1, 1.4], gap="large")
    with L:
        st.subheader("Tell us about your trip")
        month = st.select_slider("Travel month", options=list(range(1, 13)), value=7, format_func=lambda m: core.MONTHS[m - 1])
        year = st.slider("Travel year", 2013, 2025, 2019)
        names = dict(zip(rec.items.Attraction, rec.items.AttractionId))
        liked_n = st.multiselect("Places you've loved (Bali · Malang · Yogyakarta)", list(names), max_selections=6)
        types = st.multiselect("Vibes you enjoy", sorted(rec.items.AttractionType.unique()), format_func=lambda t: f"{TYPE_E.get(t,'📍')} {t}")
        rating = st.slider("How easily do you give 5 stars?", 1, 5, 4)
        override = st.selectbox("Already know who you're travelling with?", ["Let the AI guess"] + core.MODES)
        go = st.button("✨ Match my trip", type="primary", width="stretch")
    with R:
        if go:
            liked = [names[n] for n in liked_n]
            proba = core.predict_mode_proba(clfs[best_c], rec.items, liked, month, year, rating)
            mode = proba.idxmax() if override == "Let the AI guess" else override
            e, title, blurb, grad = PERSONA[mode]
            bars = "".join(f'<div style="margin:7px 0"><div style="display:flex;justify-content:space-between;font-size:.9rem"><span>{MODE_E[m]} {m}</span><b>{p*100:.0f}%</b></div>'
                           f'<div style="background:#ffffff40;border-radius:8px"><div style="width:{p*100:.0f}%;background:#FFD166;height:9px;border-radius:8px"></div></div></div>' for m, p in proba.items())
            st.markdown(f'<div class="persona" style="background:{grad}"><span class="small">YOUR TRAVEL PERSONA</span><h2>{e} {title}</h2>'
                        f'<div>Likely travelling as <b>{mode}</b> — you\'ll love {blurb}.</div><div style="margin-top:12px">{bars}</div></div>', unsafe_allow_html=True)
            top = rec.recommend(liked, types, mode, k=5)
            top["Pred"] = core.predict_rating(regs[best_r], rec.items, top.AttractionId.tolist(), mode, month, year)
            st.subheader(f"Top 5 for a {core.MONTHS[month-1]} {mode.lower()} trip")
            for i, r in top.iterrows():
                st.markdown(f'<div class="card"><div style="display:flex;gap:16px;align-items:center"><div style="font-size:2.4rem">{TYPE_E.get(r.AttractionType,"📍")}</div>'
                            f'<div style="flex:1"><h4>#{i+1} {html.escape(r.Attraction)}</h4><span class="pill">{r.AttractionType}</span><span class="pill">📍 {r.Destination}</span>'
                            f'<div style="margin-top:6px;color:#FFD166;letter-spacing:2px">{"★"*round(r.Pred)}{"☆"*(5-round(r.Pred))} <span class="small" style="color:#EAF2FF;letter-spacing:0">{r.Pred:.1f}/5 predicted</span></div>'
                            f'<div class="small">💡 {r.Why}</div></div><div style="text-align:center"><div style="font-size:1.7rem;font-weight:800;color:#2EC4B6">{int(r.Match)}%</div><div class="small">match</div></div></div></div>', unsafe_allow_html=True)
        else:
            st.info("👈 Pick a month, a few places or vibes you like, and hit **Match my trip** to reveal your travel persona.")
            cols = st.columns(5)
            for c, (m, (e, t, *_)) in zip(cols, PERSONA.items()):
                c.markdown(f'<div class="card" style="text-align:center;border-left:0;border-top:6px solid #FF7A59"><div style="font-size:2rem">{e}</div><b>{t}</b><div class="small">{m}</div></div>', unsafe_allow_html=True)

# ---------------- TAB 2: world explorer ----------------
with tab2:
    st.subheader("Where should you go next?")
    a, b, c = st.columns(3)
    conts = a.multiselect("Continent (blank = all)", sorted(world.Continent.unique()))
    vibes = b.multiselect("Vibe", core.VIBES, default=["Beach"], format_func=lambda v: f"{VIBE_E[v]} {v}")
    wmode = c.selectbox("Travelling as", core.MODES, index=1, key="wm")
    f = world[world.Vibe.isin(vibes)]
    if conts: f = f[f.Continent.isin(conts)]
    if not len(f):
        st.info("Pick at least one vibe 👆")
    else:
        k = st.columns(max(len(vibes), 1))
        for col, v in zip(k, vibes):
            col.metric(f"{VIBE_E[v]} {v} — expected rating", f"{v_rating[v]:.2f} ⭐", f"{(v_lift.loc[v, wmode]-1)*100:+.0f}% {wmode.lower()} fit")
        agg = f.groupby(["Country", "Continent"]).size().reset_index(name="Spots")
        show(px.choropleth(agg, locations="Country", locationmode="country names", color="Spots", hover_name="Country", hover_data=["Continent"],
                           color_continuous_scale="Sunset", projection="natural earth", title=f"{len(f):,} matching attractions in {len(agg)} countries"), 430)
        st.markdown("#### 🏆 Top destinations for your vibe")
        cols = st.columns(3)
        for i, r in agg.nlargest(6, "Spots").reset_index(drop=True).iterrows():
            sp = "".join(f"<li>{VIBE_E[x.Vibe]} {html.escape(x.Attraction)}</li>" for x in f[f.Country == r.Country].head(3).itertuples())
            cols[i % 3].markdown(f'<div class="card"><h4>🌍 {html.escape(r.Country)}</h4><span class="pill">{r.Continent}</span><span class="pill">{r.Spots} spots</span><ul class="small" style="margin:8px 0 0 -18px">{sp}</ul></div>', unsafe_allow_html=True)
        if st.button("🎲 Surprise me!"):
            p = f.sample(1).iloc[0]
            st.balloons()
            st.markdown(f'<div class="persona" style="background:linear-gradient(135deg,#E4572E,#FFB703)"><span class="small">YOUR SURPRISE</span><h2>{VIBE_E[p.Vibe]} {html.escape(p.Attraction)}</h2>'
                        f'<div>📍 {html.escape(str(p.City))}, {html.escape(p.Country)} · {p.Continent} · expected rating ~{v_rating[p.Vibe]:.1f} ⭐</div></div>', unsafe_allow_html=True)
    st.caption("Only 30 attractions (Indonesia) have traveller ratings. The other attractions are unrated, so their expected rating and mode fit come from the average of their vibe in the rated data.")

# ---------------- TAB 3: EDA dashboard ----------------
with tab3:
    c1, c2 = st.columns([2, 1])
    yr = c1.slider("Years", int(df.VisitYear.min()), int(df.VisitYear.max()), (2013, 2019))
    dest = c2.multiselect("Destination", sorted(df.Destination.unique()), default=sorted(df.Destination.unique()))
    f = df[df.VisitYear.between(*yr) & df.Destination.isin(dest)]
    k = st.columns(4)
    k[0].metric("Visits", f"{len(f):,}"); k[1].metric("Travellers", f"{f.UserId.nunique():,}")
    k[2].metric("Avg rating", f"{f.Rating.mean():.2f} ⭐"); k[3].metric("Peak month", core.MONTHS[f.VisitMonth.value_counts().idxmax() - 1])
    a, b = st.columns(2)
    with a: show(px.pie(f, names="VisitMode", hole=.55, title="Who travels? (visit mode)"), 380)
    t = f.groupby("AttractionType").Rating.agg(["mean", "count"]).reset_index().sort_values("mean")
    with b: show(px.bar(t, x="mean", y="AttractionType", color="count", orientation="h", title="Avg rating by type (colour = visits)", range_x=[3.5, 5], color_continuous_scale="Sunset"), 380)
    a, b = st.columns(2)
    hm = pd.crosstab(f.Destination, f.VisitMonth, normalize="index").mul(100).round(1); hm.columns = core.MONTHS
    with a: show(px.imshow(hm, text_auto=True, color_continuous_scale="YlOrRd", title="Seasonality: % of visits by month"), 330)
    y = df.groupby("VisitYear").size().reset_index(name="Visits")
    with b: show(px.area(y, x="VisitYear", y="Visits", title="Visits by year (2020 COVID collapse)").update_traces(line_color="#FF7A59"), 330)
    a, b = st.columns(2)
    mt = pd.crosstab(f.AttractionType, f.VisitMode, normalize="index").mul(100).round(0)
    with a: show(px.imshow(mt, text_auto=True, color_continuous_scale="Teal", title="Who visits what? (% of each type)"), 460)
    top = f.groupby("Attraction").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).nlargest(10, "Visits").reset_index()
    with b: show(px.bar(top.sort_values("Visits"), x="Visits", y="Attraction", color="Rating", orientation="h", title="Top 10 attractions", color_continuous_scale="Sunset"), 460)
    geo = f.groupby("Destination").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
    geo["lat"] = geo.Destination.map({"Bali": -8.41, "Malang (East Java)": -7.98, "Yogyakarta": -7.80})
    geo["lon"] = geo.Destination.map({"Bali": 115.19, "Malang (East Java)": 112.63, "Yogyakarta": 110.36})
    show(px.scatter_geo(geo, lat="lat", lon="lon", size="Visits", color="Rating", hover_name="Destination", color_continuous_scale="Sunset", title="Destination hotspots")
         .update_geos(fitbounds="locations"), 380)

# ---------------- TAB 4: model lab ----------------
with tab4:
    st.subheader("Visit-mode classifier")
    a, b = st.columns([1.2, 1])
    a.dataframe(cls_res.round(3), hide_index=True, width="stretch")
    a.caption(f"Best by macro-F1: **{best_c}**. Majority-class baseline accuracy = {base:.1%}; balanced class weights keep small classes like Business from being ignored.")
    with b: show(px.imshow(cm.round(2), x=core.MODES, y=core.MODES, text_auto=True, color_continuous_scale="Teal", labels=dict(x="Predicted", y="Actual"), title=f"{best_c} — recall per class"), 380)
    st.subheader("Rating regressor")
    a, b = st.columns([1.2, 1])
    a.dataframe(reg_res.round(3), hide_index=True, width="stretch")
    with b: show(px.bar(reg_res, x="Model", y="RMSE", color="Model", title="RMSE (lower is better)").update_layout(showlegend=False), 330)
    st.subheader("Recommender")
    st.markdown("Hybrid score = **30% collaborative** (item-item cosine on mean-centred ratings) + **30% content** (type/destination) + **20% quality** (Bayesian avg rating) + **20% visit-mode fit**. "
                "Offline leave-one-out hit-rate@5 is **26% vs 13%** for a popularity list — see the EDA notebook.")
    st.warning("No User table (traveller country/continent) was supplied, so models use attraction + time features only — the biggest upgrade path.")
