"""
Phase 6: Streamlit Dashboard
Pages: Overview, Model Metrics, Feature Importance, Group Stage, Knockout, Champion Odds, Team Comparison
"""
import streamlit as st
import pandas as pd
import numpy as np
import json, pickle, os
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="World Cup 2026 Prediction Dashboard", layout="wide")

BASE = "File Path"
OUTPUT = os.path.join(BASE, "output")
MODELS_DIR = os.path.join(OUTPUT, "models")

@st.cache_data
def load_data():
    data = {}
    data["registry"] = pd.read_excel(os.path.join(OUTPUT, "WorldCup_Player_Registry.xlsx"))
    data["dataset"] = pd.read_parquet(os.path.join(OUTPUT, "training_dataset_v2.parquet"))
    data["group_pred"] = pd.read_excel(os.path.join(OUTPUT, "group_predictions.xlsx"))
    data["champion"] = pd.read_excel(os.path.join(OUTPUT, "champion_probabilities.xlsx"))
    data["advancement"] = pd.read_excel(os.path.join(OUTPUT, "advancement_probabilities.xlsx"))
    with open(os.path.join(MODELS_DIR, "results.json")) as f:
        data["results"] = json.load(f)
    with open(os.path.join(MODELS_DIR, "feature_names.json")) as f:
        data["feature_names"] = json.load(f)
    try:
        rf = pickle.load(open(os.path.join(MODELS_DIR, "random_forest.pkl"), "rb"))
        data["feature_importance"] = pd.DataFrame({
            "feature": data["feature_names"],
            "importance": rf.feature_importances_
        }).sort_values("importance", ascending=False)
    except:
        data["feature_importance"] = pd.DataFrame()
    
    # Latest ELO
    latest_elo = pd.read_csv(os.path.join(OUTPUT, "latest_team_elo.csv"))
    data["elo"] = dict(zip(latest_elo["team"], latest_elo["elo"]))
    
    # FIFA rankings
    fifa = pd.read_excel(os.path.join(BASE, "FIFA Rankings.xlsx"), sheet_name="Rankings")
    fifa["rank_date"] = pd.to_datetime(fifa["rank_date"])
    latest_fifa = fifa[fifa["rank_date"] == fifa["rank_date"].max()]
    data["fifa"] = latest_fifa
    
    return data

data = load_data()

st.sidebar.title("World Cup 2026")
st.sidebar.markdown("### Prediction Dashboard")
page = st.sidebar.radio("Navigate", [
    "Overview", "Model Metrics", "Feature Importance",
    "Group Stage", "Knockout Bracket", "Champion Odds", "Team Comparison"
])
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Models trained:** 5")
st.sidebar.markdown(f"**Simulations:** 10,000")
st.sidebar.markdown(f"**Registry:** {len(data['registry'])} players")

# PAGE: Overview

if page == "Overview":
    st.title("World Cup 2026 - Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Teams in Registry", f"{len(data['registry']['Country'].unique())}")
    col2.metric("Matches in Dataset", f"{len(data['dataset']):,}")
    col3.metric("Years of Data", "2000-2026")
    col4.metric("Best Model Accuracy", f"{max(r['accuracy'] for r in data['results'].values())*100:.1f}%")
    
    st.subheader("Top 10 Champion Contenders")
    top10 = data["champion"].head(10)
    fig = px.bar(top10, x="Team", y="Probability %", 
                 title="Champion Probability (%)", color="Probability %",
                 color_continuous_scale="viridis")
    st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model Performance")
        perf = pd.DataFrame([
            {"Model": name.replace("_", " ").title(), "Accuracy": res["accuracy"]}
            for name, res in data["results"].items()
        ]).sort_values("Accuracy", ascending=False)
        fig = px.bar(perf, x="Model", y="Accuracy", color="Accuracy",
                     color_continuous_scale="blues", text_auto=".3f")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Target Distribution")
        tgt = data["dataset"]["target"].value_counts()
        tdf = pd.DataFrame({"Outcome": ["Away Win", "Draw", "Home Win"], "Count": [tgt[0], tgt[1], tgt[2]]})
        fig = px.pie(tdf, values="Count", names="Outcome", color_discrete_sequence=["#ef5350", "#ffb74d", "#66bb6a"])
        st.plotly_chart(fig, use_container_width=True)

# PAGE: Model Metrics

elif page == "Model Metrics":
    st.title("Model Performance Comparison")
    
    metrics = []
    for name, res in data["results"].items():
        cr = res["classification_report"]
        metrics.append({
            "Model": name,
            "Accuracy": res["accuracy"],
            "Away Win F1": cr["Away Win"]["f1-score"],
            "Draw F1": cr["Draw"]["f1-score"],
            "Home Win F1": cr["Home Win"]["f1-score"],
            "Macro Avg F1": cr["macro avg"]["f1-score"],
        })
    mdf = pd.DataFrame(metrics).sort_values("Accuracy", ascending=False)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Metrics Table")
        st.dataframe(mdf.style.highlight_max(color="lightgreen"), use_container_width=True, hide_index=True)
    
    with col2:
        fig = go.Figure()
        for _, row in mdf.iterrows():
            fig.add_trace(go.Bar(name=row["Model"], x=["Accuracy", "Away F1", "Draw F1", "Home F1", "Macro F1"],
                                 y=[row["Accuracy"], row["Away Win F1"], row["Draw F1"], row["Home Win F1"], row["Macro Avg F1"]]))
        fig.update_layout(title="Per-Class F1 Scores", barmode="group")
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Validation Classification Report")
    selected = st.selectbox("Select Model", list(data["results"].keys()))
    cr = data["results"][selected]["classification_report"]
    cr_df = pd.DataFrame(cr).transpose()
    st.dataframe(cr_df.style.highlight_max(color="lightgreen"), use_container_width=True)

# PAGE: Feature Importance

elif page == "Feature Importance":
    st.title("Feature Importance (Random Forest)")
    
    if not data["feature_importance"].empty:
        fi = data["feature_importance"].head(20)
        fig = px.bar(fi, x="importance", y="feature", orientation="h",
                     title="Top 20 Features", color="importance",
                     color_continuous_scale="viridis")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("All Feature Importances")
        st.dataframe(data["feature_importance"], use_container_width=True, hide_index=True)
    else:
        st.warning("Feature importance not available. Train the Random Forest model first.")

# PAGE: Group Stage

elif page == "Group Stage":
    st.title("Group Stage Predictions")
    
    groups = data["group_pred"]["Group"].unique()
    selected_group = st.selectbox("Select Group", sorted(groups))
    
    gdf = data["group_pred"][data["group_pred"]["Group"] == selected_group].copy()
    gdf = gdf.sort_values("Group Win %", ascending=False)
    
    col1, col2 = st.columns([2, 1])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Group Win", x=gdf["Team"], y=gdf["Group Win %"], marker_color="gold"))
        fig.add_trace(go.Bar(name="Top 2", x=gdf["Team"], y=gdf["Top 2 %"], marker_color="orange"))
        fig.add_trace(go.Bar(name="R32", x=gdf["Team"], y=gdf["R32 %"], marker_color="lightblue"))
        fig.update_layout(title=f"Group {selected_group} - Advancement %", barmode="group")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Group Statistics")
        cols = ["Team", "Avg Points", "Avg GD", "Group Win %", "Top 2 %", "Champion %"]
        st.dataframe(gdf[cols].style.highlight_max(color="lightgreen"), use_container_width=True, hide_index=True)
    
    st.subheader("All Groups")
    for g in sorted(groups):
        with st.expander(f"Group {g}"):
            gdf_all = data["group_pred"][data["group_pred"]["Group"] == g].sort_values("Group Win %", ascending=False)
            st.dataframe(gdf_all.style.highlight_max(color="lightgreen"), use_container_width=True, hide_index=True)


# PAGE: Knockout Bracket

elif page == "Knockout Bracket":
    st.title("Knockout Stage Predictions")
    
    st.info("Based on 10,000 simulations - showing most likely paths")
    
    adv = data["advancement"]
    ko = data["group_pred"]
    
    st.subheader("Round of 32 Most Likely Teams")
    r32 = ko[["Group", "Team", "R32 %"]].sort_values(["Group", "R32 %"], ascending=[True, False])
    r32["Rank"] = r32.groupby("Group").cumcount() + 1
    r32_top2 = r32[r32["Rank"] <= 2]
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.dataframe(r32_top2.pivot(index="Group", columns="Rank", values="Team")
                     .rename(columns={1: "1st Place", 2: "2nd Place"}), use_container_width=True)
    with col2:
        fig = px.scatter(adv, x="Round of 32 %", y="Champion %", 
                        hover_name="Team", color="Group", size="Round of 32 %",
                        title="Teams: R32 % vs Champion %")
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Deep Run Probability")
    deep = adv[["Team", "Round of 16 %", "Quarterfinal %", "Semifinal %", "Final %", "Champion %"]].sort_values("Semifinal %", ascending=False).head(15)
    fig = px.bar(deep, x="Team", y=["Semifinal %", "Final %", "Champion %"],
                 title="Deep Run Probabilities (%)", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

# PAGE: Champion Odds

elif page == "Champion Odds":
    st.title("Champion Probabilities")
    
    champ = data["champion"]
    champ["Implied Odds"] = (100 / champ["Probability %"]).round(1)
    champ["Rank"] = range(1, len(champ) + 1)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        rng = st.slider("Show top N teams", 5, 48, 15)
        st.dataframe(champ.head(rng)[["Rank", "Team", "Probability %", "Simulations Won", "Implied Odds"]]
                     .style.highlight_max(color="lightgreen"), use_container_width=True, hide_index=True)
    
    with col2:
        fig = px.bar(champ.head(rng), x="Team", y="Probability %", 
                     color="Probability %", color_continuous_scale="reds",
                     title=f"Top {rng} Champion Probabilities",
                     text_auto=".2f")
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Champion Probabilities Distribution")
    champ_sorted = champ.sort_values("Probability %", ascending=True)
    fig = px.bar(champ_sorted, x="Team", y="Probability %", color="Probability %",
                 color_continuous_scale="viridis", title="All Teams")
    fig.update_layout(xaxis_tickangle=-90, height=600)
    st.plotly_chart(fig, use_container_width=True)

# PAGE: Team Comparison

elif page == "Team Comparison":
    st.title("Team Comparison")
    
    all_teams = sorted(data["advancement"]["Team"].unique())
    col1, col2 = st.columns(2)
    with col1:
        team_a = st.selectbox("Team A", all_teams, index=all_teams.index("Germany") if "Germany" in all_teams else 0)
    with col2:
        team_b = st.selectbox("Team B", all_teams, index=all_teams.index("Brazil") if "Brazil" in all_teams else 1)
    
    if team_a and team_b:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader(team_a)
            adv_a = data["advancement"][data["advancement"]["Team"] == team_a]
            if not adv_a.empty:
                stages = ["Group Stage", "Round of 32", "Round of 16", "Quarterfinal", "Semifinal", "Final", "Champion"]
                vals_a = [100, adv_a["Round of 32 %"].values[0], adv_a["Round of 16 %"].values[0],
                          adv_a["Quarterfinal %"].values[0], adv_a["Semifinal %"].values[0],
                          adv_a["Final %"].values[0], adv_a["Champion %"].values[0]]
                fig = px.line(x=stages, y=vals_a, markers=True, title=team_a)
                fig.update_layout(yaxis_title="Probability %", xaxis_title="Stage")
                st.plotly_chart(fig, use_container_width=True)
                
                elo_a = data["elo"].get(team_a, "N/A")
                fifa_a = data["fifa"][data["fifa"]["country_full"] == team_a]
                fifa_rank = int(fifa_a["rank"].values[0]) if len(fifa_a) else "N/A"
                st.metric("ELO", f"{int(elo_a)}" if elo_a != "N/A" else "N/A")
                st.metric("FIFA Rank", fifa_rank)
        
        with col2:
            st.subheader(team_b)
            adv_b = data["advancement"][data["advancement"]["Team"] == team_b]
            if not adv_b.empty:
                vals_b = [100, adv_b["Round of 32 %"].values[0], adv_b["Round of 16 %"].values[0],
                          adv_b["Quarterfinal %"].values[0], adv_b["Semifinal %"].values[0],
                          adv_b["Final %"].values[0], adv_b["Champion %"].values[0]]
                fig = px.line(x=stages, y=vals_b, markers=True, title=team_b, color_discrete_sequence=["orange"])
                fig.update_layout(yaxis_title="Probability %", xaxis_title="Stage")
                st.plotly_chart(fig, use_container_width=True)
                
                elo_b = data["elo"].get(team_b, "N/A")
                fifa_b = data["fifa"][data["fifa"]["country_full"] == team_b]
                fifa_rank_b = int(fifa_b["rank"].values[0]) if len(fifa_b) else "N/A"
                st.metric("ELO", f"{int(elo_b)}" if elo_b != "N/A" else "N/A")
                st.metric("FIFA Rank", fifa_rank_b)
        
        # Comparison chart
        st.subheader("Head-to-Head Comparison")
        if not adv_a.empty and not adv_b.empty:
            comp = pd.DataFrame({
                "Stage": stages,
                team_a: vals_a,
                team_b: vals_b,
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=stages, y=vals_a, mode="lines+markers", name=team_a, line=dict(width=3)))
            fig.add_trace(go.Scatter(x=stages, y=vals_b, mode="lines+markers", name=team_b, line=dict(width=3)))
            fig.update_layout(title=f"{team_a} vs {team_b}", yaxis_title="Probability %", height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            diff = pd.DataFrame({
                "Stage": stages[1:],
                team_a: vals_a[1:],
                team_b: vals_b[1:],
                "Difference": np.array(vals_a[1:]) - np.array(vals_b[1:]),
            })
            st.dataframe(diff.style.highlight_max(color="lightgreen"), use_container_width=True, hide_index=True)
