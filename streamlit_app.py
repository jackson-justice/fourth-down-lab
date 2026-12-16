"""Fourth Down Lab: sideline decision assistant and historical explorer."""

import streamlit as st

st.set_page_config(page_title="Fourth Down Lab", page_icon=":material/sports_football:", layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/assistant.py", title="Decision assistant", icon=":material/sports_football:",
            help="Enter a fourth-down situation to compare expected points for going for it, kicking a field goal, or punting.",
            default=True,
        ),
        st.Page(
            "app_pages/explorer.py", title="Historical explorer", icon=":material/bar_chart:",
            help="Go-for-it and conversion rates for 2023–2025 regular-season fourth downs, filtered by season, team, and situation.",
        ),
        st.Page(
            "app_pages/teams.py", title="Team aggressiveness", icon=":material/groups:",
            help="How often each team went for it compared with what a league-typical coach would do in the same situations.",
        ),
        st.Page(
            "app_pages/decision_map.py", title="Decision map", icon=":material/scatter_plot:",
            help="RF-PHATE embedding of fourth-down situations from a decision-trained random forest.",
        ),
        st.Page(
            "app_pages/about.py", title="Methods", icon=":material/info:",
            help="Data, model validation results, and limitations behind the app.",
        ),
    ],
    position="top",
)
page.run()
