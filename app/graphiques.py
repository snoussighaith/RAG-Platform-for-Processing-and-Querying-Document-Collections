"""Graphiques Altair de l'interface. Couleurs fixes par entité (validées pour le daltonisme) :
la même stratégie ou le même LLM garde toujours la même couleur, quel que soit le filtre."""
import altair as alt
import pandas as pd

# Stratégies : système retenu (bleu), approche avancée (orange), autres variantes en gris neutre
COULEUR_STRATEGIE = {"bm25": "#257de0", "rrf_rerank": "#f47230"}
GRIS = "#9c9c9c"
# LLM : deux teintes distinctes de celles des stratégies
COULEUR_LLM = {"Qwen 2.5 3B": "#00b894", "Llama 3.2 3B": "#6a4ce2"}
# Statuts (réservés à l'issue d'une réponse, toujours accompagnés d'un libellé)
COULEUR_STATUT = {"correct": "#0aac23", "partiel": "#fbb315", "incorrect": "#dc3c3d", "refus à tort": GRIS}


def _echelle(domaine_couleurs):
    return alt.Scale(domain=list(domaine_couleurs), range=list(domaine_couleurs.values()))


def barres(df, x, y, titre_x, couleur=None, couleurs=None, format_val=".3f", hauteur=None, domaine_x=None):
    """hauteur : hauteur d'une ligne en pixels (pas), 30 par défaut."""
    """Barres horizontales avec étiquette de valeur au bout (identité jamais portée par la seule couleur)."""
    enc_couleur = (alt.Color(f"{couleur}:N", scale=_echelle(couleurs), legend=None) if couleur and couleurs
                   else alt.value(COULEUR_STRATEGIE["bm25"]))
    echelle_x = alt.Scale(domain=domaine_x) if domaine_x else alt.Scale()
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=None, title=None, axis=alt.Axis(labelLimit=320),
                scale=alt.Scale(paddingInner=0.25)),
        x=alt.X(f"{x}:Q", title=titre_x, scale=echelle_x),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=format_val)])
    corps = base.mark_bar(cornerRadiusEnd=4).encode(color=enc_couleur)
    texte = base.mark_text(align="left", dx=4).encode(text=alt.Text(f"{x}:Q", format=format_val))
    return (corps + texte).properties(height=alt.Step(hauteur or 30))


def points_ic(df, cat, val, lo, hi, titre_x, couleur=None, couleurs=None, reference=None, ref_libelle=""):
    """Moyenne (point) et intervalle de confiance à 95 % (trait), avec une ligne de référence optionnelle."""
    enc_couleur = (alt.Color(f"{couleur}:N", scale=_echelle(couleurs), legend=None) if couleur and couleurs
                   else alt.value(COULEUR_STRATEGIE["bm25"]))
    echelle_x = alt.Scale(zero=False, nice=True)
    tooltip = [alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=".3f"),
               alt.Tooltip(f"{lo}:Q", format=".2f", title="IC bas"),
               alt.Tooltip(f"{hi}:Q", format=".2f", title="IC haut")]
    base = alt.Chart(df).encode(y=alt.Y(f"{cat}:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)))
    trait = base.mark_rule(strokeWidth=2).encode(x=alt.X(f"{lo}:Q", title=titre_x, scale=echelle_x), x2=f"{hi}:Q",
                                                 color=enc_couleur, tooltip=tooltip)
    point = base.mark_point(filled=True, size=90, opacity=1).encode(x=f"{val}:Q", color=enc_couleur, tooltip=tooltip)
    texte = base.mark_text(align="left", dx=8).encode(x=f"{hi}:Q", text=alt.Text(f"{val}:Q", format=".3f"))
    couches = [trait, point, texte]
    if reference is not None:
        regle = alt.Chart(pd.DataFrame({"ref": [reference], "libelle": [ref_libelle]})).mark_rule(
            strokeDash=[4, 4], color=GRIS).encode(x="ref:Q", tooltip=["libelle:N", alt.Tooltip("ref:Q", format=".3f")])
        couches.append(regle)
    return alt.layer(*couches).properties(height=alt.Step(38))


def empile_statuts(df_long, systeme, statut, part):
    """Répartition des issues par système (barres empilées à 100 %, ordre fixe des statuts)."""
    ordre = list(COULEUR_STATUT)
    return alt.Chart(df_long).mark_bar(stroke="white", strokeWidth=2).encode(
        y=alt.Y(f"{systeme}:N", title=None, axis=alt.Axis(labelLimit=320), scale=alt.Scale(paddingInner=0.3)),
        x=alt.X(f"{part}:Q", stack="normalize", title="Part des questions répondables", axis=alt.Axis(format="%")),
        color=alt.Color(f"{statut}:N", scale=alt.Scale(domain=ordre, range=[COULEUR_STATUT[s] for s in ordre]),
                        legend=alt.Legend(title=None, orient="top")),
        order=alt.Order("ordre:Q"),
        tooltip=[f"{systeme}:N", f"{statut}:N", alt.Tooltip(f"{part}:Q", format=".1%")],
    ).properties(height=alt.Step(40))


def histogramme(df, col, titre_x, pas=50):
    return alt.Chart(df).mark_bar(color=COULEUR_STRATEGIE["bm25"], cornerRadiusEnd=2).encode(
        x=alt.X(f"{col}:Q", bin=alt.Bin(step=pas), title=titre_x),
        y=alt.Y("count():Q", title="Nombre d'articles"),
        tooltip=[alt.Tooltip(f"{col}:Q", bin=alt.Bin(step=pas), title=titre_x), alt.Tooltip("count():Q", title="articles")],
    ).properties(height=240)


def boites(df, cat, val, titre_y, couleurs):
    """Distribution (boîte à moustaches) d'une durée par catégorie."""
    return alt.Chart(df).mark_boxplot(size=36, extent=1.5).encode(
        x=alt.X(f"{cat}:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{val}:Q", title=titre_y),
        color=alt.Color(f"{cat}:N", scale=_echelle(couleurs), legend=None),
    ).properties(height=260)
