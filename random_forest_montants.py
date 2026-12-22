# =====================================================================================
#  Random Forest pour le COUT MOYEN des sinistres (montants) - meme methodologie que
#  random_forest_projet.py (frequence) : celle du cours, adaptee aux montants.
#
#   - Donnees : uniquement les contrats avec sinistre ; cible = cout moyen par sinistre
#     (montant / nombre de sinistres), plafonne au quantile PLAFOND_Q du train ;
#     poids = nombre de sinistres.
#   - Critere de la foret : erreur quadratique (sklearn n'a pas de critere Gamma).
#     L'evaluation se fait, comme pour le GAM Gamma, avec la deviance Gamma + RMSE.
#   - TEST DU NOMBRE D'ARBRES (comme "optimal number of trees" du cours) : une foret d'essai donne la courbe
#     de la deviance out-of-bag en fonction du nombre d'arbres ; on retient le plus petit nombre d'arbres
#     a partir duquel la courbe est stable (au lieu d'imposer 2000 arbres).
#   - Validation croisee 5 folds sur la grille (mtry x nodesize) avec ce nombre d'arbres ;
#     nodesize defini comme dans randomForest (un noeud de taille <= nodesize n'est plus coupe).
#   - Foret finale (reduite au nombre optimal d'arbres) : importance par permutation sur les observations
#     OUT-OF-BAG de chaque arbre (cours), dependances partielles sur le train, tableau d'evaluation,
#     calibration, comparaison avec un arbre de regression seul.
#
#  Calibration sur train.csv ; test.csv ne sert qu'a verifier. Lancer le fichier en entier :
#       python random_forest_montants.py        (ou "Run" dans PyCharm)
# =====================================================================================
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # pas de fenetre Tk : les figures sont seulement enregistrees (PNG + PDF)
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
import joblib

warnings.filterwarnings("ignore")

# ---- 0. Parametres ------------------------------------------------------------------
DATA_DIR = r"C:/Users/melis/PycharmProjects/assurance-non-vie"   # dossier avec train.csv / test.csv
TYPE = "md"             # "md" : sinistres materiels (2487 au train) ; "bi" : corporels (178 : tres peu !)
PLAFOND_Q = 0.995       # cout moyen plafonne a ce quantile du TRAIN (None = pas de plafond)
K_FOLDS = 5
NODESIZE_GRID = [5, 20, 50, 100, 200] if TYPE == "md" else [3, 5, 10, 20]   # taille minimale des feuilles
B_MAX = 1000            # arbres de la foret d'essai et de la foret finale (le nombre retenu est ensuite choisi)
TOL_ARBRES = 0.0005     # on garde le plus petit nombre d'arbres dont la deviance OOB reste a moins de 0,05 % du plateau
B_CV = None             # arbres pendant la validation croisee : None = nombre d'arbres trouve par le test ; sinon un entier
NODESIZE_COMME_COURS = True   # True : nodesize comme randomForest ; False : feuilles >= nodesize
COMPARER_ARBRE = True         # compare la foret a un arbre de regression seul (cours : Tree vs RF)
N_REPEATS_PERM = 5
G_CALIB = 5 if TYPE == "md" else 3     # groupes du graphique de calibration (peu de sinistres -> peu de groupes)
SEED = 123
N_JOBS = 2              # mettre -1 pour utiliser tous les coeurs
AFFICHER = False
RAPIDE = False          # True : petit test (grille reduite, 50 arbres)
CIBLE_N, CIBLE_M = f"claim_nb_tpl_{TYPE}", f"claim_amt_cut_tpl_{TYPE}"
OUT_DIR = os.path.join(DATA_DIR, f"resultats_rf_montants_{TYPE}")

VARIABLES = ["veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority", "driv_m_age",
             "driv_y_add_flg", "geo_postcode_lat", "geo_postcode_lng",
             "veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr",
             "driv_y_age", "veh_years_claim_free", "admi_risk_year", "geo_province_fr"]
CATEGORIELLES = ["veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr", "geo_province_fr"]
MTRY_GRID = list(range(1, len(VARIABLES) + 1, 2))      # 1, 3, 5, ... 19

if RAPIDE:
    MTRY_GRID, NODESIZE_GRID, B_MAX, N_REPEATS_PERM = [3, 9], NODESIZE_GRID[:2], 100, 1


# ---- 1. Donnees ---------------------------------------------------------------------
def lire(nom):
    d = pd.read_csv(os.path.join(DATA_DIR, nom), encoding="utf-8-sig")
    d = d[(d[CIBLE_N] > 0) & (d[CIBLE_M] > 0)].reset_index(drop=True)      # contrats avec sinistre
    d["cout"] = d[CIBLE_M] / d[CIBLE_N]
    d["poids"] = d[CIBLE_N].astype(float)
    return d


def preparer(d, medianes):
    d = d.copy()
    for v in ["veh_power", "veh_weight"]:
        d.loc[d[v] <= 0, v] = medianes[v]
    d["veh_make_grp"] = np.where(d["veh_make"].isin(["bmw", "audi", "mercedes", "volkswagen", "opel"]), "german",
                         np.where(d["veh_make"].isin(["peugeot", "renault", "citroen"]), "french",
                         np.where(d["veh_make"] == "ford", "american", "italian")))
    d["veh_seats_grp"] = np.where(d["veh_seats"] <= 2, "small_1_2", np.where(d["veh_seats"] <= 5, "standard_3_5", "large_6_9"))
    d["driv_y_add_flg"] = (d["driv_y_add_flg"] == 1).astype(float)
    for v in ["driv_y_age", "veh_years_claim_free"]:
        d[v] = d[v].fillna(-1)
    return d


train_brut, test_brut = lire("train.csv"), lire("test.csv")
medianes = {v: train_brut.loc[train_brut[v] > 0, v].median() for v in ["veh_power", "veh_weight"]}
train, test = preparer(train_brut, medianes), preparer(test_brut, medianes)
if PLAFOND_Q is not None:
    plafond = float(train["cout"].quantile(PLAFOND_Q))
    train["cout"], test["cout"] = train["cout"].clip(upper=plafond), test["cout"].clip(upper=plafond)
    print(f"Plafond du cout moyen (quantile {PLAFOND_Q} du train) : {plafond:.0f}")

MODALITES = {v: sorted(train[v].astype(str).unique()) for v in CATEGORIELLES}
for v in CATEGORIELLES:
    for d in (train, test):
        d[v] = pd.Categorical(d[v].astype(str), categories=MODALITES[v]).codes.astype(float)


def matrice(d):
    return np.ascontiguousarray(d[VARIABLES].to_numpy(dtype=np.float32))


X_tr, X_te = matrice(train), matrice(test)
y_tr, y_te = train["cout"].to_numpy(float), test["cout"].to_numpy(float)
w_tr, w_te = train["poids"].to_numpy(float), test["poids"].to_numpy(float)
c_const = np.average(y_tr, weights=w_tr)       # cout moyen constant du train (modele de reference)
print(f"Train : {len(train)} lignes avec sinistre ({int(w_tr.sum())} sinistres), cout moyen {c_const:.0f} | "
      f"Test : {len(test)} lignes ({int(w_te.sum())} sinistres), cout moyen {np.average(y_te, weights=w_te):.0f}")
os.makedirs(OUT_DIR, exist_ok=True)


# ---- 2. Outils ----------------------------------------------------------------------
def dev_gamma(y, mu, w):
    """Deviance de Gamma ponderee : 2 * sum w * ( (y - mu)/mu - log(y/mu) )."""
    mu = np.maximum(mu, 1e-9)
    return 2.0 * np.sum(w * ((y - mu) / mu - np.log(y / mu)))


def nouvelle_foret(mtry, nodesize, B, seed=SEED):
    taille = dict(min_samples_split=nodesize + 1) if NODESIZE_COMME_COURS else dict(min_samples_leaf=nodesize)
    return RandomForestRegressor(n_estimators=B, criterion="squared_error", max_features=mtry,
                                 bootstrap=True, n_jobs=N_JOBS, random_state=seed, **taille)


def courbe_oob(rf, B):
    """Deviance Gamma par sinistre, out-of-bag (train) et test, en fonction du nombre d'arbres (courbe du cours)."""
    samples = rf.estimators_samples_
    s_oob, n_oob, s_te = np.zeros(len(y_tr)), np.zeros(len(y_tr)), np.zeros(len(y_te))
    points = set(range(1, 51)) | set(range(50, B + 1, 5)) | {B}
    lignes = []
    for b, (arbre, ins) in enumerate(zip(rf.estimators_[:B], samples[:B]), start=1):
        p_tr = arbre.predict(X_tr, check_input=False)
        oob = np.ones(len(y_tr), bool); oob[ins] = False
        s_oob[oob] += p_tr[oob]; n_oob[oob] += 1
        s_te += arbre.predict(X_te, check_input=False)
        if b in points:
            ok = n_oob > 0
            lignes.append((b, dev_gamma(y_tr[ok], s_oob[ok] / n_oob[ok], w_tr[ok]) / w_tr[ok].sum(),
                           dev_gamma(y_te, s_te / b, w_te) / w_te.sum()))
    mu_oob = np.where(n_oob > 0, s_oob / np.maximum(n_oob, 1), c_const)
    return pd.DataFrame(lignes, columns=["arbres", "oob", "test"]), mu_oob


def nb_arbres_optimal(courbe, tol=TOL_ARBRES):
    """Plus petit nombre d'arbres a partir duquel la deviance OOB reste dans +-tol (relatif) du plateau
    (plateau = moyenne de la courbe sur le dernier cinquieme des arbres). Le test n'intervient pas."""
    c = courbe[courbe.arbres >= 20]
    plat = c.oob[c.arbres >= 0.8 * c.arbres.max()].mean()
    ecart = (c.oob - plat).abs() / plat > tol
    hors = c.arbres[ecart.values]
    n = int(hors.max() + 5) if len(hors) else int(c.arbres.min())
    return min(n, int(c.arbres.max())), plat


def tracer_courbe(courbe, n_opt, titre, nom):
    c = courbe[courbe.arbres >= 10]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(c.arbres, c.oob, color="#e0594f", label="Out-of-bag (train)")
    ax.plot(c.arbres, c.test, color="#1fb5b5", label="Jeu de test (verification seulement)")
    ax.axvline(n_opt, color="b", ls="--", label=f"Nombre d'arbres retenu : {n_opt}")
    ax.set_xlabel("Nombre d'arbres"); ax.set_ylabel("Deviance Gamma par sinistre"); ax.legend()
    ax.set_title(titre); ax.grid(alpha=0.3)
    sauver(fig, nom)


def ajuster(rf, X, y, w):
    return rf.fit(X, y, sample_weight=w)


def sauver(fig, nom):
    fig.savefig(os.path.join(OUT_DIR, nom + ".png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, nom + ".pdf"), bbox_inches="tight")
    if AFFICHER:
        plt.show()
    plt.close(fig)


# ---- 3a. Test du nombre d'arbres (comme "optimal number of trees" du cours) -----------------------
MTRY_0, NS_0 = max(1, len(VARIABLES) // 3), NODESIZE_GRID[min(1, len(NODESIZE_GRID) - 1)]
print(f"\n=========  TEST DU NOMBRE D'ARBRES : foret d'essai mtry={MTRY_0}, nodesize={NS_0}, {B_MAX} arbres  =========")
t0 = time.time()
rf0 = ajuster(nouvelle_foret(MTRY_0, NS_0, B_MAX), X_tr, y_tr, w_tr)
courbe0, _ = courbe_oob(rf0, B_MAX)
n_essai, plateau = nb_arbres_optimal(courbe0)
print(f"Plateau de la deviance OOB : {plateau:.5f} ; nombre d'arbres a partir duquel la courbe est stable "
      f"(tolerance {100 * TOL_ARBRES:.2f} %) : {n_essai}   ({time.time() - t0:.0f} s)")
tracer_courbe(courbe0, n_essai, "Test du nombre d'arbres (foret d'essai)", "fig_nombre_arbres_essai")
if B_CV is None:
    B_CV = int(max(50, 10 * np.ceil(n_essai / 10)))
print(f"-> validation croisee avec {B_CV} arbres par foret")
del rf0

# ---- 3b. Validation croisee ---------------------------------------------------------
print(f"\n=========  VALIDATION CROISEE {K_FOLDS} folds : {len(MTRY_GRID) * len(NODESIZE_GRID)} configurations, "
      f"{B_CV} arbres chacune  =========")
folds = list(KFold(K_FOLDS, shuffle=True, random_state=SEED).split(X_tr))
lignes, t0 = [], time.time()
for ns in NODESIZE_GRID:
    for mtry in MTRY_GRID:
        for k, (i_a, i_v) in enumerate(folds):
            rf = ajuster(nouvelle_foret(mtry, ns, B_CV), X_tr[i_a], y_tr[i_a], w_tr[i_a])
            d = dev_gamma(y_tr[i_v], rf.predict(X_tr[i_v]), w_tr[i_v]) / w_tr[i_v].sum()   # deviance par sinistre
            lignes.append(dict(nodesize=ns, mtry=mtry, fold=k + 1, dev_moy=d))
        m = np.mean([r["dev_moy"] for r in lignes[-K_FOLDS:]])
        print(f"nodesize={ns:>4}  mtry={mtry:>2}  deviance Gamma moyenne CV = {m:.5f}   ({time.time() - t0:.0f} s)")
cv = pd.DataFrame(lignes)
cv.to_csv(os.path.join(OUT_DIR, "cv_resultats_bruts.csv"), index=False)
resume = cv.groupby(["nodesize", "mtry"])["dev_moy"].agg(["mean", "std"]).reset_index().sort_values("mean")
resume.to_csv(os.path.join(OUT_DIR, "cv_resume.csv"), index=False)

# reference : cout moyen constant, dans les memes folds
ref = np.mean([dev_gamma(y_tr[i_v], np.full(len(i_v), np.average(y_tr[i_a], weights=w_tr[i_a])), w_tr[i_v]) / w_tr[i_v].sum()
               for i_a, i_v in folds])
print("\nMeilleures configurations :"); print(resume.head(8).to_string(index=False))
print(f"Reference (cout moyen constant) : deviance Gamma moyenne CV = {ref:.5f}")
best = resume.iloc[0]
MTRY_OPT, NS_OPT = int(best["mtry"]), int(best["nodesize"])
print(f"\n-> configuration retenue (deviance minimale) : mtry = {MTRY_OPT}, nodesize = {NS_OPT}")
if best["mean"] >= ref:
    print("   ATTENTION : aucune configuration ne bat le cout moyen constant en validation croisee.")

fig, axes = plt.subplots(1, len(NODESIZE_GRID), figsize=(3.6 * len(NODESIZE_GRID), 4), sharey=True)
axes = np.atleast_1d(axes)
for ax, ns in zip(axes, NODESIZE_GRID):
    sub = cv[cv.nodesize == ns]
    ax.boxplot([sub[sub.mtry == m]["dev_moy"] for m in MTRY_GRID], positions=range(len(MTRY_GRID)), widths=0.6)
    ax.plot(range(len(MTRY_GRID)), [sub[sub.mtry == m]["dev_moy"].mean() for m in MTRY_GRID], "r.", ms=7)
    ax.axhline(best["mean"], color="red", ls=":"); ax.axhline(ref, color="green", ls="--", lw=0.8)
    ax.set_xticks(range(len(MTRY_GRID))); ax.set_xticklabels(MTRY_GRID, fontsize=7)
    ax.set_title(f"nodesize = {ns}"); ax.set_xlabel("mtry")
axes[0].set_ylabel("Deviance Gamma par sinistre")
fig.suptitle(f"Validation croisee ({K_FOLDS} folds) - trait vert : cout moyen constant")
sauver(fig, "fig_cv_mtry_nodesize")

# ---- 4. Foret finale : nombre d'arbres optimal, OOB et test -------------------------
print(f"\n=========  FORET FINALE : mtry={MTRY_OPT}, nodesize={NS_OPT}, {B_MAX} arbres puis reduction au nombre optimal  =========")
t0 = time.time()
rf = ajuster(nouvelle_foret(MTRY_OPT, NS_OPT, B_MAX), X_tr, y_tr, w_tr)
samples_all = rf.estimators_samples_
courbe, _ = courbe_oob(rf, B_MAX)
B_OPT, plateau = nb_arbres_optimal(courbe)
print(f"Ajustement : {time.time() - t0:.0f} s ; plateau OOB = {plateau:.5f} ; nombre d'arbres retenu = {B_OPT}")
courbe.to_csv(os.path.join(OUT_DIR, "deviance_vs_arbres.csv"), index=False)
tracer_courbe(courbe, B_OPT, "Evolution de la deviance en fonction du nombre d'arbres", "fig_deviance_vs_arbres")
rf.estimators_ = rf.estimators_[:B_OPT]; rf.n_estimators = B_OPT
samples = samples_all[:B_OPT]
_, mu_oob = courbe_oob(rf, B_OPT)
joblib.dump(rf, os.path.join(OUT_DIR, "foret_finale.joblib"), compress=3)

# ---- 5. Importance par permutation sur les observations OUT-OF-BAG (cours) ----------
print("\n=========  IMPORTANCE PAR PERMUTATION (observations out-of-bag, arbre par arbre)  =========")
rng = np.random.default_rng(SEED)
aug = np.zeros(len(VARIABLES))
for arbre, ins in zip(rf.estimators_, samples):
    oob = np.ones(len(y_tr), bool); oob[ins] = False
    Xo, yo, wo = X_tr[oob], y_tr[oob], w_tr[oob]
    base = dev_gamma(yo, arbre.predict(Xo, check_input=False), wo) / wo.sum()
    for j in range(len(VARIABLES)):
        Xp = Xo.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        aug[j] += dev_gamma(yo, arbre.predict(Xp, check_input=False), wo) / wo.sum() - base
imp = pd.DataFrame({"variable": VARIABLES, "importance": aug / B_OPT}).sort_values("importance", ascending=False)
imp.to_csv(os.path.join(OUT_DIR, "importance_permutation.csv"), index=False)
print(imp.to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 5))
ii = imp.iloc[::-1]
ax.barh(ii.variable, ii.importance, color="#bbbbbb"); ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("Importance par permutation OOB (hausse de la deviance Gamma par sinistre)")
ax.set_title(f"Importance des variables - Random Forest des montants ({TYPE})")
sauver(fig, "fig_importance_variables")

# ---- 6. Dependances partielles (sur le train : plus de lignes) ----------------------
print("\n=========  DEPENDANCES PARTIELLES  =========")
n_pdp = min(2000, len(y_tr))
idx = np.random.default_rng(SEED).choice(len(y_tr), n_pdp, replace=False)
Xs, ws = X_tr[idx], w_tr[idx]
c_glob = c_const


def pdp(j, grille):
    out = []
    for g in grille:
        Xg = Xs.copy(); Xg[:, j] = g
        out.append(float(np.average(rf.predict(Xg), weights=ws)))
    return np.array(out)


ncol = 4; nrow = int(np.ceil(len(VARIABLES) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow)); axes = axes.ravel()
for ax, (j, v) in zip(axes, enumerate(VARIABLES)):
    if v in CATEGORIELLES:
        g = np.arange(len(MODALITES[v])); ax.bar(MODALITES[v], pdp(j, g), color="#bbbbbb")
        ax.tick_params(axis="x", rotation=60, labelsize=7)
    else:
        g = np.unique(np.quantile(X_tr[:, j], np.linspace(0.01, 0.99, 30)))
        ax.plot(g, pdp(j, g), color="k")
    ax.axhline(c_glob, color="red", ls=":", lw=0.8); ax.set_title(v, fontsize=10)
for ax in axes[len(VARIABLES):]:
    ax.axis("off")
fig.suptitle("Dependances partielles (cout moyen predit par sinistre) - pointilles rouges : cout moyen du train", y=1.0)
fig.tight_layout()
sauver(fig, "fig_dependances_partielles")

# ---- 7. Evaluation train / OOB / test + calibration ---------------------------------
print("\n=========  EVALUATION  =========")
mu_tr_in, mu_te = rf.predict(X_tr), rf.predict(X_te)


def bilan(nom, y, w, mu):
    d, d0 = dev_gamma(y, mu, w), dev_gamma(y, np.full(len(y), c_const), w)
    return dict(echantillon=nom, n_lignes=len(y), sinistres=int(w.sum()),
                cout_obs=round(np.average(y, weights=w)), cout_pred=round(np.average(mu, weights=w)),
                biais_global=round(np.average(mu, weights=w) / np.average(y, weights=w), 3),
                deviance_gamma=round(d, 2), pct_deviance_expliquee=round(100 * (1 - d / d0), 2),
                RMSE=round(float(np.sqrt(np.average((y - mu) ** 2, weights=w)))),
                RMSE_constante=round(float(np.sqrt(np.average((y - c_const) ** 2, weights=w)))))


res = pd.DataFrame([bilan("train (in-sample)", y_tr, w_tr, mu_tr_in),
                    bilan("train (out-of-bag)", y_tr, w_tr, mu_oob),
                    bilan("test", y_te, w_te, mu_te)])
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT_DIR, "tableau_evaluation.csv"), index=False)
print("\n% de deviance expliquee : reference = cout moyen constant du train (negatif = pire que la constante).")
print("Le train in-sample est optimiste ; comparer le test a l'OOB.")


def calib(ax, y, w, mu, titre, G=G_CALIB):
    g = pd.qcut(pd.Series(mu).rank(method="first"), G, labels=False)
    df = pd.DataFrame({"g": g, "y": y * w, "m": mu * w, "w": w, "v": w * (y - mu) ** 2})
    t = df.groupby("g").sum()
    obs, pre = t["y"] / t["w"], t["m"] / t["w"]
    ic = 1.96 * np.sqrt(t["v"]) / t["w"]                     # IC approche (variance empirique des ecarts)
    x = np.arange(1, G + 1)
    ax.errorbar(x, obs, yerr=ic, fmt="ko:", capsize=3); ax.plot(x, pre, "b-o")
    ax.set_title(titre, fontsize=10); ax.set_xlabel("Groupe de cout predit (1 = plus faible)")
    ax.set_ylabel("Cout moyen par sinistre"); ax.grid(alpha=0.3)


fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
calib(axes[0], y_tr, w_tr, mu_oob, "Train (out-of-bag) : observe (pointilles, IC 95 %) vs predit (bleu)")
calib(axes[1], y_te, w_te, mu_te, "Test : observe (pointilles, IC 95 %) vs predit (bleu)")
sauver(fig, "fig_observe_vs_predit")

# ---- 8. Comparaison avec un arbre de regression seul (cours : Tree vs RF) ----------
if COMPARER_ARBRE:
    from sklearn.tree import DecisionTreeRegressor
    print("\n=========  ARBRE DE REGRESSION SEUL (elague par validation croisee)  =========")
    mk = lambda alpha: DecisionTreeRegressor(criterion="squared_error", min_samples_leaf=NODESIZE_GRID[0], ccp_alpha=alpha, random_state=SEED)
    chemin = mk(0.0).cost_complexity_pruning_path(X_tr, y_tr, sample_weight=w_tr).ccp_alphas[:-1]
    alphas = np.unique(np.quantile(chemin, np.linspace(0.0, 0.995, 25))) if len(chemin) else np.array([0.0])
    err_cv = [np.mean([dev_gamma(y_tr[i_v], np.maximum(mk(al).fit(X_tr[i_a], y_tr[i_a], sample_weight=w_tr[i_a]).predict(X_tr[i_v]), 1.0), w_tr[i_v])
                       / w_tr[i_v].sum() for i_a, i_v in folds]) for al in alphas]
    al_opt = alphas[int(np.argmin(err_cv))]
    arbre = mk(al_opt).fit(X_tr, y_tr, sample_weight=w_tr)
    d_te_arbre = dev_gamma(y_te, np.maximum(arbre.predict(X_te), 1.0), w_te) / w_te.sum()
    d_te_rf = dev_gamma(y_te, mu_te, w_te) / w_te.sum()
    d_oob_rf = dev_gamma(y_tr, mu_oob, w_tr) / w_tr.sum()
    comp = pd.DataFrame([dict(modele="Arbre seul", feuilles=arbre.get_n_leaves(), erreur_CV_ou_OOB=round(min(err_cv), 5), erreur_test=round(d_te_arbre, 5)),
                         dict(modele="Random forest", feuilles=np.nan, erreur_CV_ou_OOB=round(d_oob_rf, 5), erreur_test=round(d_te_rf, 5)),
                         dict(modele="Cout moyen constant", feuilles=1, erreur_CV_ou_OOB=round(ref, 5),
                              erreur_test=round(dev_gamma(y_te, np.full(len(y_te), c_const), w_te) / w_te.sum(), 5))])
    print(comp.to_string(index=False))
    print("(Err = deviance Gamma par sinistre ; plus petit = mieux.)")
    comp.to_csv(os.path.join(OUT_DIR, "comparaison_arbre_foret.csv"), index=False)

print("\nTermine. Fichiers enregistres dans :", os.path.abspath(OUT_DIR))
print(sorted(os.listdir(OUT_DIR)))
