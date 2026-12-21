# =====================================================================================
#  Random Forest (Poisson) pour la frequence de sinistres - methodologie du cours / du rapport
#  (Assurance Non-Vie 2, partie "Bagging trees and random forests", package rfCountData : rfPoisson)
#
#   1. Foret Poisson : taux de sinistres y/exposition, pondere par l'exposition, critere = deviance de Poisson
#      (RandomForestRegressor(criterion="poisson") + sample_weight = exposition = rfPoisson avec offset)
#      "nodesize" comme dans randomForest : un noeud de taille <= nodesize n'est plus coupe
#   2. TEST DU NOMBRE D'ARBRES : une foret d'essai de B_MAX arbres donne la courbe de deviance out-of-bag ;
#      on garde le plus petit nombre d'arbres a partir duquel la courbe est stabilisee (plateau)
#   3. Validation croisee 5 folds sur la grille mtry x nodesize avec ce nombre d'arbres ; mesure = deviance de
#      Poisson moyenne par observation ; boites a moustaches par configuration
#   4. Foret optimale re-estimee sur tout le train (B_MAX arbres, puis reduite au nombre d'arbres optimal) :
#      deviance out-of-bag et de test en fonction du nombre d'arbres
#   5. Importance par permutation calculee sur les observations OUT-OF-BAG du train, arbre par arbre (cours p. 72-73)
#   6. Dependances partielles (frequence annuelle, calculees sur le train comme partialPlot(training.set))
#   7. Evaluation : deviance train / OOB / test, biais global, frequence observee vs predite (10 groupes)
#   8. Comparaison avec un arbre de regression seul (elague par validation croisee) : Err arbre vs Err foret
#
#  Calibration sur train.csv ; test.csv ne sert qu'a verifier. Lancer le fichier en entier :
#       python random_forest_projet.py        (ou "Run" dans PyCharm)
# =====================================================================================
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # pas de fenetre Tk : les figures sont seulement enregistrees (PNG + PDF)
import matplotlib.pyplot as plt
from scipy.special import xlogy
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
import joblib

warnings.filterwarnings("ignore")

# ---- 0. Parametres ------------------------------------------------------------------
DATA_DIR = r"C:/Users/melis/PycharmProjects/assurance-non-vie"   # dossier avec train.csv / test.csv
CIBLE = "claim_nb_tpl_md"        # "claim_nb_tpl_md" (materiels) ou "claim_nb_tpl_bi" (corporels)
K_FOLDS = 5
NODESIZE_GRID = [500, 1000, 5000, 10000]       # taille minimale des noeuds (rapport : 500, 1000, 5000, 10000)
B_MAX = 1000        # arbres de la foret d'essai et de la foret finale (le nombre retenu est ensuite choisi : voir ci-dessous)
TOL_ARBRES = 0.0005 # on garde le plus petit nombre d'arbres dont la deviance OOB reste a moins de 0,05 % du plateau
B_CV = None         # arbres pendant la validation croisee : None = nombre d'arbres trouve par le test ; sinon un entier
NODESIZE_COMME_COURS = True   # True : nodesize comme randomForest (noeud <= nodesize non coupe) ; False : feuilles >= nodesize
COMPARER_ARBRE = True         # compare la foret a un arbre de regression seul (cours : Tree vs RF vs GBM)
N_REPEATS_PERM = 3  # repetitions pour l'importance par permutation
SEED = 123
N_JOBS = -1         # tous les coeurs
AFFICHER = False    # True : affiche aussi les figures a l'ecran (bloquant dans PyCharm)
RAPIDE = False      # True : petit test (grille reduite, 50 arbres) pour verifier que tout tourne
OUT_DIR = os.path.join(DATA_DIR, f"resultats_rf_{CIBLE}")


TOUTES_VARIABLES = True   # True : toutes les variables exploitables (19) ; False : les 15 du rapport
VARIABLES = ["veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority", "driv_m_age",
             "driv_y_add_flg", "geo_postcode_lat", "geo_postcode_lng",
             "veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr"]
CATEGORIELLES = ["veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr"]
if TOUTES_VARIABLES:
    # Variables en plus par rapport au rapport. Les valeurs manquantes sont codees -1 (un arbre peut les isoler) :
    #  - driv_y_age : 88,6 % de NA (seulement defini s'il y a un 2e conducteur)
    #  - veh_years_claim_free : 71 % de NA
    #  - admi_risk_year : annee de souscription ; geo_province_fr : province (10 modalites)
    VARIABLES += ["driv_y_age", "veh_years_claim_free", "admi_risk_year", "geo_province_fr"]
    CATEGORIELLES += ["geo_province_fr"]
# Non utilisees : id, purpose (identifiants), claim_nb_tpl_bi / claim_amt_* (fuite d'information sur la reponse),
# geo_postcode_2digits et geo_munty_fr (redondantes avec latitude/longitude/province).
MTRY_GRID = list(range(1, len(VARIABLES) + 1))   # mtry = 1..p (p = nombre de variables)


if RAPIDE:
    MTRY_GRID, NODESIZE_GRID, B_MAX, N_REPEATS_PERM = [2, 5], [1000, 5000], 100, 1

# ---- 1. Donnees ---------------------------------------------------------------------
def lire(nom):
    d = pd.read_csv(os.path.join(DATA_DIR, nom), encoding="utf-8-sig")
    return d[d[CIBLE].notna() & (d["admi_risk_exposure"] > 0)].reset_index(drop=True)


def preparer(d, medianes):
    d = d.copy()
    for v in ["veh_power", "veh_weight"]:                      # 0 = valeur non renseignee -> mediane du train
        d.loc[d[v] <= 0, v] = medianes[v]
    d["veh_make_grp"] = np.where(d["veh_make"].isin(["bmw", "audi", "mercedes", "volkswagen", "opel"]), "german",
                         np.where(d["veh_make"].isin(["peugeot", "renault", "citroen"]), "french",
                         np.where(d["veh_make"] == "ford", "american", "italian")))
    d["veh_seats_grp"] = np.where(d["veh_seats"] <= 2, "small_1_2", np.where(d["veh_seats"] <= 5, "standard_3_5", "large_6_9"))
    d["driv_y_add_flg"] = (d["driv_y_add_flg"] == 1).astype(float)   # NA -> 0
    for v in ["driv_y_age", "veh_years_claim_free"]:
        if v in d: d[v] = d[v].fillna(-1)                               # manquant -> -1
    return d


train_brut, test_brut = lire("train.csv"), lire("test.csv")
medianes = {v: train_brut.loc[train_brut[v] > 0, v].median() for v in ["veh_power", "veh_weight"]}
train, test = preparer(train_brut, medianes), preparer(test_brut, medianes)

# Les variables categorielles sont codees par un entier (une colonne par variable, comme dans ranger) ;
# categories fixees sur le train.
MODALITES = {v: sorted(train[v].astype(str).unique()) for v in CATEGORIELLES}
for v in CATEGORIELLES:
    for d in (train, test):
        d[v] = pd.Categorical(d[v].astype(str), categories=MODALITES[v]).codes.astype(float)


def matrice(d):
    return np.ascontiguousarray(d[VARIABLES].to_numpy(dtype=np.float32))


X_tr, X_te = matrice(train), matrice(test)
y_tr, y_te = train[CIBLE].to_numpy(float), test[CIBLE].to_numpy(float)
e_tr, e_te = train["admi_risk_exposure"].to_numpy(float), test["admi_risk_exposure"].to_numpy(float)
f_const = y_tr.sum() / e_tr.sum()
print(f"Train : {len(train)} contrats, {int(y_tr.sum())} sinistres | Test : {len(test)} contrats, {int(y_te.sum())} sinistres")


# ---- 2. Outils ----------------------------------------------------------------------
def dev_poisson(y, mu):
    """Deviance de Poisson totale : 2 * sum( y log(y/mu) - (y - mu) )."""
    mu = np.maximum(mu, 1e-12)
    return 2.0 * np.sum(xlogy(y, y / mu) - (y - mu))


def nouvelle_foret(mtry, nodesize, B, seed=SEED, oob=False):
    # taux de sinistres y/e pondere par l'exposition e + critere de Poisson = foret Poisson avec offset (rfPoisson)
    taille = dict(min_samples_split=nodesize + 1) if NODESIZE_COMME_COURS else dict(min_samples_leaf=nodesize)
    return RandomForestRegressor(n_estimators=B, criterion="poisson", max_features=mtry,
                                 bootstrap=True, oob_score=False, n_jobs=N_JOBS, random_state=seed, **taille)


def courbe_oob(rf, B):
    """Deviance moyenne out-of-bag (train) et de test en fonction du nombre d'arbres (courbe du cours, p. 79)."""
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
            lignes.append((b, dev_poisson(y_tr[ok], s_oob[ok] / n_oob[ok] * e_tr[ok]) / ok.sum(),
                           dev_poisson(y_te, s_te / b * e_te) / len(y_te)))
    mu_oob = np.where(n_oob > 0, s_oob / np.maximum(n_oob, 1), f_const) * e_tr
    return pd.DataFrame(lignes, columns=["arbres", "oob", "test"]), mu_oob


def nb_arbres_optimal(courbe, tol=TOL_ARBRES):
    """Plus petit nombre d'arbres a partir duquel la deviance OOB reste dans +-tol (relatif) du plateau
    (plateau = moyenne de la courbe sur le dernier cinquieme des arbres). Le test n'intervient pas."""
    c = courbe[courbe.arbres >= 20]
    plat = c.oob[c.arbres >= 0.8 * c.arbres.max()].mean()
    ecart = (c.oob - plat).abs() / plat > tol            # True : encore hors du plateau
    hors = c.arbres[ecart.values]
    n = int(hors.max() + 5) if len(hors) else int(c.arbres.min())
    return min(n, int(c.arbres.max())), plat


def tracer_courbe(courbe, n_opt, titre, nom):
    c = courbe[courbe.arbres >= 10]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(c.arbres, c.oob, color="#e0594f", label="Out-of-bag (train)")
    ax.plot(c.arbres, c.test, color="#1fb5b5", label="Jeu de test (verification seulement)")
    ax.axvline(n_opt, color="b", ls="--", label=f"Nombre d'arbres retenu : {n_opt}")
    ax.set_xlabel("Nombre d'arbres"); ax.set_ylabel("Deviance de Poisson moyenne"); ax.legend()
    ax.set_title(titre); ax.grid(alpha=0.3)
    sauver(fig, nom)


def ajuster(rf, X, y, e):
    return rf.fit(X, y / e, sample_weight=e)


def mu_pred(rf, X, e):
    return rf.predict(X) * e


def sauver(fig, nom):
    fig.savefig(os.path.join(OUT_DIR, nom + ".png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, nom + ".pdf"), bbox_inches="tight")
    if AFFICHER:
        plt.show()
    plt.close(fig)


os.makedirs(OUT_DIR, exist_ok=True)

# ---- 3a. Test du nombre d'arbres (comme "optimal number of trees" du cours) -----------------------
MTRY_0, NS_0 = max(1, len(VARIABLES) // 3), NODESIZE_GRID[min(1, len(NODESIZE_GRID) - 1)]
print(f"\n=========  TEST DU NOMBRE D'ARBRES : foret d'essai mtry={MTRY_0}, nodesize={NS_0}, {B_MAX} arbres  =========")
t0 = time.time()
rf0 = ajuster(nouvelle_foret(MTRY_0, NS_0, B_MAX), X_tr, y_tr, e_tr)
courbe0, _ = courbe_oob(rf0, B_MAX)
n_essai, plateau = nb_arbres_optimal(courbe0)
print(f"Plateau de la deviance OOB : {plateau:.5f} ; nombre d'arbres a partir duquel la courbe est stable "
      f"(tolerance {100 * TOL_ARBRES:.2f} %) : {n_essai}   ({time.time() - t0:.0f} s)")
tracer_courbe(courbe0, n_essai, "Test du nombre d'arbres (foret d'essai)", "fig_nombre_arbres_essai")
if B_CV is None:
    B_CV = int(max(50, 10 * np.ceil(n_essai / 10)))
print(f"-> validation croisee avec {B_CV} arbres par foret")
del rf0

# ---- 3b. Validation croisee sur la grille (mtry, nodesize) ---------------------------
print(f"\n=========  VALIDATION CROISEE {K_FOLDS} folds : {len(MTRY_GRID) * len(NODESIZE_GRID)} configurations, "
      f"{B_CV} arbres chacune  =========")
folds = list(KFold(K_FOLDS, shuffle=True, random_state=SEED).split(X_tr))
lignes, t0 = [], time.time()
for ns in NODESIZE_GRID:
    for mtry in MTRY_GRID:
        for k, (i_a, i_v) in enumerate(folds):
            rf = ajuster(nouvelle_foret(mtry, ns, B_CV), X_tr[i_a], y_tr[i_a], e_tr[i_a])
            d = dev_poisson(y_tr[i_v], mu_pred(rf, X_tr[i_v], e_tr[i_v])) / len(i_v)   # deviance par observation
            lignes.append(dict(nodesize=ns, mtry=mtry, fold=k + 1, dev_moy=d))
        m = np.mean([r["dev_moy"] for r in lignes[-K_FOLDS:]])
        print(f"nodesize={ns:>6}  mtry={mtry:>2}  deviance moyenne CV = {m:.5f}   ({time.time() - t0:.0f} s)")
cv = pd.DataFrame(lignes)
cv.to_csv(os.path.join(OUT_DIR, "cv_resultats_bruts.csv"), index=False)
resume = cv.groupby(["nodesize", "mtry"])["dev_moy"].agg(["mean", "std"]).reset_index().sort_values("mean")
resume.to_csv(os.path.join(OUT_DIR, "cv_resume.csv"), index=False)
print("\nMeilleures configurations :"); print(resume.head(8).to_string(index=False))
best = resume.iloc[0]
MTRY_OPT, NS_OPT = int(best["mtry"]), int(best["nodesize"])
print(f"\n-> configuration retenue (deviance moyenne minimale) : mtry = {MTRY_OPT}, nodesize = {NS_OPT}")

# figure : boites par nodesize, points rouges = moyennes, ligne rouge = minimum global
fig, axes = plt.subplots(1, len(NODESIZE_GRID), figsize=(4 * len(NODESIZE_GRID), 4), sharey=True)
axes = np.atleast_1d(axes)
for ax, ns in zip(axes, NODESIZE_GRID):
    sub = cv[cv.nodesize == ns]
    ax.boxplot([sub[sub.mtry == m]["dev_moy"] for m in MTRY_GRID], positions=range(len(MTRY_GRID)), widths=0.6)
    ax.plot(range(len(MTRY_GRID)), [sub[sub.mtry == m]["dev_moy"].mean() for m in MTRY_GRID], "r.", ms=7)
    ax.axhline(best["mean"], color="red", ls=":")
    ax.set_xticks(range(len(MTRY_GRID))); ax.set_xticklabels(MTRY_GRID, fontsize=7)
    ax.set_title(f"nodesize = {ns}"); ax.set_xlabel("mtry")
axes[0].set_ylabel("Deviance de Poisson par observation")
fig.suptitle(f"Resultats de validation croisee ({K_FOLDS} folds)")
sauver(fig, "fig_cv_mtry_nodesize")

# ---- 4. Foret optimale : nombre d'arbres, OOB et test ------------------------------------
print(f"\n=========  FORET FINALE : mtry={MTRY_OPT}, nodesize={NS_OPT}, {B_MAX} arbres puis reduction au nombre optimal  =========")
t0 = time.time()
rf = ajuster(nouvelle_foret(MTRY_OPT, NS_OPT, B_MAX), X_tr, y_tr, e_tr)
samples_all = rf.estimators_samples_            # indices "in-bag" de chaque arbre
courbe, _ = courbe_oob(rf, B_MAX)
B_OPT, plateau = nb_arbres_optimal(courbe)
print(f"Ajustement : {time.time() - t0:.0f} s ; plateau OOB = {plateau:.5f} ; nombre d'arbres retenu = {B_OPT}")
courbe.to_csv(os.path.join(OUT_DIR, "deviance_vs_arbres.csv"), index=False)
tracer_courbe(courbe, B_OPT, "Evolution de la deviance moyenne en fonction du nombre d'arbres", "fig_deviance_vs_arbres")
rf.estimators_ = rf.estimators_[:B_OPT]; rf.n_estimators = B_OPT            # on garde les B_OPT premiers arbres
samples = samples_all[:B_OPT]
_, mu_oob = courbe_oob(rf, B_OPT)                                           # prediction OOB de chaque contrat
joblib.dump(rf, os.path.join(OUT_DIR, "foret_finale.joblib"), compress=3)

# ---- 5. Importance par permutation sur les observations OUT-OF-BAG (cours p. 72-73) -------------
print("\n=========  IMPORTANCE PAR PERMUTATION (observations out-of-bag, arbre par arbre)  =========")
rng = np.random.default_rng(SEED)
aug = np.zeros(len(VARIABLES))
for arbre, ins in zip(rf.estimators_, samples):
    oob = np.ones(len(y_tr), bool); oob[ins] = False
    Xo, yo, eo = X_tr[oob], y_tr[oob], e_tr[oob]
    base = dev_poisson(yo, arbre.predict(Xo, check_input=False) * eo) / len(yo)
    for j in range(len(VARIABLES)):
        Xp = Xo.copy(); Xp[:, j] = rng.permutation(Xp[:, j])               # modalites permutees dans l'OOB de cet arbre
        aug[j] += dev_poisson(yo, arbre.predict(Xp, check_input=False) * eo) / len(yo) - base
imp = pd.DataFrame({"variable": VARIABLES, "importance": aug / B_OPT}).sort_values("importance", ascending=False)
imp.to_csv(os.path.join(OUT_DIR, "importance_permutation.csv"), index=False)
print(imp.to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 5))
ii = imp.iloc[::-1]
ax.barh(ii.variable, ii.importance, color="#bbbbbb"); ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("Importance par permutation OOB (hausse de la deviance moyenne)")
ax.set_title(f"Importance des variables - Random Forest ({CIBLE})")
sauver(fig, "fig_importance_variables")

# ---- 6. Dependances partielles (sur le train, comme partialPlot(optimal_rf, training.set, ...)) ----
print("\n=========  DEPENDANCES PARTIELLES  =========")
n_pdp = min(5000, len(y_tr))
idx = np.random.default_rng(SEED).choice(len(y_tr), n_pdp, replace=False)
Xs, es = X_tr[idx], e_tr[idx]
f_glob = f_const


def pdp(j, grille):
    out = []
    for g in grille:
        Xg = Xs.copy(); Xg[:, j] = g
        out.append(float((rf.predict(Xg) * es).sum() / es.sum()))        # frequence annuelle moyenne (exposition 1)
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
    ax.axhline(f_glob, color="red", ls=":", lw=0.8); ax.set_title(v, fontsize=10)
for ax in axes[len(VARIABLES):]:
    ax.axis("off")
fig.suptitle("Dependances partielles (frequence predite, jeu d'apprentissage)", y=1.0)
fig.tight_layout()
sauver(fig, "fig_dependances_partielles")

# ---- 7. Evaluation train / OOB / test + calibration ---------------------------------
print("\n=========  EVALUATION  =========")
mu_tr_in = mu_pred(rf, X_tr, e_tr)
mu_te = mu_pred(rf, X_te, e_te)


def bilan(nom, y, e, mu, f0=None):
    f0 = y.sum() / e.sum() if f0 is None else f0   # reference = frequence moyenne de l'echantillon evalue (comme GAM et reseau)
    d = dev_poisson(y, mu)
    return dict(echantillon=nom, n=len(y), sinistres_obs=int(y.sum()), sinistres_pred=round(mu.sum(), 1),
                freq_obs=round(y.sum() / e.sum(), 5), freq_pred=round(mu.sum() / e.sum(), 5),
                biais_global=round(mu.sum() / y.sum(), 3), deviance=round(d, 2), deviance_moyenne=round(d / len(y), 5),
                pct_deviance_expliquee=round(100 * (1 - d / dev_poisson(y, e * f0)), 2))


res = pd.DataFrame([bilan("train (in-sample)", y_tr, e_tr, mu_tr_in),
                    bilan("train (out-of-bag)", y_tr, e_tr, mu_oob),
                    bilan("test", y_te, e_te, mu_te)])
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT_DIR, "tableau_evaluation.csv"), index=False)
print("\nBiais global = frequence predite / frequence observee (>1 : surestimation).")
print("Le train in-sample est optimiste (la foret a vu ces donnees) : comparer le test a l'OOB.")


def courbe_calib(ax, y, e, mu, titre, G=10):
    g = pd.qcut(pd.Series(mu / e).rank(method="first"), G, labels=False)
    obs = pd.Series(y).groupby(g).sum() / pd.Series(e).groupby(g).sum()
    pre = pd.Series(mu).groupby(g).sum() / pd.Series(e).groupby(g).sum()
    ax.plot(range(1, G + 1), obs.values, "k:", marker="o"); ax.plot(range(1, G + 1), pre.values, "b-", marker="o")
    ax.set_title(titre, fontsize=10); ax.set_xlabel("Groupe de risque predit (1 = plus faible)")
    ax.set_ylabel("Frequence de sinistres"); ax.grid(alpha=0.3)


fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
courbe_calib(axes[0], y_tr, e_tr, mu_oob, "Train (out-of-bag) : observee (pointilles) vs predite (bleu)")
courbe_calib(axes[1], y_te, e_te, mu_te, "Test : observee (pointilles) vs predite (bleu)")
sauver(fig, "fig_observe_vs_predit")

# ---- 8. Comparaison avec un arbre de regression seul (cours : Tree vs RF) ------------------
if COMPARER_ARBRE:
    from sklearn.tree import DecisionTreeRegressor
    print("\n=========  ARBRE DE REGRESSION SEUL (Poisson, elague par validation croisee)  =========")
    mk = lambda alpha: DecisionTreeRegressor(criterion="poisson", min_samples_leaf=100, ccp_alpha=alpha, random_state=SEED)
    chemin = mk(0.0).cost_complexity_pruning_path(X_tr, y_tr / e_tr, sample_weight=e_tr).ccp_alphas[:-1]
    alphas = np.unique(np.quantile(chemin, np.linspace(0.0, 0.995, 25)))
    err_cv = []
    for al in alphas:
        d = [dev_poisson(y_tr[i_v], mk(al).fit(X_tr[i_a], y_tr[i_a] / e_tr[i_a], sample_weight=e_tr[i_a]).predict(X_tr[i_v]) * e_tr[i_v])
             / len(i_v) for i_a, i_v in folds]
        err_cv.append(np.mean(d))
    al_opt = alphas[int(np.argmin(err_cv))]
    arbre = mk(al_opt).fit(X_tr, y_tr / e_tr, sample_weight=e_tr)
    d_te_arbre = dev_poisson(y_te, arbre.predict(X_te) * e_te) / len(y_te)
    d_te_rf = dev_poisson(y_te, mu_te) / len(y_te)
    d_oob_rf = dev_poisson(y_tr, mu_oob) / len(y_tr)
    comp = pd.DataFrame([dict(modele="Arbre seul", feuilles=arbre.get_n_leaves(), erreur_CV_ou_OOB=round(min(err_cv), 5), erreur_test=round(d_te_arbre, 5)),
                         dict(modele="Random forest", feuilles=np.nan, erreur_CV_ou_OOB=round(d_oob_rf, 5), erreur_test=round(d_te_rf, 5))])
    print(comp.to_string(index=False))
    print("(Err = deviance moyenne par observation ; plus petit = mieux ; le gradient boosting est dans son propre script.)")
    comp.to_csv(os.path.join(OUT_DIR, "comparaison_arbre_foret.csv"), index=False)

print("\nTermine. Fichiers enregistres dans :", os.path.abspath(OUT_DIR))
print(sorted(os.listdir(OUT_DIR)))
