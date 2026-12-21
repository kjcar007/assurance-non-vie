# =====================================================================================
#  Gradient Boosting (Poisson) pour la frequence de sinistres - methodologie du cours / du rapport
#  (Assurance Non-Vie 2, partie "Gradient boosting models", package gbm)
#
#   1. Modele : arbres boostes, loi de Poisson, lien log, offset log(exposition)
#      (LightGBM = equivalent Python de gbm : objective "poisson", init_score = log(exposition),
#       bag fraction 50 %, arbres a (profondeur d'interaction + 1) feuilles comme gbm)
#   2. Grille du cours : interaction depth x n.minobsinnode (1000, 500, 100), shrinkage 0,01 ;
#      B = 5000 arbres (materiels) / 3000 (corporels)
#   3. Pour chaque modele : courbes de deviance de Poisson apprentissage / validation en fonction du nombre
#      d'arbres ; nombre optimal d'arbres = minimum de la deviance de validation (gbm.perf(method="test"))
#   4. Modele retenu = erreur de generalisation minimale au nombre optimal d'arbres ; puis raffinement avec
#      shrinkage 0,001 (cours : 0,01 et 0,001), 10 fois plus d'arbres, sur le meilleur modele seulement
#   5. Importance relative des variables, dependances partielles (echelle du predicteur lineaire),
#      statistique H de Friedman (interactions) et dependance partielle a 2 variables
#   6. Evaluation : Dev_train, Err = Dev/n, Dev_val, deviance de test, biais global, observe vs predit (10 groupes)
#
#  VALIDATION = "cv" (par defaut) : validation croisee K_FOLDS sur le train : aucun morceau du train n'est mis de cote,
#                        chaque contrat sert tour a tour a l'ajustement et a la validation (5 fois plus long)
#  VALIDATION = "split"  : un seul decoupage 80 % / 20 % du train (train.fraction = 0.8 du cours), plus rapide
#  Dans les deux cas test.csv ne sert qu'a verifier et le modele final est re-estime sur TOUT le train
#  avec le nombre optimal d'arbres.
#
#  Lancer le fichier en entier :   python gradient_boosting_projet.py     (ou "Run" dans PyCharm)
#  Installation (une fois) :       python -m pip install lightgbm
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
from sklearn.model_selection import KFold, train_test_split
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ---- 0. Parametres ------------------------------------------------------------------
DATA_DIR = r"C:/Users/melis/PycharmProjects/assurance-non-vie"   # dossier avec train.csv / test.csv
CIBLE = "claim_nb_tpl_md"        # "claim_nb_tpl_md" (materiels) ou "claim_nb_tpl_bi" (corporels)
VALIDATION = "cv"                # "cv" : validation croisee sur le train (pas de nouveau decoupage fixe) ou "split" (80/20 du cours)
K_FOLDS = 5
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10]      # profondeur d'interaction 1..10 (cours : 1, 2, 5, 10 puis 4, 6, 8, 10)
SHRINKAGE = 0.01
BAG_FRACTION = 0.5
B_ARBRES = 5000 if CIBLE == "claim_nb_tpl_md" else 3000      # rapport : 5000 (materiels), 3000 (corporels)
MIN_OBS_GRID = [1000, 500, 100]  # n.minobsinnode de gbm (cours : 1000, 500, 100)
REFINER_SHRINKAGE = True         # teste aussi shrinkage = 0,001 (10x plus d'arbres) sur le meilleur modele
SHRINKAGE_FIN = 0.001
N_THREADS = 2                    # -1 = tous les coeurs
SEED = 123
AFFICHER = False                 # True : affiche aussi les figures a l'ecran
RAPIDE = False                   # True : petit test (3 profondeurs, 300 arbres, 3 folds)
OUT_DIR = os.path.join(DATA_DIR, f"resultats_gbm_{CIBLE}")
MIN_OBS_OPT, SHRINK_OPT = MIN_OBS_GRID[0], SHRINKAGE     # mis a jour apres la selection

if RAPIDE:
    DEPTHS, MIN_OBS_GRID, B_ARBRES, K_FOLDS, REFINER_SHRINKAGE = [1, 3], [1000, 100], 300, 3, False

VARIABLES = ["veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority", "driv_m_age",
             "driv_y_add_flg", "geo_postcode_lat", "geo_postcode_lng",
             "veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr",
             "driv_y_age", "veh_years_claim_free", "admi_risk_year", "geo_province_fr"]
CATEGORIELLES = ["veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr", "geo_province_fr"]
# Les manquants de driv_y_age (88,6 %) et veh_years_claim_free (71 %) restent NaN : LightGBM les traite
# directement (comme gbm). Non utilisees : id, purpose, montants et autre comptage (fuite d'information).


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
    d["driv_y_add_flg"] = (d["driv_y_add_flg"] == 1).astype(float)
    return d


train_brut, test_brut = lire("train.csv"), lire("test.csv")
medianes = {v: train_brut.loc[train_brut[v] > 0, v].median() for v in ["veh_power", "veh_weight"]}
train, test = preparer(train_brut, medianes), preparer(test_brut, medianes)
MODALITES = {v: sorted(train[v].astype(str).unique()) for v in CATEGORIELLES}


def matrice(d):
    X = d[VARIABLES].copy()
    for v in CATEGORIELLES:                      # categories fixees sur le train
        X[v] = pd.Categorical(d[v].astype(str), categories=MODALITES[v])
    return X.reset_index(drop=True)


X_tr, X_te = matrice(train), matrice(test)
y_tr, y_te = train[CIBLE].to_numpy(float), test[CIBLE].to_numpy(float)
e_tr, e_te = train["admi_risk_exposure"].to_numpy(float), test["admi_risk_exposure"].to_numpy(float)
print(f"Train : {len(train)} contrats, {int(y_tr.sum())} sinistres | Test : {len(test)} contrats, {int(y_te.sum())} sinistres")
os.makedirs(OUT_DIR, exist_ok=True)


# ---- 2. Outils ----------------------------------------------------------------------
def dev_poisson(y, mu):
    mu = np.maximum(mu, 1e-12)
    return 2.0 * np.sum(xlogy(y, y / mu) - (y - mu))


def sauver(fig, nom):
    fig.savefig(os.path.join(OUT_DIR, nom + ".png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, nom + ".pdf"), bbox_inches="tight")
    if AFFICHER:
        plt.show()
    plt.close(fig)


def parametres(depth, minobs, shrink, seed=SEED):
    # interaction.depth = d (d coupures par arbre) <-> arbres a d + 1 feuilles
    return dict(objective="poisson", metric="poisson", learning_rate=shrink, num_leaves=depth + 1, max_depth=-1,
                bagging_fraction=BAG_FRACTION, bagging_freq=1, min_data_in_leaf=minobs,
                min_sum_hessian_in_leaf=0.0, num_threads=N_THREADS, seed=seed, verbosity=-1,
                max_delta_step=0.7, deterministic=True, force_row_wise=True)


def ajuster(depth, X, y, e, B, X_val=None, y_val=None, e_val=None, minobs=None, shrink=None):
    """Ajuste B arbres. Comme gbm, le modele part d'une constante (mu_0 = frequence moyenne de l'echantillon
    d'apprentissage) : init_score = log(exposition) + log(mu_0). Si un jeu de validation est donne, renvoie aussi les
    deviances MOYENNES (par observation) d'apprentissage / validation a chaque iteration. Le metrique "poisson" de
    LightGBM vaut mu - y log(mu) en moyenne : deviance moyenne = 2 * metrique + 2 * moyenne(y log y - y)."""
    minobs = MIN_OBS_OPT if minobs is None else minobs
    shrink = SHRINK_OPT if shrink is None else shrink
    f0 = y.sum() / e.sum()
    d_tr = lgb.Dataset(X, label=y, init_score=np.log(e * f0), categorical_feature=CATEGORIELLES, free_raw_data=False)
    if X_val is None:
        bst = lgb.train(parametres(depth, minobs, shrink), d_tr, num_boost_round=B); bst.f0 = f0
        return bst, None
    d_va = lgb.Dataset(X_val, label=y_val, init_score=np.log(e_val * f0), categorical_feature=CATEGORIELLES,
                       reference=d_tr, free_raw_data=False)
    res = {}
    bst = lgb.train(parametres(depth, minobs, shrink), d_tr, num_boost_round=B, valid_sets=[d_tr, d_va], valid_names=["train", "val"],
                    callbacks=[lgb.record_evaluation(res)])
    bst.f0 = f0
    cst_tr, cst_va = 2 * np.mean(xlogy(y, y) - y), 2 * np.mean(xlogy(y_val, y_val) - y_val)
    return bst, (2 * np.array(res["train"]["poisson"]) + cst_tr, 2 * np.array(res["val"]["poisson"]) + cst_va)


def mu_pred(bst, X, e, n=None):
    return np.exp(bst.predict(X, raw_score=True, num_iteration=n)) * bst.f0 * e


# ---- 3. Choix de la profondeur et du nombre d'arbres --------------------------------
if VALIDATION == "split":
    i_a, i_v = train_test_split(np.arange(len(y_tr)), test_size=0.2, random_state=SEED)
    decoupages = [(i_a, i_v)]
    print(f"\nValidation : un decoupage 80/20 du train ({len(i_a)} / {len(i_v)} contrats), comme dans le rapport")
else:
    decoupages = list(KFold(K_FOLDS, shuffle=True, random_state=SEED).split(X_tr))
    print(f"\nValidation : validation croisee {K_FOLDS} folds sur le train")

print(f"=========  GRILLE : {len(DEPTHS)} profondeurs x {len(MIN_OBS_GRID)} tailles de noeud (n.minobsinnode), shrinkage {SHRINKAGE}, "
      f"bag fraction {BAG_FRACTION}, {B_ARBRES} arbres  =========")
courbes_tr, courbes_va, grille, t0 = {}, {}, [], time.time()
for minobs in MIN_OBS_GRID:
    for depth in DEPTHS:
        ctr, cva = [], []
        for a, v in decoupages:
            _, (dtr, dva) = ajuster(depth, X_tr.iloc[a], y_tr[a], e_tr[a], B_ARBRES, X_tr.iloc[v], y_tr[v], e_tr[v],
                                    minobs=minobs, shrink=SHRINKAGE)
            ctr.append(dtr); cva.append(dva)
        cle = (depth, minobs)
        courbes_tr[cle], courbes_va[cle] = np.mean(ctr, axis=0), np.mean(cva, axis=0)
        n_opt = int(np.argmin(courbes_va[cle])) + 1
        grille.append(dict(modele=len(grille) + 1, interaction_depth=depth, n_minobsinnode=minobs, shrinkage=SHRINKAGE,
                           arbres_optimaux=n_opt, erreur_validation=float(courbes_va[cle][n_opt - 1]),
                           erreur_apprentissage=float(courbes_tr[cle][n_opt - 1])))
        print(f"modele {len(grille):>2} : interaction depth = {depth:>2}, n.minobsinnode = {minobs:>4} : arbres optimaux = "
              f"{n_opt:>5}, deviance moyenne de validation = {courbes_va[cle][n_opt - 1]:.5f}   ({time.time() - t0:.0f} s)")
grille = pd.DataFrame(grille)
best = grille.loc[grille["erreur_validation"].idxmin()]
D_OPT, M_OPT, N_OPT = int(best["interaction_depth"]), int(best["n_minobsinnode"]), int(best["arbres_optimaux"])
S_OPT, B_TOT = SHRINKAGE, B_ARBRES
courbe_va_opt, courbe_tr_opt = courbes_va[(D_OPT, M_OPT)], courbes_tr[(D_OPT, M_OPT)]
print(f"\n-> modele retenu : interaction depth = {D_OPT}, n.minobsinnode = {M_OPT}, shrinkage = {SHRINKAGE}, {N_OPT} arbres "
      f"(erreur de validation minimale = {best['erreur_validation']:.5f})")
if N_OPT >= B_ARBRES - 5:
    print("   ATTENTION : l'optimum est atteint au dernier arbre : augmenter B_ARBRES.")

if REFINER_SHRINKAGE:        # cours : shrinkage 0,01 et 0,001 ; on teste 0,001 sur le meilleur modele seulement
    B_FIN = int(B_ARBRES * SHRINKAGE / SHRINKAGE_FIN)
    print(f"\nRaffinement : shrinkage {SHRINKAGE_FIN} sur le meilleur modele ({B_FIN} arbres) ...")
    ctr, cva = [], []
    for a, v in decoupages:
        _, (dtr, dva) = ajuster(D_OPT, X_tr.iloc[a], y_tr[a], e_tr[a], B_FIN, X_tr.iloc[v], y_tr[v], e_tr[v],
                                minobs=M_OPT, shrink=SHRINKAGE_FIN)
        ctr.append(dtr); cva.append(dva)
    cva, ctr = np.mean(cva, axis=0), np.mean(ctr, axis=0)
    n_fin = int(np.argmin(cva)) + 1
    print(f"   shrinkage {SHRINKAGE_FIN} : {n_fin} arbres, erreur de validation = {cva[n_fin - 1]:.5f} "
          f"(contre {best['erreur_validation']:.5f} avec {SHRINKAGE})")
    grille = pd.concat([grille, pd.DataFrame([dict(modele=len(grille) + 1, interaction_depth=D_OPT, n_minobsinnode=M_OPT,
                        shrinkage=SHRINKAGE_FIN, arbres_optimaux=n_fin, erreur_validation=float(cva[n_fin - 1]),
                        erreur_apprentissage=float(ctr[n_fin - 1]))])], ignore_index=True)
    if cva[n_fin - 1] < best["erreur_validation"]:
        S_OPT, N_OPT, B_TOT = SHRINKAGE_FIN, n_fin, B_FIN
        courbe_va_opt, courbe_tr_opt = cva, ctr
        print(f"   -> shrinkage {SHRINKAGE_FIN} retenu")
    else:
        print(f"   -> on garde le shrinkage {SHRINKAGE}")
MIN_OBS_OPT, SHRINK_OPT = M_OPT, S_OPT
grille.to_csv(os.path.join(OUT_DIR, "grille_modeles_gbm.csv"), index=False)
print(f"\n=> MODELE FINAL RETENU : interaction depth = {D_OPT}, n.minobsinnode = {M_OPT}, shrinkage = {S_OPT}, {N_OPT} arbres")

# figure 1 : nombre optimal d'arbres selon le modele (cours : "optimal number of trees")
g1 = grille[grille.shrinkage == SHRINKAGE]
fig, ax = plt.subplots(figsize=(7, 4))
for mo, c in zip(MIN_OBS_GRID, ["#1f77b4", "#e0594f", "#2ca02c", "#9467bd"]):
    gm = g1[g1.n_minobsinnode == mo]
    ax.plot(gm.modele, gm.arbres_optimaux, "o", color=c, label=f"n.minobsinnode = {mo}")
ax.set_xlabel("model"); ax.set_ylabel("optimal number of trees"); ax.legend(fontsize=8); ax.set_title("Nombre optimal d'arbres")
sauver(fig, "fig_nombre_optimal_arbres")

# figure 2 : courbes de deviance : noir = apprentissage, rouge = validation, trait bleu = optimum
cles = list(courbes_va.keys())
nc = 5; nl = int(np.ceil(len(cles) / nc))
fig, axes = plt.subplots(nl, nc, figsize=(3.2 * nc, 3 * nl), squeeze=False)
for ax, cle in zip(axes.ravel(), cles):
    ax.plot(courbes_tr[cle], "k", lw=0.9); ax.plot(courbes_va[cle], "r", lw=0.9)
    ax.axvline(int(np.argmin(courbes_va[cle])) + 1, color="b", ls="--")
    ax.set_title(f"ID = {cle[0]}, minobs = {cle[1]}", fontsize=8); ax.set_xlabel("Iteration", fontsize=7)
    ax.set_ylabel("Deviance de Poisson", fontsize=7); ax.tick_params(labelsize=6)
for ax in axes.ravel()[len(cles):]:
    ax.axis("off")
fig.suptitle("Erreur de prediction : apprentissage (noir) et validation (rouge)")
fig.tight_layout(); sauver(fig, "fig_courbes_deviance")

# figure 3 : erreur de generalisation selon le modele
fig, ax = plt.subplots(figsize=(7, 4))
for mo, c in zip(MIN_OBS_GRID, ["#1f77b4", "#e0594f", "#2ca02c", "#9467bd"]):
    gm = g1[g1.n_minobsinnode == mo]
    ax.plot(gm.modele, gm.erreur_validation, "o", color=c, label=f"n.minobsinnode = {mo}")
ax.set_xlabel("model"); ax.set_ylabel("prediction error (deviance moyenne de validation)"); ax.legend(fontsize=8)
ax.set_title("Erreur de generalisation")
sauver(fig, "fig_erreur_generalisation")

# ---- 4. Modele final : tout le train, profondeur et nombre d'arbres retenus ------------
print(f"\n=========  MODELE FINAL : interaction depth = {D_OPT}, minobs = {M_OPT}, shrinkage = {S_OPT}, {N_OPT} arbres, ajuste sur TOUT le train  =========")
bst, _ = ajuster(D_OPT, X_tr, y_tr, e_tr, N_OPT)
bst.save_model(os.path.join(OUT_DIR, "gbm_final.txt"))

# ---- 5. Importance relative des variables (reduction de la deviance, agregee sur les arbres) -----------
gain = bst.feature_importance(importance_type="gain")
imp = pd.DataFrame({"variable": VARIABLES, "importance_relative_pct": 100 * gain / gain.sum()})
imp = imp.sort_values("importance_relative_pct", ascending=False).reset_index(drop=True)
imp.to_csv(os.path.join(OUT_DIR, "importance_relative.csv"), index=False)
print("\nImportance relative des variables (%) :")
print(imp.round(2).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 5.5))
ii = imp.iloc[::-1]
ax.barh(ii.variable, ii.importance_relative_pct, color="#bbbbbb"); ax.set_xlabel("Importance relative (%)")
ax.set_title(f"Importance relative des variables - GBM ({CIBLE})")
sauver(fig, "fig_importance_relative")

# ---- 6. Dependances partielles (echelle du predicteur lineaire, comme plot.gbm) ----------------------
print("\n=========  DEPENDANCES PARTIELLES  =========")
idx = np.random.default_rng(SEED).choice(len(y_tr), min(5000, len(y_tr)), replace=False)
Xs = X_tr.iloc[idx].reset_index(drop=True)


def pdp(v, grille_v):
    out = []
    for g in grille_v:
        Xg = Xs.copy(); Xg[v] = g if v not in CATEGORIELLES else pd.Categorical([g] * len(Xg), categories=MODALITES[v])
        out.append(float(np.mean(bst.predict(Xg, raw_score=True))) + np.log(bst.f0))   # predicteur lineaire (log de la frequence)
    return np.array(out)


ordre = list(imp.variable)
ncol = 4; nrow = int(np.ceil(len(ordre) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow)); axes = axes.ravel()
for ax, v in zip(axes, ordre):
    if v in CATEGORIELLES:
        ax.plot(MODALITES[v], pdp(v, MODALITES[v]), "o", color="teal"); ax.tick_params(axis="x", rotation=60, labelsize=7)
    else:
        g = np.unique(np.quantile(X_tr[v].dropna(), np.linspace(0.01, 0.99, 40)))
        ax.plot(g, pdp(v, g), color="steelblue")
    ax.set_title(f"Partial dependence: {v}", fontsize=9); ax.set_ylabel("Effet moyen sur la prediction", fontsize=8)
for ax in axes[len(ordre):]:
    ax.axis("off")
fig.tight_layout(); sauver(fig, "fig_dependances_partielles")

# ---- 6b. Interactions : statistique H de Friedman (interact.gbm) et dependance partielle a 2 variables ----
print("\n=========  INTERACTIONS (statistique H de Friedman, 6 variables les plus importantes)  =========")
N_H = 300
Xh = X_tr.iloc[np.random.default_rng(SEED + 1).choice(len(y_tr), N_H, replace=False)].reset_index(drop=True)


def _remplacer(B, noms, valeurs):
    for v, val in zip(noms, valeurs):
        B[v] = pd.Categorical(val.astype(str), categories=MODALITES[v]) if v in CATEGORIELLES else val
    return B


def pd_aux_points(noms):
    """PD (predicteur lineaire) de l'ensemble 'noms' evaluee en chacun des N_H points : moyenne sur les N_H autres lignes."""
    B = pd.concat([Xh] * N_H, ignore_index=True)
    vals = [np.repeat(Xh[v].to_numpy(), N_H) for v in noms]
    B = _remplacer(B, noms, vals)
    return bst.predict(B, raw_score=True).reshape(N_H, N_H).mean(axis=1)


top = list(imp.variable[:6])
f1 = {v: pd_aux_points([v]) for v in top}
f1 = {v: f - f.mean() for v, f in f1.items()}
Hs = []
for i, v1 in enumerate(top):
    for v2 in top[i + 1:]:
        f12 = pd_aux_points([v1, v2]); f12 = f12 - f12.mean()
        Hs.append((v1, v2, float(np.sqrt(np.sum((f12 - f1[v1] - f1[v2]) ** 2) / max(np.sum(f12 ** 2), 1e-12)))))
H = pd.DataFrame(Hs, columns=["var1", "var2", "H"]).sort_values("H", ascending=False)
H.to_csv(os.path.join(OUT_DIR, "interactions_H_friedman.csv"), index=False)
print(H.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(6, 5))
M = pd.DataFrame(np.nan, index=top, columns=top)
for _, r in H.iterrows():
    M.loc[r.var1, r.var2] = M.loc[r.var2, r.var1] = r.H
im = ax.imshow(M.values.astype(float), cmap="Reds", vmin=0)
ax.set_xticks(range(len(top))); ax.set_xticklabels(top, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=8)
fig.colorbar(im, label="H de Friedman"); ax.set_title("Interactions entre variables")
sauver(fig, "fig_interactions_H")

# dependance partielle a deux variables pour le couple le plus interactif
v1, v2 = H.iloc[0].var1, H.iloc[0].var2
Xg2 = X_tr.iloc[idx[:1000]].reset_index(drop=True)


def grille_var(v):
    return MODALITES[v] if v in CATEGORIELLES else np.unique(np.quantile(X_tr[v].dropna(), np.linspace(0.02, 0.98, 15)))


g1_, g2_ = grille_var(v1), grille_var(v2)
Z = np.zeros((len(g1_), len(g2_)))
for a_, ga in enumerate(g1_):
    for b_, gb in enumerate(g2_):
        B = Xg2.copy(); B = _remplacer(B, [v1, v2], [np.repeat(ga, len(B)), np.repeat(gb, len(B))])
        Z[a_, b_] = float(np.mean(bst.predict(B, raw_score=True))) + np.log(bst.f0)
fig, ax = plt.subplots(figsize=(7, 4.5))
if v1 not in CATEGORIELLES and v2 not in CATEGORIELLES:
    cs = ax.contourf(g2_, g1_, Z, 15, cmap="viridis"); fig.colorbar(cs, label="f(x1, x2)")
    ax.set_xlabel(v2); ax.set_ylabel(v1)
elif v1 in CATEGORIELLES and v2 in CATEGORIELLES:
    im = ax.imshow(Z, cmap="viridis"); fig.colorbar(im)
    ax.set_xticks(range(len(g2_))); ax.set_xticklabels(g2_, rotation=60, fontsize=7)
    ax.set_yticks(range(len(g1_))); ax.set_yticklabels(g1_, fontsize=7)
else:
    cat_first = v1 in CATEGORIELLES
    for k, lab in enumerate(g1_ if cat_first else g2_):
        ax.plot(g2_ if cat_first else g1_, Z[k] if cat_first else Z[:, k], label=str(lab))
    ax.set_xlabel(v2 if cat_first else v1); ax.set_ylabel("f(x1, x2)"); ax.legend(fontsize=7, title=v1 if cat_first else v2)
ax.set_title(f"Dependance partielle : {v1} - {v2} (H = {H.iloc[0].H:.3f})")
sauver(fig, "fig_dependance_partielle_2d")

# ---- 7. Evaluation : apprentissage / validation / test ----------------------------------
print("\n=========  EVALUATION  =========")
# predictions "hors echantillon" du train (validation) au modele retenu : sert au graphique et a Dev_val
mu_oof = np.zeros(len(y_tr))
for a, v in decoupages:
    b, _ = ajuster(D_OPT, X_tr.iloc[a], y_tr[a], e_tr[a], N_OPT)
    mu_oof[v] = mu_pred(b, X_tr.iloc[v], e_tr[v])
oof_ok = np.zeros(len(y_tr), bool)
for _, v in decoupages:
    oof_ok[v] = True
mu_tr_in, mu_te = mu_pred(bst, X_tr, e_tr), mu_pred(bst, X_te, e_te)


def bilan(nom, y, e, mu):
    f0 = y.sum() / e.sum()                      # reference = frequence moyenne de l'echantillon evalue (comme GAM / RF / reseau)
    d = dev_poisson(y, mu)
    return dict(echantillon=nom, n=len(y), sinistres_obs=int(y.sum()), sinistres_pred=round(mu.sum(), 1),
                freq_obs=round(y.sum() / e.sum(), 5), freq_pred=round(mu.sum() / e.sum(), 5),
                biais_global=round(mu.sum() / y.sum(), 3), Dev=round(d, 2), Err_Dev_par_obs=round(d / len(y), 5),
                pct_deviance_expliquee=round(100 * (1 - d / dev_poisson(y, e * f0)), 2))


res = pd.DataFrame([bilan("train (in-sample)", y_tr, e_tr, mu_tr_in),
                    bilan("train (validation)" if VALIDATION == "split" else "train (hors fold, CV)",
                          y_tr[oof_ok], e_tr[oof_ok], mu_oof[oof_ok]),
                    bilan("test", y_te, e_te, mu_te)])
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT_DIR, "tableau_evaluation.csv"), index=False)
print("\nErr = Dev / n (comme dans le rapport). Biais global = frequence predite / observee (>1 : surestimation).")
print("Le train in-sample est optimiste : comparer le test a la ligne de validation.")

# deviance de test en fonction du nombre d'arbres (diagnostic de sur-apprentissage, rien n'en depend)
pas = sorted(set(list(range(1, 51)) + list(range(50, N_OPT * 3 + 1, max(1, N_OPT // 40)))))
pas = [k for k in pas if k <= B_TOT]
b_long, _ = ajuster(D_OPT, X_tr, y_tr, e_tr, min(B_TOT, max(N_OPT * 3, N_OPT + 50)))
courbe_te = [(k, dev_poisson(y_te, mu_pred(b_long, X_te, e_te, k)) / len(y_te)) for k in pas if k <= b_long.current_iteration()]
courbe_te = pd.DataFrame(courbe_te, columns=["arbres", "deviance_test_par_obs"])
courbe_te.to_csv(os.path.join(OUT_DIR, "deviance_test_vs_arbres.csv"), index=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(courbe_va_opt, "r", lw=0.9, label="Validation (train)")
ax.plot(courbe_te.arbres, courbe_te.deviance_test_par_obs, color="#1fb5b5", label="Test")
ax.axvline(N_OPT, color="b", ls="--", label=f"Optimum ({N_OPT} arbres)")
ax.set_xlim(0, min(B_TOT, N_OPT * 3)); ax.set_xlabel("Nombre d'arbres"); ax.set_ylabel("Deviance de Poisson moyenne")
ax.set_title(f"Interaction depth = {D_OPT} : validation vs test"); ax.legend(); ax.grid(alpha=0.3)
sauver(fig, "fig_validation_vs_test")

pd.DataFrame({"id": test["id"] if "id" in test else np.arange(len(test)), "exposition": e_te,
              "freq_gbm": mu_te / e_te}).to_csv(os.path.join(OUT_DIR, "predictions_test.csv"), index=False)


def courbe_calib(ax, y, e, mu, titre, G=10):
    g = pd.qcut(pd.Series(mu / e).rank(method="first"), G, labels=False)
    obs = pd.Series(y).groupby(g).sum() / pd.Series(e).groupby(g).sum()
    pre = pd.Series(mu).groupby(g).sum() / pd.Series(e).groupby(g).sum()
    ax.plot(range(1, G + 1), obs.values, "k:", marker="o"); ax.plot(range(1, G + 1), pre.values, "b-", marker="o")
    ax.set_title(titre, fontsize=10); ax.set_xlabel("Groupe de risque predit (1 = plus faible)")
    ax.set_ylabel("Frequence de sinistres"); ax.grid(alpha=0.3)


fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
courbe_calib(axes[0], y_tr[oof_ok], e_tr[oof_ok], mu_oof[oof_ok], "Train (hors echantillon) : observee (pointilles) vs predite (bleu)")
courbe_calib(axes[1], y_te, e_te, mu_te, "Test : observee (pointilles) vs predite (bleu)")
sauver(fig, "fig_observe_vs_predit")

print("\nTermine. Fichiers enregistres dans :", os.path.abspath(OUT_DIR))
print(sorted(os.listdir(OUT_DIR)))
