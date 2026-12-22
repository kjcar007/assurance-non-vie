# =====================================================================================
#  Gradient Boosting (Gamma) pour le COUT MOYEN des sinistres - meme methodologie que
#  gradient_boosting_projet.py (frequence, section 5 du rapport), adaptee aux montants.
#
#   - Donnees : uniquement les contrats avec sinistre ; cible = cout moyen par sinistre
#     (montant / nombre de sinistres), plafonne au quantile PLAFOND_Q du train ; poids = nombre de sinistres.
#   - Modele : arbres boostes, loi Gamma, lien log (objective "gamma" de LightGBM, equivalent de
#     distribution = "gamma" dans gbm), shrinkage 1 %, bag fraction 50 %, arbres a (profondeur + 1) feuilles.
#   - Grille (comme le cours) : profondeur d'interaction x n.minobsinnode (tailles de noeud adaptees au petit
#     nombre de sinistres), shrinkage 0,01 ; pour chaque modele, nombre optimal d'arbres = minimum de la
#     deviance Gamma de validation ; modele retenu = erreur de generalisation minimale ; puis raffinement du
#     meilleur modele avec shrinkage 0,001 (10 fois plus d'arbres).
#   - Sorties : courbes de deviance, importance relative, dependances partielles, statistique H de Friedman et
#     dependance partielle a 2 variables, Dev / Err, test, cout observe vs predit par groupes.
#
#  VALIDATION = "cv" (validation croisee K_FOLDS sur le train, le modele final est ajuste sur TOUT le train)
#            ou "split" (un decoupage 80/20 du train, comme dans le rapport). Le test ne sert qu'a verifier.
#
#  Lancer le fichier en entier :   python gradient_boosting_montants.py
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
from sklearn.model_selection import KFold, train_test_split
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ---- 0. Parametres ------------------------------------------------------------------
DATA_DIR = r"C:/Users/melis/PycharmProjects/assurance-non-vie"   # dossier avec train.csv / test.csv
TYPE = "md"                      # "md" : sinistres materiels (2487 au train) ; "bi" : corporels (178 : tres peu !)
PLAFOND_Q = 0.995                # cout moyen plafonne a ce quantile du TRAIN (None = pas de plafond)
VALIDATION = "cv"                # "cv" ou "split" (80/20 comme le rapport)
K_FOLDS = 5
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10]
SHRINKAGE = 0.01
BAG_FRACTION = 0.5
B_ARBRES = 3000 if TYPE == "md" else 1000
MIN_OBS_GRID = [100, 50, 20] if TYPE == "md" else [20, 10, 5]   # n.minobsinnode (cours : 1000/500/100 pour 100 000 contrats)
REFINER_SHRINKAGE = True         # teste aussi shrinkage = 0,001 (10x plus d'arbres) sur le meilleur modele
SHRINKAGE_FIN = 0.001
G_CALIB = 5 if TYPE == "md" else 3      # groupes du graphique de calibration (peu de sinistres -> peu de groupes)
N_THREADS = 2
SEED = 123
AFFICHER = False
RAPIDE = False                   # True : petit test (3 profondeurs, 200 arbres, 3 folds)
CIBLE_N, CIBLE_M = f"claim_nb_tpl_{TYPE}", f"claim_amt_cut_tpl_{TYPE}"
OUT_DIR = os.path.join(DATA_DIR, f"resultats_gbm_montants_{TYPE}")
MIN_OBS_OPT, SHRINK_OPT = MIN_OBS_GRID[0], SHRINKAGE     # mis a jour apres la selection

if RAPIDE:
    DEPTHS, MIN_OBS_GRID, B_ARBRES, K_FOLDS, REFINER_SHRINKAGE = [1, 3], MIN_OBS_GRID[:2], 200, 3, False

VARIABLES = ["veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority", "driv_m_age",
             "driv_y_add_flg", "geo_postcode_lat", "geo_postcode_lng",
             "veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr",
             "driv_y_age", "veh_years_claim_free", "admi_risk_year", "geo_province_fr"]
CATEGORIELLES = ["veh_fuel", "veh_make_grp", "veh_seats_grp", "veh_type", "veh_use", "geo_region_fr", "geo_province_fr"]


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
    return d


train_brut, test_brut = lire("train.csv"), lire("test.csv")
medianes = {v: train_brut.loc[train_brut[v] > 0, v].median() for v in ["veh_power", "veh_weight"]}
train, test = preparer(train_brut, medianes), preparer(test_brut, medianes)
if PLAFOND_Q is not None:
    plafond = float(train["cout"].quantile(PLAFOND_Q))
    train["cout"], test["cout"] = train["cout"].clip(upper=plafond), test["cout"].clip(upper=plafond)
    print(f"Plafond du cout moyen (quantile {PLAFOND_Q} du train) : {plafond:.0f}")
MODALITES = {v: sorted(train[v].astype(str).unique()) for v in CATEGORIELLES}


def matrice(d):
    X = d[VARIABLES].copy()
    for v in CATEGORIELLES:
        X[v] = pd.Categorical(d[v].astype(str), categories=MODALITES[v])
    return X.reset_index(drop=True)


X_tr, X_te = matrice(train), matrice(test)
y_tr, y_te = train["cout"].to_numpy(float), test["cout"].to_numpy(float)
w_tr, w_te = train["poids"].to_numpy(float), test["poids"].to_numpy(float)
c_const = np.average(y_tr, weights=w_tr)
print(f"Train : {len(train)} lignes avec sinistre ({int(w_tr.sum())} sinistres), cout moyen {c_const:.0f} | "
      f"Test : {len(test)} lignes ({int(w_te.sum())} sinistres), cout moyen {np.average(y_te, weights=w_te):.0f}")
os.makedirs(OUT_DIR, exist_ok=True)


# ---- 2. Outils ----------------------------------------------------------------------
def dev_gamma(y, mu, w):
    """Deviance de Gamma ponderee : 2 * sum w * ( (y - mu)/mu - log(y/mu) )."""
    mu = np.maximum(mu, 1e-9)
    return 2.0 * np.sum(w * ((y - mu) / mu - np.log(y / mu)))


def sauver(fig, nom):
    fig.savefig(os.path.join(OUT_DIR, nom + ".png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, nom + ".pdf"), bbox_inches="tight")
    if AFFICHER:
        plt.show()
    plt.close(fig)


def parametres(depth, minobs, shrink, seed=SEED):
    # interaction.depth = d (d coupures par arbre) <-> arbres a d + 1 feuilles ; le modele part du cout moyen (boost_from_average)
    return dict(objective="gamma", metric="None", learning_rate=shrink, num_leaves=depth + 1, max_depth=-1,
                bagging_fraction=BAG_FRACTION, bagging_freq=1, min_data_in_leaf=minobs,
                min_sum_hessian_in_leaf=0.0, num_threads=N_THREADS, seed=seed, verbosity=-1,
                deterministic=True, force_row_wise=True, boost_from_average=True)


def feval_dev(preds, data):
    """Metrique personnalisee : deviance Gamma moyenne par sinistre (ponderee). preds = cout predit (echelle du cout)."""
    y, w = data.get_label(), data.get_weight()
    if w is None:                                  # LightGBM ignore des poids tous egaux a 1
        w = np.ones(len(y))
    return "dev_gamma", dev_gamma(y, preds, w) / w.sum(), False


def ajuster(depth, X, y, w, B, X_val=None, y_val=None, w_val=None, minobs=None, shrink=None):
    """Ajuste B arbres Gamma (poids = nb de sinistres). Avec un jeu de validation, renvoie aussi les deviances Gamma
    MOYENNES par sinistre, apprentissage / validation, a chaque iteration."""
    minobs = MIN_OBS_OPT if minobs is None else minobs
    shrink = SHRINK_OPT if shrink is None else shrink
    d_tr = lgb.Dataset(X, label=y, weight=w, categorical_feature=CATEGORIELLES, free_raw_data=False)
    if X_val is None:
        return lgb.train(parametres(depth, minobs, shrink), d_tr, num_boost_round=B), None
    d_va = lgb.Dataset(X_val, label=y_val, weight=w_val, categorical_feature=CATEGORIELLES, reference=d_tr, free_raw_data=False)
    res = {}
    bst = lgb.train(parametres(depth, minobs, shrink), d_tr, num_boost_round=B, valid_sets=[d_tr, d_va], valid_names=["train", "val"],
                    feval=feval_dev, callbacks=[lgb.record_evaluation(res)])
    return bst, (np.array(res["train"]["dev_gamma"]), np.array(res["val"]["dev_gamma"]))


def mu_pred(bst, X, n=None):
    return bst.predict(X, num_iteration=n)


# controle : la deviance enregistree a la derniere iteration doit etre celle calculee a la main
_k = len(y_tr) // 2
_b, (_ctr, _cva) = ajuster(1, X_tr.iloc[:_k], y_tr[:_k], w_tr[:_k], 20, X_tr.iloc[_k:], y_tr[_k:], w_tr[_k:])
_mine = dev_gamma(y_tr[_k:], mu_pred(_b, X_tr.iloc[_k:]), w_tr[_k:]) / w_tr[_k:].sum()
assert abs(_mine - _cva[-1]) < 1e-6 * max(1.0, _mine), (_mine, _cva[-1])
ECHELLE = 1.0

# ---- 3. Choix de la profondeur et du nombre d'arbres --------------------------------
if VALIDATION == "split":
    i_a, i_v = train_test_split(np.arange(len(y_tr)), test_size=0.2, random_state=SEED)
    decoupages = [(i_a, i_v)]
    print(f"\nValidation : un decoupage 80/20 du train ({len(i_a)} / {len(i_v)} lignes), comme dans le rapport")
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
            _, (dtr, dva) = ajuster(depth, X_tr.iloc[a], y_tr[a], w_tr[a], B_ARBRES, X_tr.iloc[v], y_tr[v], w_tr[v],
                                    minobs=minobs, shrink=SHRINKAGE)
            ctr.append(dtr * ECHELLE); cva.append(dva * ECHELLE)
        cle = (depth, minobs)
        courbes_tr[cle], courbes_va[cle] = np.mean(ctr, axis=0), np.mean(cva, axis=0)
        n_opt = int(np.argmin(courbes_va[cle])) + 1
        grille.append(dict(modele=len(grille) + 1, interaction_depth=depth, n_minobsinnode=minobs, shrinkage=SHRINKAGE,
                           arbres_optimaux=n_opt, erreur_validation=float(courbes_va[cle][n_opt - 1]),
                           erreur_apprentissage=float(courbes_tr[cle][n_opt - 1])))
        print(f"modele {len(grille):>2} : interaction depth = {depth:>2}, n.minobsinnode = {minobs:>4} : arbres optimaux = "
              f"{n_opt:>5}, deviance Gamma moyenne de validation = {courbes_va[cle][n_opt - 1]:.5f}   ({time.time() - t0:.0f} s)")
grille = pd.DataFrame(grille)

# reference : cout moyen constant dans les memes decoupages
ref = np.mean([dev_gamma(y_tr[v], np.full(len(v), np.average(y_tr[a], weights=w_tr[a])), w_tr[v]) / w_tr[v].sum()
               for a, v in decoupages])
best = grille.loc[grille["erreur_validation"].idxmin()]
D_OPT, M_OPT, N_OPT = int(best["interaction_depth"]), int(best["n_minobsinnode"]), int(best["arbres_optimaux"])
S_OPT, B_TOT = SHRINKAGE, B_ARBRES
courbe_va_opt, courbe_tr_opt = courbes_va[(D_OPT, M_OPT)], courbes_tr[(D_OPT, M_OPT)]
print(f"\nReference (cout moyen constant) : deviance Gamma moyenne de validation = {ref:.5f}")
print(f"-> modele retenu : interaction depth = {D_OPT}, n.minobsinnode = {M_OPT}, shrinkage = {SHRINKAGE}, {N_OPT} arbres "
      f"(erreur de validation minimale = {best['erreur_validation']:.5f})")
if best["erreur_validation"] >= ref:
    print("   ATTENTION : aucun modele ne bat le cout moyen constant en validation (peu ou pas de signal).")
if N_OPT >= B_ARBRES - 5:
    print("   ATTENTION : l'optimum est atteint au dernier arbre : augmenter B_ARBRES.")

if REFINER_SHRINKAGE:        # cours : shrinkage 0,01 et 0,001 ; on teste 0,001 sur le meilleur modele seulement
    B_FIN = int(B_ARBRES * SHRINKAGE / SHRINKAGE_FIN)
    print(f"\nRaffinement : shrinkage {SHRINKAGE_FIN} sur le meilleur modele ({B_FIN} arbres) ...")
    ctr, cva = [], []
    for a, v in decoupages:
        _, (dtr, dva) = ajuster(D_OPT, X_tr.iloc[a], y_tr[a], w_tr[a], B_FIN, X_tr.iloc[v], y_tr[v], w_tr[v],
                                minobs=M_OPT, shrink=SHRINKAGE_FIN)
        ctr.append(dtr * ECHELLE); cva.append(dva * ECHELLE)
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
    ax.set_ylabel("Deviance Gamma", fontsize=7); ax.tick_params(labelsize=6)
for ax in axes.ravel()[len(cles):]:
    ax.axis("off")
fig.suptitle("Erreur de prediction : apprentissage (noir) et validation (rouge)")
fig.tight_layout(); sauver(fig, "fig_courbes_deviance")

# figure 3 : erreur de generalisation selon le modele
fig, ax = plt.subplots(figsize=(7, 4))
for mo, c in zip(MIN_OBS_GRID, ["#1f77b4", "#e0594f", "#2ca02c", "#9467bd"]):
    gm = g1[g1.n_minobsinnode == mo]
    ax.plot(gm.modele, gm.erreur_validation, "o", color=c, label=f"n.minobsinnode = {mo}")
ax.set_xlabel("model"); ax.set_ylabel("prediction error (deviance Gamma moyenne de validation)"); ax.legend(fontsize=8)
ax.axhline(ref, color="green", ls="--", lw=0.8); ax.set_title("Erreur de generalisation (vert : cout moyen constant)")
sauver(fig, "fig_erreur_generalisation")

# ---- 4. Modele final : tout le train --------------------------------------------------
print(f"\n=========  MODELE FINAL : interaction depth = {D_OPT}, minobs = {M_OPT}, shrinkage = {S_OPT}, {N_OPT} arbres, ajuste sur TOUT le train  =========")
bst, _ = ajuster(D_OPT, X_tr, y_tr, w_tr, N_OPT)
bst.save_model(os.path.join(OUT_DIR, "gbm_final.txt"))

# ---- 5. Importance relative -----------------------------------------------------------
gain = bst.feature_importance(importance_type="gain")
imp = pd.DataFrame({"variable": VARIABLES, "importance_relative_pct": 100 * gain / max(gain.sum(), 1e-12)})
imp = imp.sort_values("importance_relative_pct", ascending=False).reset_index(drop=True)
imp.to_csv(os.path.join(OUT_DIR, "importance_relative.csv"), index=False)
print("\nImportance relative des variables (%) :")
print(imp.round(2).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 5.5))
ii = imp.iloc[::-1]
ax.barh(ii.variable, ii.importance_relative_pct, color="#bbbbbb"); ax.set_xlabel("Importance relative (%)")
ax.set_title(f"Importance relative des variables - GBM du cout ({TYPE})")
sauver(fig, "fig_importance_relative")

# ---- 6. Dependances partielles (echelle du predicteur lineaire = log du cout) ---------------
print("\n=========  DEPENDANCES PARTIELLES  =========")
idx = np.random.default_rng(SEED).choice(len(y_tr), min(2000, len(y_tr)), replace=False)
Xs = X_tr.iloc[idx].reset_index(drop=True)


def pdp(v, grille_v):
    out = []
    for g in grille_v:
        Xg = Xs.copy(); Xg[v] = g if v not in CATEGORIELLES else pd.Categorical([g] * len(Xg), categories=MODALITES[v])
        out.append(float(np.mean(bst.predict(Xg, raw_score=True))))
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
N_H = min(300, len(y_tr))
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
        Z[a_, b_] = float(np.mean(bst.predict(B, raw_score=True)))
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

# ---- 7. Evaluation ------------------------------------------------------------------------
print("\n=========  EVALUATION  =========")
mu_oof = np.zeros(len(y_tr)); oof_ok = np.zeros(len(y_tr), bool)
for a, v in decoupages:
    b, _ = ajuster(D_OPT, X_tr.iloc[a], y_tr[a], w_tr[a], N_OPT)
    mu_oof[v] = mu_pred(b, X_tr.iloc[v]); oof_ok[v] = True
mu_tr_in, mu_te = mu_pred(bst, X_tr), mu_pred(bst, X_te)


def bilan(nom, y, w, mu):
    d, d0 = dev_gamma(y, mu, w), dev_gamma(y, np.full(len(y), c_const), w)    # reference = cout moyen constant du train
    return dict(echantillon=nom, n_lignes=len(y), sinistres=int(w.sum()),
                cout_obs=round(np.average(y, weights=w)), cout_pred=round(np.average(mu, weights=w)),
                biais_global=round(np.average(mu, weights=w) / np.average(y, weights=w), 3),
                Dev=round(d, 2), Err_Dev_par_sinistre=round(d / w.sum(), 5), pct_deviance_expliquee=round(100 * (1 - d / d0), 2),
                RMSE=round(float(np.sqrt(np.average((y - mu) ** 2, weights=w)))),
                RMSE_constante=round(float(np.sqrt(np.average((y - c_const) ** 2, weights=w)))))


res = pd.DataFrame([bilan("train (in-sample)", y_tr, w_tr, mu_tr_in),
                    bilan("train (validation)" if VALIDATION == "split" else "train (hors fold, CV)", y_tr[oof_ok], w_tr[oof_ok], mu_oof[oof_ok]),
                    bilan("test", y_te, w_te, mu_te)])
print(res.to_string(index=False))
res.to_csv(os.path.join(OUT_DIR, "tableau_evaluation.csv"), index=False)
print("\n% de deviance expliquee : reference = cout moyen constant du train (negatif = pire que la constante).")
print("Le train in-sample est optimiste : comparer le test a la ligne de validation.")

# deviance de test en fonction du nombre d'arbres (diagnostic, rien n'en depend)
n_max = min(B_TOT, max(N_OPT * 3, N_OPT + 50))
b_long, _ = ajuster(D_OPT, X_tr, y_tr, w_tr, n_max)
pas = sorted(set(list(range(1, 51)) + list(range(50, n_max + 1, max(1, n_max // 40)))))
courbe_te = pd.DataFrame([(k, dev_gamma(y_te, mu_pred(b_long, X_te, k), w_te) / w_te.sum()) for k in pas if k <= n_max],
                         columns=["arbres", "deviance_test_par_sinistre"])
courbe_te.to_csv(os.path.join(OUT_DIR, "deviance_test_vs_arbres.csv"), index=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(courbe_va_opt, "r", lw=0.9, label="Validation (train)"); ax.plot(courbe_te.arbres, courbe_te.deviance_test_par_sinistre, color="#1fb5b5", label="Test")
ax.axvline(N_OPT, color="b", ls="--", label=f"Optimum ({N_OPT} arbres)"); ax.axhline(ref, color="green", ls=":", label="Cout constant (validation)")
ax.set_xlim(0, n_max); ax.set_xlabel("Nombre d'arbres"); ax.set_ylabel("Deviance Gamma par sinistre")
ax.set_title(f"Interaction depth = {D_OPT} : validation vs test"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
sauver(fig, "fig_validation_vs_test")

pd.DataFrame({"id": test["id"] if "id" in test else np.arange(len(test)), "poids": w_te, "cout_observe": y_te, "cout_gbm": mu_te}
             ).to_csv(os.path.join(OUT_DIR, "predictions_test_sinistres.csv"), index=False)


def calib(ax, y, w, mu, titre, G=G_CALIB):
    g = pd.qcut(pd.Series(mu).rank(method="first"), G, labels=False)
    df = pd.DataFrame({"g": g, "y": y * w, "m": mu * w, "w": w, "v": w * (y - mu) ** 2}).groupby("g").sum()
    obs, pre = df["y"] / df["w"], df["m"] / df["w"]
    ic = 1.96 * np.sqrt(df["v"]) / df["w"]
    x = np.arange(1, G + 1)
    ax.errorbar(x, obs, yerr=ic, fmt="ko:", capsize=3); ax.plot(x, pre, "b-o")
    ax.set_title(titre, fontsize=10); ax.set_xlabel("Groupe de cout predit (1 = plus faible)")
    ax.set_ylabel("Cout moyen par sinistre"); ax.grid(alpha=0.3)


fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
calib(axes[0], y_tr[oof_ok], w_tr[oof_ok], mu_oof[oof_ok], "Train (hors echantillon) : observe (pointilles, IC 95 %) vs predit (bleu)")
calib(axes[1], y_te, w_te, mu_te, "Test : observe (pointilles, IC 95 %) vs predit (bleu)")
sauver(fig, "fig_observe_vs_predit")

print("\nTermine. Fichiers enregistres dans :", os.path.abspath(OUT_DIR))
print(sorted(os.listdir(OUT_DIR)))
