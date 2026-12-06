"""
Pipeline complet : nettoyage des CSV -> prétraitement -> réseau de neurones (NumPy)
- couches cachées : sigmoïde 1 / (1 + e^-z)
- sortie          : exposition * exp(z)   (lien log, offset optionnel)
- loss            : déviance de Poisson
- apprentissage   : descente de gradient PAR LOT, pas décroissant
                    Ω_{t+1} = Ω_t − ρ_t ∇R(Ω_t),  ρ_t = ρ0 · exp(−α t)
- comparaison de plusieurs architectures avec l'AIC
"""
import math
import os
import numpy as np
import pandas as pd

# ======================================================================
# CONFIGURATION  (à adapter à vos données)
# ======================================================================
# Un seul fichier : il est séparé automatiquement en 80 % train / 20 % test.
DATA_PATH = "Dataset.csv"
# Si TRAIN_PATH et TEST_PATH existent, ils sont utilisés à la place de DATA_PATH.
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"

# Variable réponse (un comptage). Une seule à la fois : un réseau par réponse.
# Pour modéliser l'autre, mettre ["claim_nb_tpl_bi"] et retirer "claim_nb_tpl_md" de COLS_A_RETIRER.
COLS_REPONSE = ["claim_nb_tpl_md"]

# Exposition utilisée comme offset : ŷ = exposition * exp(z).
# Mettre None pour la traiter comme une variable explicative ordinaire.
COL_EXPOSITION = "admi_risk_exposure"

# Variables retirées de X : montants et autre comptage de sinistres (connus après coup
# = fuite de données), identifiant.
COLS_A_RETIRER = ["claim_amt_cut_tpl_md", "claim_amt_cut_tpl_bi", "claim_nb_tpl_bi", "id"]

MAX_MODALITES = 30      # une catégorielle avec plus de modalités est retirée (évite des milliers de colonnes)
SEUIL_MANQUANT = 40                         # % au-delà duquel une variable est supprimée


# ======================================================================
# 1) NETTOYAGE DES FICHIERS CSV
# ======================================================================
def repare_decimal(s, n_ent):
    """Remet la virgule après n_ent chiffres entiers quand il y a plusieurs points."""
    if pd.isna(s):
        return np.nan
    if s.count(".") <= 1:
        return float(s)
    d = s.replace(".", "")
    return float(d[:n_ent] + "." + d[n_ent:])


def repare_montant(s, ref):
    """Position de la virgule inconnue : on garde la valeur la plus proche de la
    médiane `ref` en échelle log. => APPROXIMATION."""
    if pd.isna(s):
        return np.nan
    if s.count(".") <= 1:
        return float(s)
    d = s.replace(".", "").rstrip("0")
    cand = [round(float(d[:k] + "." + d[k:]), 2) for k in range(1, min(7, len(d)))]
    cand = [v for v in cand if v > 0]
    if not cand:
        return np.nan
    return min(cand, key=lambda v: abs(np.log10(v) - np.log10(ref)))


def convertir_types(df):
    """Reconvertit en nombres les colonnes entièrement numériques (lues en texte)."""
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() == df[c].notna().sum():
            df[c] = conv
    return df


def lire_csv(chemin):
    """Détecte l'encodage (UTF-8, cp1252, latin-1) et le séparateur (; ou ,)."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(chemin, encoding=enc) as f:
                premiere = f.readline()
            sep = ";" if premiere.count(";") > premiere.count(",") else ","
            df = pd.read_csv(chemin, sep=sep, encoding=enc, dtype=str,
                             na_values=["NA", ""], keep_default_na=False)
            print(f"{chemin} lu : encodage {enc}, séparateur '{sep}', "
                  f"{df.shape[0]} lignes x {df.shape[1]} colonnes")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Impossible de lire {chemin} : encodage inconnu")


def nettoyer(brut, refs=None):
    """Répare les nombres corrompus. `refs` (médianes de référence)
    est calculé sur le train puis réutilisé tel quel pour le test."""
    df = brut.copy()

    # Colonnes de montants à réparer : seulement celles qu'on conserve
    cols_montant = [c for c in ["claim_amt_cut_tpl_md", "claim_amt_cut_tpl_bi"]
                    if c in df.columns and c not in COLS_A_RETIRER]

    if refs is None:
        refs = {}
        for c in cols_montant:
            ok = pd.to_numeric(df.loc[df[c].fillna("").str.count(r"\.") <= 1, c],
                               errors="coerce")
            refs[c] = ok[ok > 0].median()

    for c, n_ent in [("admi_risk_exposure", 1), ("geo_postcode_lng", 1), ("geo_postcode_lat", 2)]:
        if c in df.columns:
            df[c] = df[c].map(lambda s, n=n_ent: repare_decimal(s, n))
    for c in cols_montant:
        df[c] = df[c].map(lambda s, c=c: repare_montant(s, refs[c]))

    return convertir_types(df), refs


# ======================================================================
# 2) PRÉTRAITEMENT
# ======================================================================
def pretraitement(df_train, df_test, cols_reponse, col_exposition=None,
                  cols_a_retirer=(), seuil_manquant=40, max_modalites=30):
    """Retourne Xtr, ytr, etr, Xte, yte, ete (e = exposition, 1 si pas d'offset)."""
    retirer = [c for c in cols_a_retirer if c in df_train.columns]
    df_train = df_train.drop(columns=retirer)
    df_test = df_test.drop(columns=[c for c in retirer if c in df_test.columns])

    # Lignes sans réponse
    df_train = df_train.dropna(subset=cols_reponse)
    df_test = df_test.dropna(subset=cols_reponse)

    # Variables trop incomplètes : décidé sur le TRAIN, appliqué aux deux
    protegees = set(cols_reponse) | ({col_exposition} if col_exposition else set())
    pct = df_train.isna().mean() * 100
    a_supprimer = [c for c in pct[pct > seuil_manquant].index if c not in protegees]
    print("Variables supprimées (manquants) :", a_supprimer)
    df_train = df_train.drop(columns=a_supprimer)
    df_test = df_test.drop(columns=a_supprimer)

    # Lignes restantes avec manquants
    n0_tr, n0_te = len(df_train), len(df_test)
    df_train, df_test = df_train.dropna(), df_test.dropna()
    print(f"Lignes supprimées : train {n0_tr - len(df_train)}, test {n0_te - len(df_test)}")

    # Exposition (offset) et réponse
    def extraire(df):
        y = df[cols_reponse].values.astype(float)
        if col_exposition:
            e = df[col_exposition].values.astype(float).reshape(-1, 1)
            X = df.drop(columns=cols_reponse + [col_exposition])
        else:
            e = np.ones((len(df), 1))
            X = df.drop(columns=cols_reponse)
        return X, y, e

    X_train, ytr, etr = extraire(df_train)
    X_test, yte, ete = extraire(df_test)

    if col_exposition:                                   # exposition > 0 obligatoire
        ok_tr, ok_te = etr.ravel() > 0, ete.ravel() > 0
        X_train, ytr, etr = X_train[ok_tr], ytr[ok_tr], etr[ok_tr]
        X_test, yte, ete = X_test[ok_te], yte[ok_te], ete[ok_te]

    # Catégorielles ayant trop de modalités : retirées
    cat_all = X_train.select_dtypes(include=["object", "string"]).columns
    trop = [c for c in cat_all if X_train[c].nunique() > max_modalites]
    if trop:
        print(f"Catégorielles retirées (> {max_modalites} modalités) :", trop)
        X_train, X_test = X_train.drop(columns=trop), X_test.drop(columns=trop)

    # Continues : (x - min)/(max - min) avec min, max du train ; catégorielles : one-hot
    cols_cat = X_train.select_dtypes(include=["object", "string"]).columns
    cols_cont = X_train.select_dtypes(exclude=["object", "string"]).columns
    mini, maxi = X_train[cols_cont].min(), X_train[cols_cont].max()
    ecart = (maxi - mini).replace(0, 1.0)                # évite la division par 0

    def transformer(X):
        X_cont = (X[cols_cont] - mini) / ecart
        X_cat = pd.get_dummies(X[cols_cat], dtype=float)
        return pd.concat([X_cont, X_cat], axis=1)

    Xtr = transformer(X_train)
    Xte = transformer(X_test).reindex(columns=Xtr.columns, fill_value=0.0)
    print(f"Variables explicatives : {X_train.shape[1]} -> {Xtr.shape[1]} entrées après encodage")
    print(f"Train : {len(Xtr)} lignes | Test : {len(Xte)} lignes")
    return Xtr.values, ytr, etr, Xte.values, yte, ete


# ======================================================================
# 3) RÉSEAU DE NEURONES
# ======================================================================
def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def deviance_poisson(y, y_hat):
    """Déviance moyenne : 2·moyenne[ y·log(y/ŷ) − (y − ŷ) ]."""
    y_safe = np.where(y > 0, y, 1.0)
    terme = np.where(y > 0, y * np.log(y_safe / y_hat), 0.0)
    return 2 * np.mean(terme - (y - y_hat))


class Reseau:
    def __init__(self, tailles, biais_sortie=0.0, seed=0):
        """tailles = [p, h1, 1] (1 couche cachée) ou [p, h1, h2, 1] (2 couches)."""
        rng = np.random.default_rng(seed)
        self.tailles = list(tailles)
        self.nb_couches = len(tailles) - 1
        self.poids, self.biais = [], []
        for n_in, n_out in zip(tailles[:-1], tailles[1:]):
            limite = np.sqrt(6 / (n_in + n_out))                 # Glorot
            self.poids.append(rng.uniform(-limite, limite, (n_in, n_out)))
            self.biais.append(np.zeros(n_out))
        self.biais[-1][:] = biais_sortie

    def propagation(self, X, expo=None):
        """Retourne (préactivations, activations) de chaque couche."""
        if expo is None:
            expo = np.ones((len(X), 1))
        activations, preactivations = [X], []
        for l in range(self.nb_couches):
            z = activations[-1] @ self.poids[l] + self.biais[l]
            preactivations.append(z)
            if l < self.nb_couches - 1:
                activations.append(sigmoide(z))                  # cachées : sigmoïde
            else:
                activations.append(expo * np.exp(np.minimum(z, 30)))   # sortie
        return preactivations, activations

    def predire(self, X, expo=None):
        return self.propagation(X, expo)[1][-1]

    def gradient(self, X, y, expo=None):
        """∇R, R = déviance moyenne sur TOUT le jeu de données."""
        _, a = self.propagation(X, expo)
        delta = 2 * (a[-1] - y) / len(X)         # dR/dz de la sortie (offset inclus dans ŷ)
        gW, gb = [None] * self.nb_couches, [None] * self.nb_couches
        for l in reversed(range(self.nb_couches)):
            gW[l] = a[l].T @ delta
            gb[l] = delta.sum(axis=0)
            if l > 0:
                delta = (delta @ self.poids[l].T) * a[l] * (1 - a[l])
        return gW, gb

    def vecteur_poids(self):
        return np.concatenate([M.ravel() for M in self.poids + self.biais])

    def entrainer(self, X, y, expo=None, epochs=2000, rho0=0.5, alpha=0.001, seuil=0.0,
                  X_test=None, y_test=None, expo_test=None, afficher_tous_les=200):
        hist = {"train": [], "test": []}
        for t in range(epochs):
            gW, gb = self.gradient(X, y, expo)                   # 1. ∇R(Ω_t)
            rho = rho0 * np.exp(-alpha * t)                      # 2. pas décroissant
            ancien = self.vecteur_poids()
            for l in range(self.nb_couches):                     # 3. Ω_{t+1} = Ω_t − ρ ∇R
                self.poids[l] -= rho * gW[l]
                self.biais[l] -= rho * gb[l]
            distance = np.linalg.norm(self.vecteur_poids() - ancien)

            dev = deviance_poisson(y, self.predire(X, expo))
            hist["train"].append(dev)
            msg = f"  epoch {t + 1:5d} | rho = {rho:.4f} | dev train = {dev:.4f}"
            if X_test is not None:
                dev_te = deviance_poisson(y_test, self.predire(X_test, expo_test))
                hist["test"].append(dev_te)
                msg += f" | dev test = {dev_te:.4f}"
            if (t + 1) % afficher_tous_les == 0:
                print(msg + f" | distance = {distance:.2e}")
            if distance <= seuil:
                print(f"  Arrêt à l'epoch {t + 1} : distance {distance:.2e} <= seuil")
                break
        return hist

    # --- critères d'information ---
    def nb_parametres(self):
        return sum(W.size + b.size for W, b in zip(self.poids, self.biais))

    def log_vraisemblance(self, X, y, expo=None):
        y_hat = np.maximum(self.predire(X, expo), 1e-12)
        log_fact = np.array([math.lgamma(v + 1) for v in y.ravel()]).reshape(-1, 1)
        return float(np.sum(y * np.log(y_hat) - y_hat - log_fact))

    def aic(self, X, y, expo=None):
        return 2 * self.nb_parametres() - 2 * self.log_vraisemblance(X, y, expo)

    def bic(self, X, y, expo=None):
        return self.nb_parametres() * math.log(len(X)) - 2 * self.log_vraisemblance(X, y, expo)

    # --- sauvegarde / chargement ---
    def sauvegarder(self, chemin):
        donnees = {"tailles": np.array(self.tailles)}
        for l in range(self.nb_couches):
            donnees[f"W{l}"], donnees[f"b{l}"] = self.poids[l], self.biais[l]
        np.savez(chemin, **donnees)

    @classmethod
    def charger(cls, chemin):
        d = np.load(chemin)
        r = cls(d["tailles"].tolist())
        r.poids = [d[f"W{l}"] for l in range(r.nb_couches)]
        r.biais = [d[f"b{l}"] for l in range(r.nb_couches)]
        return r


# ======================================================================
# 4) PROGRAMME PRINCIPAL : comparaison des architectures par AIC
# ======================================================================
if __name__ == "__main__":
    if os.path.exists(TRAIN_PATH) and os.path.exists(TEST_PATH):
        brut_train, brut_test = lire_csv(TRAIN_PATH), lire_csv(TEST_PATH)
    else:
        brut = lire_csv(DATA_PATH)
        idx = np.random.default_rng(0).permutation(len(brut))
        n_tr = int(0.8 * len(brut))
        brut_train, brut_test = brut.iloc[idx[:n_tr]], brut.iloc[idx[n_tr:]]
        print(f"Séparation 80/20 : {len(brut_train)} lignes train, {len(brut_test)} lignes test")

    df_train, refs = nettoyer(brut_train)
    df_test, _ = nettoyer(brut_test, refs)

    if any(c not in df_train.columns for c in COLS_REPONSE):
        raise SystemExit(f"Variable réponse introuvable. Colonnes disponibles : {list(df_train.columns)}")

    Xtr, ytr, etr, Xte, yte, ete = pretraitement(
        df_train, df_test, COLS_REPONSE, COL_EXPOSITION, COLS_A_RETIRER, SEUIL_MANQUANT, MAX_MODALITES)

    p = Xtr.shape[1]
    biais0 = math.log(ytr.sum() / etr.sum())             # sortie initiale = fréquence moyenne

    architectures = {
        "1 couche (4)":      [p, 4, 1],
        "1 couche (8)":      [p, 8, 1],
        "2 couches (8, 4)":  [p, 8, 4, 1],
        "2 couches (16, 8)": [p, 16, 8, 1],
    }

    resultats, reseaux = [], {}
    for nom, tailles in architectures.items():
        print(f"\n=== {nom} ===")
        r = Reseau(tailles, biais_sortie=biais0)
        r.entrainer(Xtr, ytr, etr, epochs=2000, rho0=0.5, alpha=0.001,
                    X_test=Xte, y_test=yte, expo_test=ete)
        reseaux[nom] = r
        resultats.append((nom, r.nb_parametres(), r.aic(Xtr, ytr, etr),
                          deviance_poisson(yte, r.predire(Xte, ete))))

    print("\nClassement par AIC (plus petit = meilleur) :")
    for nom, k, a, d in sorted(resultats, key=lambda t: t[2]):
        print(f"{nom:18s} | k = {k:4d} | AIC = {a:10.1f} | déviance test = {d:.4f}")

    meilleur = min(resultats, key=lambda t: t[2])[0]
    reseaux[meilleur].sauvegarder("meilleur_reseau.npz")
    print(f"\nMeilleur modèle (AIC) : {meilleur} -> sauvegardé dans meilleur_reseau.npz")