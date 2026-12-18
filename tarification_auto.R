###############################################################################
#  ACTU-F4001 — Assurance Non-Vie II — Projet P&V
#  Tarification technique RC auto : fréquence × sévérité = prime technique
#
#  Garanties : sinistres matériels (MD) et corporels (BI)
#
#  Fréquence : N_i ~ Poisson(mu_i), log(mu_i) = log(d_i) + prédicteur
#  Sévérité  : S_i | N_i > 0 ~ Gamma, log(E[S_i]) = prédicteur
#  Prime     : pi_i = E[N_MD] x E[S_MD] + E[N_BI] x E[S_BI]
#
#  Démarche :
#   0. Lecture du fichier d'origine + découpage train_80 / train_20 / game
#   1. Nettoyage, plafonnement des valeurs extrêmes, regroupements
#   2. Pour chacun des 4 modèles (fréquence MD/BI, sévérité MD/BI), sur train_80 :
#        forward par validation croisée 5 folds -> backward -> regroupements
#        -> interactions (gardées seulement si elles améliorent le score CV)
#   3. Validation sur train_20 : constante / GAM complet / GAM sans
#      interactions / GLM,
#      choix de la meilleure variante pour chaque modèle
#   4. Prime technique : contrôle sur train_20 (totaux, déciles, Gini)
#   5. Réestimation sur les 127 745 contrats et prédiction du jeu « game »
#   6. Graphiques des effets (relativités) et vérification par backfitting
###############################################################################

# ----------------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------------
# Dossier contenant les fichiers (utiliser des /, une seule paire de guillemets)
DATA_DIR   <- "C:/Users/kwend/OneDrive/Bureau/projet stat"
# Fichier de données : sample_auto_ulb.csv dans DATA_DIR (y compris dans sa
# version réenregistrée où chaque ligne est entre guillemets, corrigée à la
# lecture). À défaut, le zip du professeur (sample_auto_ulb*.zip), lu directement.
trouve <- file.path(DATA_DIR, "sample_auto_ulb.csv")
if (!file.exists(trouve))
  trouve <- list.files(DATA_DIR, pattern = "^sample_auto_ulb.*\\.zip$",
                       ignore.case = TRUE, full.names = TRUE)
ORIG_PATH <- if (length(trouve)) trouve[1] else file.choose()  # sinon : choisir le zip
cat("Fichier de données utilisé :", ORIG_PATH, "\n")
SPLIT_PATH <- file.path(DATA_DIR, "sample_auto_ulb_train_80.csv")   # sert à lire les id du train_80
OUT_DIR    <- file.path(dirname(ORIG_PATH), "outputs_tarif")

RUN_SELECTION <- TRUE   # FALSE = on saute la sélection (longue) et on prend
                        #         directement les termes FINAL_* plus bas
K_FOLDS <- 5
SEED    <- 2025
N_CORES <- max(1, parallel::detectCores() - 1)

for (p in c("mgcv", "parallel"))
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
library(mgcv)
library(parallel)

dir.create(OUT_DIR, showWarnings = FALSE)
set.seed(SEED)
PAR_CORES <- if (.Platform$OS.type == "windows") 1 else N_CORES

# ----------------------------------------------------------------------------
# 0. Lecture et découpage
# ----------------------------------------------------------------------------
# Le fichier d'origine est propre : séparateur « , », décimales « . », UTF-8.
# NE PAS l'ouvrir ni l'enregistrer avec Excel (Excel supprime les décimales).
lire_donnees <- function(path) {
  # Zip : on extrait le CSV dans un dossier temporaire (le zip n'est pas modifié)
  if (grepl("\\.zip$", path, ignore.case = TRUE)) {
    f <- unzip(path, exdir = file.path(tempdir(), "sample_auto_ulb"))
    f <- f[grepl("\\.csv$", f, ignore.case = TRUE)]
    if (!length(f)) stop("Aucun fichier CSV dans le zip ", path, call. = FALSE)
    cat("Zip lu :", basename(path), "->", basename(f[1]), "\n")
    path <- f[1]
  }
  # 0) Lignes entières entre guillemets (fichier importé dans Excel sur une
  #    seule colonne puis réenregistré) : "2021,0.94,...,""gasoil"",..."
  #    -> on retire les guillemets extérieurs et on dédouble les "" internes.
  #    Les valeurs, décimales comprises, sont intactes dans ce format.
  ech <- readLines(path, n = 50, warn = FALSE, encoding = "UTF-8")
  if (all(grepl('^".*"$', ech)) && any(grepl('""', ech))) {
    cat("Format détecté : chaque ligne est entre guillemets -> correction\n")
    tout <- readLines(path, warn = FALSE, encoding = "UTF-8")
    tout <- sub('^"', "", sub('"$', "", tout))
    tout <- gsub('""', '"', tout, fixed = TRUE)
    path <- file.path(tempdir(), "sample_auto_ulb_corrige.csv")
    writeLines(tout, path, useBytes = TRUE)
    rm(tout)
  }

  # 1) Encodage, d'après les octets du fichier : UTF-16 (« Texte Unicode »
  #    d'Excel), UTF-8 (fichier d'origine) ou Windows/latin1 (CSV d'Excel)
  b0  <- readBin(path, "raw", n = 2)
  if (length(b0) == 2 && b0[1] == as.raw(0xFF) && b0[2] == as.raw(0xFE)) {
    enc <- "UTF-16LE"
  } else {
    ech <- readLines(path, n = 5000, warn = FALSE)
    enc <- if (all(validUTF8(ech))) "UTF-8-BOM" else "latin1"
  }
  # 2) Séparateur : on garde le premier qui fait apparaître les colonnes
  #    attendues ; 3) décimale : « , » si l'exposition n'est pas lue en nombre
  attendues <- c("id", "purpose", "admi_risk_exposure", "claim_nb_tpl_md")
  nettoie <- function(n) sub("^(X\\.U\\.FEFF\\.|\u00ef\\.\\.\\.?|X\\.)", "", n)
  fmt <- NULL
  for (sp in c(",", ";", "\t")) {
    h <- tryCatch(suppressWarnings(read.csv(path, sep = sp, fileEncoding = enc,
                    nrows = 50, stringsAsFactors = FALSE)), error = function(e) NULL)
    if (is.null(h)) next
    names(h) <- nettoie(names(h))
    if (!all(attendues %in% names(h))) next
    dc <- if (is.numeric(h$admi_risk_exposure)) "." else ","
    fmt <- c(sp, dc, enc); break
  }
  if (is.null(fmt)) {
    l1 <- tryCatch(readLines(path, n = 1, warn = FALSE), error = function(e) "(illisible)")
    stop("Impossible de lire les colonnes du fichier :\n  ", path,
         "\n  Début de la première ligne : ", substr(l1, 1, 120),
         "\n  -> Ce n'est pas sample_auto_ulb.csv d'origine. Mets le zip du ",
         "professeur (sample_auto_ulb_1.zip) dans DATA_DIR.", call. = FALSE)
  }
  sep <- fmt[1]; dec <- fmt[2]
  d <- read.csv(path, sep = sep, dec = dec, stringsAsFactors = FALSE,
                fileEncoding = fmt[3], na.strings = c("NA", ""), check.names = TRUE)
  names(d) <- nettoie(names(d))
  cat(sprintf("Fichier lu : %d lignes, %d colonnes (séparateur « %s », décimales « %s », %s)\n",
              nrow(d), ncol(d), if (sep == "\t") "tabulation" else sep, dec, fmt[3]))

  # Contrôles avec messages clairs
  manque <- setdiff(c("id", "purpose", "admi_risk_exposure", "claim_nb_tpl_md",
                      "claim_amt_cut_tpl_md", "geo_postcode_lat"), names(d))
  if (length(manque))
    stop("Colonnes introuvables : ", paste(manque, collapse = ", "),
         "\n  -> Le fichier n'est pas le bon, ou il a été modifié. Réextrais ",
         "sample_auto_ulb.csv du zip, sans l'ouvrir dans Excel.", call. = FALSE)
  if (nrow(d) != 170318)
    stop("Le fichier contient ", nrow(d), " lignes au lieu de 170 318 : ",
         "ce n'est pas le fichier complet sample_auto_ulb.csv.", call. = FALSE)
  if (!is.numeric(d$admi_risk_exposure) ||
      any(d$admi_risk_exposure <= 0 | d$admi_risk_exposure > 1.01))
    stop("L'exposition n'est pas comprise entre 0 et 1 : les décimales ont été ",
         "perdues (fichier ouvert puis enregistré avec Excel ?).\n  -> Réextrais ",
         "sample_auto_ulb.csv du zip, sans l'ouvrir dans Excel.", call. = FALSE)
  d
}
raw <- lire_donnees(ORIG_PATH)

# Découpage du professeur : train_80 / train_20 (id lus dans le fichier
# train_80 ; seule la colonne id, un entier, est utilisée), game = à prédire.
if (file.exists(SPLIT_PATH)) {
  ids80 <- read.csv2(SPLIT_PATH, sep = ";", colClasses = "character")$id
  ids80 <- as.numeric(ids80)
} else {
  # repli : tirage 80/20 stratifié sur la survenance d'un sinistre
  tr <- raw[raw$purpose == "train", ]
  s  <- tr$claim_nb_tpl_md + tr$claim_nb_tpl_bi > 0
  ids80 <- unlist(lapply(split(tr$id, s), function(x) sample(x, round(0.8 * length(x)))))
}
raw$set <- ifelse(raw$purpose == "game", "game",
                  ifelse(raw$id %in% ids80, "train80", "train20"))
print(table(raw$set))

# ----------------------------------------------------------------------------
# 1. Nettoyage (mêmes règles pour les trois jeux, seuils calculés sur train_80)
# ----------------------------------------------------------------------------
df <- raw
is80 <- df$set == "train80"

# veh_years_claim_free : ~71 % de valeurs manquantes -> supprimée
df$veh_years_claim_free <- NULL

# 0 = non renseigné pour puissance et poids -> médiane
for (v in c("veh_power", "veh_weight", "veh_value")) {
  med <- median(df[[v]][is80 & df[[v]] > 0], na.rm = TRUE)
  df[[v]][is.na(df[[v]]) | df[[v]] == 0] <- med
}
# Plafonnement des valeurs extrêmes au quantile 99,5 % (ex. poids de 21 000 kg)
CAPS <- sapply(c("veh_power", "veh_weight", "veh_value"),
               function(v) unname(quantile(df[[v]][is80], 0.995)))
for (v in names(CAPS)) df[[v]] <- pmin(df[[v]], CAPS[[v]])
print(CAPS)

# Second conducteur : flag manquant -> pas de second conducteur ; son âge
# n'a de sens que si flag = 1 (facteur ordonné pour le « by = »)
df$driv_y_add_flg[is.na(df$driv_y_add_flg)] <- 0
df$driv_y_add_flg <- factor(df$driv_y_add_flg, levels = c(0, 1),
                            labels = c("non", "oui"))
df$driv_y_add_of <- factor(df$driv_y_add_flg, ordered = TRUE)
df$driv_y_age[is.na(df$driv_y_age)] <- median(df$driv_y_age[is80], na.rm = TRUE)

# Marques regroupées par origine, places en 3 classes
make_grp <- c(volkswagen = "german", bmw = "german", mercedes = "german",
              audi = "german", opel = "german", renault = "french",
              peugeot = "french", citroen = "french", ford = "american",
              fiat = "italian")
df$veh_make_grp <- factor(make_grp[tolower(df$veh_make)])
df$veh_make_grp[is.na(df$veh_make_grp)] <- "german"
df$veh_make_grp <- relevel(df$veh_make_grp, ref = "german")
df$veh_seats_grp <- cut(as.numeric(df$veh_seats), c(-Inf, 2, 5, Inf),
                        labels = c("small_1_2", "standard_3_5", "large_6_9"))
df$veh_seats_grp <- relevel(df$veh_seats_grp, ref = "standard_3_5")

# Facteurs, modalité la plus fréquente (sur train_80) en référence
for (v in c("veh_fuel", "veh_type", "veh_use", "geo_region_fr", "admi_risk_year")) {
  df[[v]] <- factor(df[[v]])
  df[[v]] <- relevel(df[[v]], ref = names(which.max(table(df[[v]][is80]))))
}
# Regroupements testés plus loin
df$veh_fuel_grp <- df$veh_fuel
levels(df$veh_fuel_grp)[levels(df$veh_fuel_grp) %in%
                          c("hybrid", "electricity")] <- "hybrid_electric"
df$veh_use_grp <- df$veh_use
levels(df$veh_use_grp)[levels(df$veh_use_grp) %in%
                         c("professional", "other")] <- "prof_other"

df$log_expo <- log(df$admi_risk_exposure)
# Coût moyen par sinistre (NA si aucun sinistre ou jeu game)
df$sev_md <- with(df, ifelse(claim_nb_tpl_md > 0, claim_amt_cut_tpl_md / claim_nb_tpl_md, NA))
df$sev_bi <- with(df, ifelse(claim_nb_tpl_bi > 0, claim_amt_cut_tpl_bi / claim_nb_tpl_bi, NA))

train80 <- df[df$set == "train80", ]
train20 <- df[df$set == "train20", ]
game    <- df[df$set == "game", ]
train_all <- df[df$set != "game", ]

cat(sprintf("\nFréquence brute (train_80) : MD %.4f   BI %.5f\n",
            sum(train80$claim_nb_tpl_md) / sum(train80$admi_risk_exposure),
            sum(train80$claim_nb_tpl_bi) / sum(train80$admi_risk_exposure)))
cat(sprintf("Coût moyen brut (train_80) : MD %.0f €   BI %.0f €\n",
            mean(train80$sev_md, na.rm = TRUE), mean(train80$sev_bi, na.rm = TRUE)))

# ----------------------------------------------------------------------------
# 2. Outils de modélisation (communs aux 4 modèles)
# ----------------------------------------------------------------------------
# Un « modèle » est décrit par : type ("freq" ou "sev"), variable réponse,
# termes. Les deux types diffèrent par la loi, l'offset et le score.
MODELS <- list(
  freq_md = list(type = "freq", resp = "claim_nb_tpl_md", label = "Fréquence MD"),
  freq_bi = list(type = "freq", resp = "claim_nb_tpl_bi", label = "Fréquence BI"),
  sev_md  = list(type = "sev",  resp = "sev_md",          label = "Sévérité MD"),
  sev_bi  = list(type = "sev",  resp = "sev_bi",          label = "Sévérité BI"))

has_smooth <- function(terms) any(grepl("^(s|ti|te)\\(", terms))

model_data <- function(spec, data)   # sévérité : seulement les contrats sinistrés
  if (spec$type == "sev") data[!is.na(data[[spec$resp]]), ] else data

fit_model <- function(spec, terms, data, nthreads = N_CORES) {
  data <- model_data(spec, data)
  rhs  <- if (length(terms)) paste(terms, collapse = " + ") else "1"
  if (spec$type == "freq") {
    f <- as.formula(paste(spec$resp, "~ offset(log_expo) +", rhs))
    if (!has_smooth(terms))
      return(gam(f, data = data, family = poisson(link = "log")))
    bam(f, data = data, family = poisson(link = "log"),
        method = "fREML", discrete = TRUE, nthreads = nthreads)
  } else {
    # peu d'observations : gam classique, estimation REML
    f <- as.formula(paste(spec$resp, "~", rhs))
    gam(f, data = data, family = Gamma(link = "log"), method = "REML")
  }
}

pois_deviance  <- function(y, mu) 2 * sum(ifelse(y > 0, y * log(y / mu), 0) - (y - mu))
gamma_deviance <- function(y, mu) 2 * sum(-log(y / mu) + (y - mu) / mu)
model_deviance <- function(spec, y, mu)
  if (spec$type == "freq") pois_deviance(y, mu) else gamma_deviance(y, mu)

# Score de validation croisée (plus grand = meilleur) :
#  fréquence -> log-vraisemblance de Poisson ; sévérité -> moins la déviance Gamma
fold_score <- function(spec, y, mu)
  if (spec$type == "freq") sum(dpois(y, mu, log = TRUE)) else -gamma_deviance(y, mu)

make_folds <- function(y, k) {
  f <- integer(length(y))
  for (g in split(seq_along(y), y > 0)) f[g] <- sample(rep_len(1:k, length(g)))
  split(seq_along(y), f)
}

cv_score <- function(spec, terms, data, folds) {
  mean(sapply(folds, function(test) {
    m  <- fit_model(spec, terms, data[-test, ], nthreads = 1)
    mu <- predict(m, data[test, ], type = "response")
    fold_score(spec, data[[spec$resp]][test], mu)
  }))
}

# ----------------------------------------------------------------------------
# 3. Sélection : forward CV -> backward -> regroupements -> interactions
# ----------------------------------------------------------------------------
CANDIDATES <- c(
  "veh_fuel", "veh_type", "veh_use", "geo_region_fr", "veh_seats_grp",
  "veh_make_grp", "driv_y_add_flg", "admi_risk_year",
  "s(veh_age)", "s(cont_seniority)", "s(driv_m_age)", "s(veh_value)",
  "s(veh_power)", "s(veh_weight)",
  "s(geo_postcode_lat, geo_postcode_lng, k = 30)",
  "s(driv_y_age, by = driv_y_add_of)")
REQUIRES <- list("s(driv_y_age, by = driv_y_add_of)" = "driv_y_add_flg")

forward_cv <- function(spec, data) {
  data   <- model_data(spec, data)
  folds  <- make_folds(data[[spec$resp]], K_FOLDS)
  cur    <- character(0)
  best   <- cv_score(spec, cur, data, folds)
  hist   <- data.frame(step = 0, added = "(aucune variable)", cv_score = best)
  cat(sprintf("[%s] modèle nul : score CV = %.2f\n", spec$label, best))
  repeat {
    left <- setdiff(CANDIDATES, cur)
    left <- left[sapply(left, function(v)
      is.null(REQUIRES[[v]]) || all(REQUIRES[[v]] %in% cur))]
    if (!length(left)) break
    sc <- unlist(mclapply(left, function(v)
      tryCatch(cv_score(spec, c(cur, v), data, folds), error = function(e) -Inf),
      mc.cores = PAR_CORES))
    names(sc) <- left
    print(data.frame(cv_score = round(sort(sc, decreasing = TRUE), 2)))
    if (max(sc) <= best) break
    v <- names(which.max(sc)); cur <- c(cur, v); best <- max(sc)
    hist <- rbind(hist, data.frame(step = nrow(hist), added = v, cv_score = best))
    cat(sprintf("  + %s  (score CV = %.2f)\n", v, best))
  }
  list(terms = cur, history = hist)
}

test_name <- function(spec) if (spec$type == "freq") "Chisq" else "F"
p_value <- function(a) a[2, ncol(a)]   # dernière colonne = Pr(>Chi) ou Pr(>F)

backward <- function(spec, terms, data, alpha = 0.05) {
  repeat {
    if (!length(terms)) break
    full <- fit_model(spec, terms, data)
    removable <- terms[!sapply(terms, function(v)
      any(sapply(REQUIRES[intersect(names(REQUIRES), terms)], function(r) v %in% r)))]
    pv <- sapply(removable, function(v) {
      red <- fit_model(spec, setdiff(terms, v), data)
      tryCatch(p_value(anova(red, full, test = test_name(spec))),
               error = function(e) NA)
    })
    print(round(pv, 4))
    if (all(is.na(pv)) || max(pv, na.rm = TRUE) <= alpha) break
    drop <- names(which.max(pv))
    cat(sprintf("  - %s retirée (p = %.3f)\n", drop, max(pv, na.rm = TRUE)))
    terms <- setdiff(terms, drop)
  }
  terms
}

try_grouping <- function(spec, terms, data, from, to, alpha = 0.05) {
  if (!from %in% terms) return(terms)
  new <- sub(paste0("^", from, "$"), to, terms)
  m1 <- fit_model(spec, terms, data); m2 <- fit_model(spec, new, data)
  p  <- tryCatch(p_value(anova(m2, m1, test = test_name(spec))), error = function(e) NA)
  cat(sprintf("Regroupement %s -> %s : p = %.4f, AIC %.2f -> %.2f\n",
              from, to, p, AIC(m1), AIC(m2)))
  if (is.na(p) || p > alpha || AIC(m2) < AIC(m1)) new else terms
}

INTERACTIONS <- list(
  list(need = c("s(driv_m_age)", "driv_y_add_flg"), term = "s(driv_m_age, by = driv_y_add_of)"),
  list(need = c("s(veh_age)", "veh_fuel"),          term = "s(veh_age, by = veh_fuel)"),
  list(need = c("s(veh_age)", "veh_use"),           term = "s(veh_age, by = veh_use)"),
  list(need = c("s(driv_m_age)", "s(veh_age)"),     term = "ti(driv_m_age, veh_age)"),
  list(need = c("s(cont_seniority)", "s(driv_m_age)"), term = "ti(cont_seniority, driv_m_age)"),
  list(need = c("s(driv_m_age)", "s(veh_weight)"),  term = "ti(driv_m_age, veh_weight)"),
  list(need = c("s(driv_m_age)", "s(veh_power)"),   term = "ti(driv_m_age, veh_power)"))

# Une interaction n'est gardée que si elle améliore le score de validation
# croisée (mêmes folds que le forward) ET est significative (p < 5 %).
# Le seul critère « dans l'échantillon » (p-value + AIC) retenait des
# interactions qui dégradaient ensuite la prédiction sur train_20.
add_interactions <- function(spec, terms, data, alpha = 0.05) {
  d     <- model_data(spec, data)
  folds <- make_folds(d[[spec$resp]], K_FOLDS)
  base  <- fit_model(spec, terms, data)
  cv0   <- cv_score(spec, terms, d, folds)
  res   <- data.frame()
  for (it in INTERACTIONS) {
    # un facteur peut être présent sous sa forme groupée (veh_fuel_grp...)
    present <- function(n) n %in% terms || paste0(n, "_grp") %in% terms
    if (!all(sapply(it$need, present))) next
    term <- it$term
    for (n in it$need) if (!n %in% terms && paste0(n, "_grp") %in% terms)
      term <- sub(n, paste0(n, "_grp"), term, fixed = TRUE)
    m <- tryCatch(fit_model(spec, c(terms, term), data), error = function(e) NULL)
    if (is.null(m)) next
    p   <- tryCatch(p_value(anova(base, m, test = test_name(spec))), error = function(e) NA)
    cv1 <- tryCatch(cv_score(spec, c(terms, term), d, folds), error = function(e) -Inf)
    garde <- !is.na(p) && p < alpha && cv1 > cv0
    res <- rbind(res, data.frame(interaction = term, p_value = p,
                                 gain_cv = cv1 - cv0, retenue = garde))
    if (garde) {
      cat(sprintf("  + interaction %s retenue (p = %.4f, gain CV = %.2f)\n",
                  term, p, cv1 - cv0))
      terms <- c(terms, term); base <- m; cv0 <- cv1
    }
  }
  if (nrow(res)) print(res, digits = 4)
  list(terms = terms, table = res)
}

build_model <- function(key) {
  spec <- MODELS[[key]]
  # graine propre à chaque modèle : les folds ne dépendent pas de l'ordre
  # dans lequel les modèles sont construits (résultats reproductibles)
  set.seed(SEED + match(key, names(MODELS)))
  cat("\n================ ", spec$label, " ================\n")
  fw <- forward_cv(spec, train80)
  write.csv(fw$history, file.path(OUT_DIR, paste0(key, "_forward_cv.csv")), row.names = FALSE)
  terms <- backward(spec, fw$terms, train80)
  terms <- try_grouping(spec, terms, train80, "veh_fuel", "veh_fuel_grp")
  terms <- try_grouping(spec, terms, train80, "veh_use",  "veh_use_grp")
  terms <- backward(spec, terms, train80)
  inter <- add_interactions(spec, terms, train80)
  if (nrow(inter$table))
    write.csv(inter$table, file.path(OUT_DIR, paste0(key, "_interactions.csv")), row.names = FALSE)
  inter$terms
}

# Termes de repli (RUN_SELECTION = FALSE) : résultat de la sélection obtenue
# sur le fichier d'origine avec SEED = 2025 (identique à RUN_SELECTION = TRUE).
FINAL <- list(
  freq_md = c("s(driv_m_age)", "s(cont_seniority)", "veh_fuel_grp", "geo_region_fr",
              "s(veh_age)", "s(veh_weight)", "s(veh_value)",
              "s(geo_postcode_lat, geo_postcode_lng, k = 30)", "veh_use_grp",
              "driv_y_add_flg", "s(driv_y_age, by = driv_y_add_of)",
              "s(veh_age, by = veh_use_grp)", "ti(driv_m_age, veh_age)"),
  freq_bi = c("s(driv_m_age)", "s(cont_seniority)", "geo_region_fr", "s(veh_age)"),
  sev_md  = c("admi_risk_year", "s(driv_m_age)"),
  sev_bi  = c("admi_risk_year", "geo_region_fr", "s(veh_weight)"))

if (RUN_SELECTION) {
  t0 <- Sys.time()
  for (k in names(MODELS)) FINAL[[k]] <- build_model(k)
  print(Sys.time() - t0)
}
for (k in names(MODELS))
  cat(sprintf("Termes retenus %-13s : %s\n", MODELS[[k]]$label,
              if (length(FINAL[[k]])) paste(FINAL[[k]], collapse = " + ") else "(aucun : constante seule)"))
writeLines(sapply(names(MODELS), function(k)
  paste0(MODELS[[k]]$label, " : ", paste(FINAL[[k]], collapse = " + "))),
  file.path(OUT_DIR, "termes_retenus.txt"))

# ----------------------------------------------------------------------------
# 4. Évaluation sur train_20 : GAM contre GLM (mêmes variables, en linéaire)
# ----------------------------------------------------------------------------
glm_terms <- function(terms) unique(unlist(lapply(terms, function(t) {
  if (!grepl("^(s|ti|te)\\(", t)) return(t)
  v <- setdiff(all.vars(str2lang(t)), "driv_y_add_of")
  if (grepl("^ti\\(", t)) return(paste(v, collapse = ":"))   # interaction linéaire
  sub("^driv_y_age$", "driv_y_age:driv_y_add_flg", v)
})))

fit_glm <- function(spec, terms, data) {
  data <- model_data(spec, data)
  rhs  <- if (length(terms)) paste(glm_terms(terms), collapse = " + ") else "1"
  if (spec$type == "freq")
    glm(as.formula(paste(spec$resp, "~ offset(log_expo) +", rhs)), data = data,
        family = poisson(link = "log"))
  else
    glm(as.formula(paste(spec$resp, "~", rhs)), data = data, family = Gamma(link = "log"))
}

# Quatre variantes sont comparées sur train_20 (jeu de validation) :
#   constante (aucune variable), GAM complet, GAM sans les interactions, GLM.
#   La meilleure est retenue.
# (Le vrai jeu de test est le jeu « game », dont les sinistres sont inconnus.)
is_interaction <- function(t)
  grepl("^ti\\(", t) | (grepl("by =", t) & !grepl("driv_y_age", t))

variantes <- function(terms) {
  v <- list(GAM = terms)
  if (any(is_interaction(terms))) v$GAM_sans_inter <- terms[!is_interaction(terms)]
  v
}

fit_variant <- function(spec, nom, terms, data)
  if (nom == "GLM") fit_glm(spec, terms, data) else fit_model(spec, terms, data)

FIT   <- list()   # variante retenue, estimée sur train_80
CHOIX <- list()   # nom et termes de la variante retenue
EVAL  <- data.frame()
for (k in names(MODELS)) {
  spec <- MODELS[[k]]
  te <- model_data(spec, train20); y <- te[[spec$resp]]
  # « Constante » = aucune variable (fréquence ou coût moyen identique pour tous)
  cand <- c(list(Constante = character(0)), variantes(FINAL[[k]]),
            list(GLM = FINAL[[k]]))
  dev <- sapply(names(cand), function(n) {
    m <- fit_variant(spec, n, cand[[n]], train80)
    model_deviance(spec, y, predict(m, te, type = "response"))
  })
  best <- names(which.min(dev))
  CHOIX[[k]] <- list(nom = best, terms = cand[[best]])
  FIT[[k]] <- fit_variant(spec, best, cand[[best]], train80)
  EVAL <- rbind(EVAL, data.frame(modele = spec$label, n_valid = length(y),
                                 variante = names(dev), deviance_train20 = dev,
                                 retenue = names(dev) == best))
  sink(file.path(OUT_DIR, paste0(k, "_summary.txt"))); print(summary(FIT[[k]])); sink()
  cat("\n----", spec$label, ":", best, "----\n"); print(summary(FIT[[k]]))
}
cat("\n==== Déviance sur train_20 (plus bas = meilleur) ====\n")
print(EVAL, digits = 6, row.names = FALSE)
write.csv(EVAL, file.path(OUT_DIR, "evaluation_train20.csv"), row.names = FALSE)

# ----------------------------------------------------------------------------
# 5. Prime technique : contrôle sur train_20
# ----------------------------------------------------------------------------
# prime (pour l'exposition du contrat) = E[N_MD] E[S_MD] + E[N_BI] E[S_BI]
predict_all <- function(models, data) {
  p <- sapply(names(MODELS), function(k)
    as.numeric(predict(models[[k]], data, type = "response")))
  if (is.null(dim(p))) p <- t(p)
  out <- data.frame(id = data$id, exposition = data$admi_risk_exposure,
                    freq_md = p[, "freq_md"], sev_md = p[, "sev_md"],
                    freq_bi = p[, "freq_bi"], sev_bi = p[, "sev_bi"])
  out$prime          <- with(out, freq_md * sev_md + freq_bi * sev_bi)
  out$prime_annuelle <- out$prime / out$exposition
  out
}

P20 <- predict_all(FIT, train20)
P20$cout_obs <- train20$claim_amt_cut_tpl_md + train20$claim_amt_cut_tpl_bi
FIT_GLM <- lapply(setNames(names(MODELS), names(MODELS)),
                  function(k) fit_glm(MODELS[[k]], FINAL[[k]], train80))
P20_glm <- predict_all(FIT_GLM, train20)

# Indice de Gini (courbe de Lorenz ordonnée) : capacité à classer les risques
gini <- function(obs, pred, expo) {
  o <- order(pred / expo)
  x <- cumsum(expo[o]) / sum(expo); y <- cumsum(obs[o]) / sum(obs)
  1 - 2 * sum(diff(c(0, x)) * (y + c(0, head(y, -1))) / 2)
}
prime_tab <- data.frame(
  modele = c("Prime retenue (meilleure variante par modèle)", "Prime tout GLM"),
  cout_observe = sum(P20$cout_obs),
  prime_totale = c(sum(P20$prime), sum(P20_glm$prime)),
  gini = c(gini(P20$cout_obs, P20$prime, P20$exposition),
           gini(P20$cout_obs, P20_glm$prime, P20_glm$exposition)))
prime_tab$ratio_obs_sur_prime <- prime_tab$cout_observe / prime_tab$prime_totale
cat("\n==== Prime technique sur train_20 ====\n"); print(prime_tab, digits = 5, row.names = FALSE)
write.csv(prime_tab, file.path(OUT_DIR, "prime_train20.csv"), row.names = FALSE)

# Décomposition par garantie : nombre de sinistres et coût, observés / prédits
decomp <- data.frame(
  garantie = c("MD", "BI"),
  sinistres_obs  = c(sum(train20$claim_nb_tpl_md), sum(train20$claim_nb_tpl_bi)),
  sinistres_pred = c(sum(P20$freq_md), sum(P20$freq_bi)),
  cout_obs  = c(sum(train20$claim_amt_cut_tpl_md), sum(train20$claim_amt_cut_tpl_bi)),
  cout_pred = c(sum(P20$freq_md * P20$sev_md), sum(P20$freq_bi * P20$sev_bi)))
decomp$ratio_cout <- decomp$cout_obs / decomp$cout_pred
print(decomp, digits = 5, row.names = FALSE)
write.csv(decomp, file.path(OUT_DIR, "prime_train20_par_garantie.csv"), row.names = FALSE)

trace_deciles_prime <- function() {
  par(mfrow = c(1, 1), mar = c(4.3, 4.5, 2.6, 1))
  f   <- P20$prime_annuelle
  dec <- cut(f, unique(quantile(f, 0:10 / 10)), include.lowest = TRUE)
  obs <- tapply(P20$cout_obs, dec, sum) / tapply(P20$exposition, dec, sum)
  pre <- tapply(P20$prime,    dec, sum) / tapply(P20$exposition, dec, sum)
  plot(seq_along(obs), obs, type = "b", lty = 2, pch = 1, ylim = range(c(0, obs, pre)),
       xlab = "Décile de prime technique", ylab = "Coût annuel moyen (€)",
       main = "Prime technique - train_20")
  lines(seq_along(pre), pre, type = "b", pch = 16, col = "#1f5f9e")
  legend("topleft", c("coût observé", "prime prédite"), lty = c(2, 1),
         pch = c(1, 16), col = c("black", "#1f5f9e"))
}
if (interactive()) trace_deciles_prime()
pdf(file.path(OUT_DIR, "prime_deciles_train20.pdf"), 7, 5); trace_deciles_prime(); invisible(dev.off())

# ----------------------------------------------------------------------------
# 6. Modèles finaux sur les 127 745 contrats et prédiction du jeu « game »
# ----------------------------------------------------------------------------
FIT_ALL <- lapply(setNames(names(MODELS), names(MODELS)), function(k)
  fit_variant(MODELS[[k]], CHOIX[[k]]$nom, CHOIX[[k]]$terms, train_all))
PG <- predict_all(FIT_ALL, game)
stopifnot(nrow(PG) == 42573, !anyNA(PG), all(PG$prime > 0))
write.csv(PG, file.path(OUT_DIR, "predictions_game.csv"), row.names = FALSE)
cat("\n==== Jeu game : primes techniques ====\n")
print(summary(PG[, c("freq_md", "sev_md", "freq_bi", "sev_bi", "prime", "prime_annuelle")]))
cat(sprintf("Prime totale game : %.0f €  (exposition totale %.1f années)\n",
            sum(PG$prime), sum(PG$exposition)))

# ----------------------------------------------------------------------------
# 7. Graphiques des effets en relativité (modèles estimés sur train_80)
# ----------------------------------------------------------------------------
# Chaque courbe vaut 1 à la valeur médiane de la variable ;
# relativité(x) = exp(f(x) - f(réf)), IC 95 % calculé avec m$Vp.
relativite <- function(m, var, data, ref = median(data[[var]]), titre = var,
                       couleur = "#1f5f9e", n = 200) {
  xs <- seq(min(data[[var]]), max(data[[var]]), length.out = n)
  nd <- data[rep(1, n + 1), ]; nd[[var]] <- c(xs, ref)
  X  <- if (inherits(m, "bam")) predict(m, nd, type = "lpmatrix", discrete = FALSE)
        else predict(m, nd, type = "lpmatrix")
  sm <- m$smooth[[which(sapply(m$smooth, function(s)
          identical(s$term, var) && s$by == "NA"))]]
  cols <- sm$first.para:sm$last.para
  D   <- sweep(X[1:n, cols, drop = FALSE], 2, X[n + 1, cols])
  fit <- drop(D %*% coef(m)[cols]); se <- sqrt(rowSums((D %*% m$Vp[cols, cols]) * D))
  y <- exp(fit); lo <- exp(fit - 1.96 * se); hi <- exp(fit + 1.96 * se)
  plot(xs, y, type = "n", log = "y", ylim = range(c(lo, hi)), xlab = titre,
       ylab = paste0("Relativité (réf. = ", round(ref, 1), ")"), main = titre)
  polygon(c(xs, rev(xs)), c(lo, rev(hi)), col = "#d6e4f3", border = NA)
  lines(xs, y, lwd = 2, col = couleur)
  abline(h = 1, lty = 2, col = "grey50"); abline(v = ref, lty = 3, col = "grey60")
  invisible(data.frame(x = xs, relativite = y, ic_bas = lo, ic_haut = hi))
}
carte_spatiale <- function(m, data, titre = "Effet géographique (relativité)") {
  tt <- predict(m, data, type = "terms")
  z  <- tt[, grep("geo_postcode_lat", colnames(tt))[1]]
  pts <- unique(data.frame(lng = data$geo_postcode_lng, lat = data$geo_postcode_lat, z = z))
  rel <- exp(pts$z - median(z))
  pal <- colorRampPalette(c("#2c7bb6", "#ffffbf", "#d7191c"))(50)
  br  <- seq(log(min(rel)), log(max(rel)), length.out = 51)
  plot(pts$lng, pts$lat, pch = 16, asp = 1.5, xlab = "Longitude", ylab = "Latitude",
       col = pal[cut(log(rel), br, include.lowest = TRUE)], main = titre)
  legend("bottomleft", bty = "n", pch = 16, title = "Relativité",
         legend = sprintf("%.2f", exp(br[c(1, 26, 51)])), col = pal[c(1, 25, 50)])
}
TITRES <- c(driv_m_age = "Âge du conducteur principal",
            cont_seniority = "Ancienneté du contrat (années)",
            veh_age = "Âge du véhicule (années)", veh_value = "Valeur du véhicule (€)",
            veh_power = "Puissance (kW)", veh_weight = "Poids (kg)",
            driv_y_age = "Âge du second conducteur")

trace_effets <- function(m, data, couleur, label) {
  sm <- m$smooth
  if (!length(sm)) return(invisible(FALSE))
  spatial <- sapply(sm, function(s) "geo_postcode_lat" %in% s$term)
  ordre <- c(which(!spatial), which(spatial)); n <- length(ordre)
  par(mfrow = if (n <= 3) c(1, n) else c(2, ceiling(n / 2)), mar = c(4.3, 4.5, 2.6, 1),
      oma = c(0, 0, 1.5, 0))
  for (i in ordre) {
    s <- sm[[i]]
    if (spatial[i]) carte_spatiale(m, data)
    else if (length(s$term) == 1 && s$by == "NA")
      relativite(m, s$term, data, titre = if (s$term %in% names(TITRES)) TITRES[[s$term]] else s$term,
                 couleur = couleur)
    else plot(m, select = i, trans = exp, shade = TRUE, scale = 0, seWithMean = TRUE, scheme = 2)
  }
  mtext(label, outer = TRUE, font = 2)
  invisible(TRUE)
}

for (k in names(MODELS)) {
  m <- FIT[[k]]; d <- model_data(MODELS[[k]], train80)
  col <- if (grepl("bi", k)) "#a23b3b" else "#1f5f9e"
  if (!inherits(m, "gam") || !length(m$smooth)) next
  if (interactive()) trace_effets(m, d, col, MODELS[[k]]$label)
  haut <- if (length(m$smooth) <= 3) 600 else 1100   # 1 ou 2 rangées de graphiques
  png(file.path(OUT_DIR, paste0(k, "_effets.png")), 1650, haut, res = 140)
  trace_effets(m, d, col, MODELS[[k]]$label); invisible(dev.off())
}

# Vérification par backfitting (cours) : fréquence MD, âge du conducteur
if (inherits(FIT$freq_md, "gam") && "s(driv_m_age)" %in% CHOIX$freq_md$terms) {
  tmp <- train80; tmp$pred <- fitted(FIT$freq_md)
  mm  <- aggregate(cbind(obs = claim_nb_tpl_md, exp = pred) ~ driv_m_age, tmp, sum)
  corr <- gam(obs ~ s(driv_m_age), offset = log(exp), family = poisson(), data = mm)
  cat("Correction backfitting (devrait être ~1) : range =",
      round(range(exp(predict(corr))), 3), "\n")
}

saveRDS(list(FIT = FIT, FIT_ALL = FIT_ALL, FINAL = FINAL, CHOIX = CHOIX, EVAL = EVAL),
        file.path(OUT_DIR, "modeles.rds"))
cat("\nTerminé. Résultats dans :", normalizePath(OUT_DIR), "\n")
