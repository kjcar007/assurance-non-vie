###############################################################################
#  ACTU-F4001 - Assurance Non-Vie II - Projet P&V
#  Modeles de frequence et de severite RC auto
#  (version adaptee : lit directement train.csv et test.csv, sans fichier zip)
#
#  Garanties : sinistres materiels (MD) et corporels (BI)
#
#  Frequence : N_i ~ Poisson(mu_i), log(mu_i) = log(d_i) + predicteur
#  Severite  : S_i | N_i > 0 ~ Gamma, log(E[S_i]) = predicteur
#
#  Demarche :
#   0. Lecture de train.csv (calibrage) et test.csv (verification)
#   1. Nettoyage, plafonnement des valeurs extremes, regroupements
#   2. Pour chacun des 4 modeles (frequence MD/BI, severite MD/BI), sur le TRAIN :
#        forward par validation croisee 5 folds -> backward -> regroupements
#        -> interactions (gardees seulement si elles ameliorent le score CV)
#   3. Choix de la variante (constante / GAM complet / GAM sans interactions / GLM)
#      par validation croisee sur le TRAIN ; le TEST ne sert qu'a verifier
#   4. Evaluation train / test, effets, dependances partielles et observe vs predit
#   5. Reestimation sur train + test et prediction des contrats "game" (sinistres masques)
#   6. Graphiques des effets (relativites) et verification par backfitting
#
#  Lancer le fichier en entier : Source (Ctrl+Shift+S) dans RStudio.
###############################################################################

# ----------------------------------------------------------------------------
# Parametres
# ----------------------------------------------------------------------------
# Dossier contenant train.csv et test.csv (utiliser des /, une seule paire de guillemets)
DATA_DIR   <- Sys.getenv("DATA_DIR", unset = "C:/Users/melis/PycharmProjects/assurance-non-vie")
TRAIN_PATH <- file.path(DATA_DIR, "train.csv")
TEST_PATH  <- file.path(DATA_DIR, "test.csv")
OUT_DIR    <- file.path(DATA_DIR, "outputs_tarif")

RUN_SELECTION <- as.logical(Sys.getenv("RUN_SELECTION", unset = "TRUE"))
                        # TRUE  = selection complete (longue)
                        # FALSE = on saute la selection et on prend directement les termes FINAL plus bas
PREDIRE_GAME  <- TRUE   # TRUE = predit aussi les contrats "game" (sinistres masques) presents dans les deux fichiers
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
# 0. Lecture : train.csv et test.csv
# ----------------------------------------------------------------------------
# Les deux fichiers contiennent des contrats etiquetes (purpose = "train") et des
# contrats "game" dont les sinistres sont inconnus (NA). Le calibrage utilise
# uniquement les contrats etiquetes de train.csv ; test.csv sert a verifier.
lire_csv <- function(path) {
  if (!file.exists(path)) stop("Fichier introuvable : ", path, call. = FALSE)
  l1  <- readLines(path, n = 1, warn = FALSE)
  sep <- if (lengths(regmatches(l1, gregexpr(";", l1))) >
             lengths(regmatches(l1, gregexpr(",", l1)))) ";" else ","
  d <- read.csv(path, sep = sep, stringsAsFactors = FALSE, encoding = "UTF-8",
                na.strings = c("NA", ""), check.names = TRUE)
  names(d) <- sub("^.*admi_risk_year$", "admi_risk_year", names(d))   # enleve un eventuel BOM
  manque <- setdiff(c("id", "purpose", "admi_risk_exposure", "claim_nb_tpl_md",
                      "claim_amt_cut_tpl_md", "geo_postcode_lat"), names(d))
  if (length(manque))
    stop("Colonnes introuvables dans ", basename(path), " : ", paste(manque, collapse = ", "), call. = FALSE)
  if (!is.numeric(d$admi_risk_exposure) ||
      any(d$admi_risk_exposure <= 0 | d$admi_risk_exposure > 1.01, na.rm = TRUE))
    stop("L'exposition de ", basename(path), " n'est pas comprise entre 0 et 1 (decimales perdues ?).",
         call. = FALSE)
  cat(sprintf("%s : %d lignes, %d colonnes\n", basename(path), nrow(d), ncol(d)))
  d
}
raw <- rbind(cbind(lire_csv(TRAIN_PATH), set = "train"),
             cbind(lire_csv(TEST_PATH),  set = "test"))
raw$set[raw$purpose == "game"] <- "game"          # contrats sans sinistres connus
print(table(raw$set))

# ----------------------------------------------------------------------------
# 1. Nettoyage (memes regles pour les trois jeux, seuils calcules sur le train)
# ----------------------------------------------------------------------------
df <- raw
is80 <- df$set == "train"

# veh_years_claim_free : ~71 % de valeurs manquantes -> supprimee
df$veh_years_claim_free <- NULL

# 0 = non renseigne pour puissance et poids -> mediane
for (v in c("veh_power", "veh_weight", "veh_value")) {
  med <- median(df[[v]][is80 & df[[v]] > 0], na.rm = TRUE)
  df[[v]][is.na(df[[v]]) | df[[v]] == 0] <- med
}
# Plafonnement des valeurs extremes au quantile 99,5 % (ex. poids de 21 000 kg)
CAPS <- sapply(c("veh_power", "veh_weight", "veh_value"),
               function(v) unname(quantile(df[[v]][is80], 0.995)))
for (v in names(CAPS)) df[[v]] <- pmin(df[[v]], CAPS[[v]])
print(CAPS)

# Second conducteur : flag manquant -> pas de second conducteur ; son age
# n'a de sens que si flag = 1 (facteur ordonne pour le "by =")
df$driv_y_add_flg[is.na(df$driv_y_add_flg)] <- 0
df$driv_y_add_flg <- factor(df$driv_y_add_flg, levels = c(0, 1),
                            labels = c("non", "oui"))
df$driv_y_add_of <- factor(df$driv_y_add_flg, ordered = TRUE)
df$driv_y_age[is.na(df$driv_y_age)] <- median(df$driv_y_age[is80], na.rm = TRUE)

# Marques regroupees par origine, places en 3 classes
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

# Facteurs, modalite la plus frequente (sur train) en reference
for (v in c("veh_fuel", "veh_type", "veh_use", "geo_region_fr", "admi_risk_year")) {
  df[[v]] <- factor(df[[v]])
  df[[v]] <- relevel(df[[v]], ref = names(which.max(table(df[[v]][is80]))))
}
# Regroupements testes plus loin
df$veh_fuel_grp <- df$veh_fuel
levels(df$veh_fuel_grp)[levels(df$veh_fuel_grp) %in%
                          c("hybrid", "electricity")] <- "hybrid_electric"
df$veh_use_grp <- df$veh_use
levels(df$veh_use_grp)[levels(df$veh_use_grp) %in%
                         c("professional", "other")] <- "prof_other"

df$log_expo <- log(df$admi_risk_exposure)
# Cout moyen par sinistre (NA si aucun sinistre ou jeu game)
df$sev_md <- with(df, ifelse(claim_nb_tpl_md > 0, claim_amt_cut_tpl_md / claim_nb_tpl_md, NA))
df$sev_bi <- with(df, ifelse(claim_nb_tpl_bi > 0, claim_amt_cut_tpl_bi / claim_nb_tpl_bi, NA))

train_df <- df[df$set == "train", ]
test_df <- df[df$set == "test", ]
game    <- df[df$set == "game", ]
train_test_df <- df[df$set != "game", ]

cat(sprintf("\nFrequence brute (train) : MD %.4f   BI %.5f\n",
            sum(train_df$claim_nb_tpl_md) / sum(train_df$admi_risk_exposure),
            sum(train_df$claim_nb_tpl_bi) / sum(train_df$admi_risk_exposure)))
cat(sprintf("Cout moyen brut (train) : MD %.0f EUR   BI %.0f EUR\n",
            mean(train_df$sev_md, na.rm = TRUE), mean(train_df$sev_bi, na.rm = TRUE)))

# ----------------------------------------------------------------------------
# 2. Outils de modelisation (communs aux 4 modeles)
# ----------------------------------------------------------------------------
# Un "modele" est decrit par : type ("freq" ou "sev"), variable reponse,
# termes. Les deux types different par la loi, l'offset et le score.
MODELS <- list(
  freq_md = list(type = "freq", resp = "claim_nb_tpl_md", label = "Frequence MD"),
  freq_bi = list(type = "freq", resp = "claim_nb_tpl_bi", label = "Frequence BI"),
  sev_md  = list(type = "sev",  resp = "sev_md",          label = "Severite MD"),
  sev_bi  = list(type = "sev",  resp = "sev_bi",          label = "Severite BI"))

has_smooth <- function(terms) any(grepl("^(s|ti|te)\\(", terms))

model_data <- function(spec, data)   # severite : seulement les contrats sinistres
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

# Score de validation croisee (plus grand = meilleur) :
#  frequence -> log-vraisemblance de Poisson ; severite -> moins la deviance Gamma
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
# 3. Selection : forward CV -> backward -> regroupements -> interactions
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
  cat(sprintf("[%s] modele nul : score CV = %.2f\n", spec$label, best))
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
p_value <- function(a) a[2, ncol(a)]   # derniere colonne = Pr(>Chi) ou Pr(>F)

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
    cat(sprintf("  - %s retiree (p = %.3f)\n", drop, max(pv, na.rm = TRUE)))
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

# Une interaction n'est gardee que si elle ameliore le score de validation
# croisee (memes folds que le forward) ET est significative (p < 5 %).
# Le seul critere "dans l'echantillon" (p-value + AIC) retenait des
# interactions qui degradaient ensuite la prediction sur test.
add_interactions <- function(spec, terms, data, alpha = 0.05) {
  d     <- model_data(spec, data)
  folds <- make_folds(d[[spec$resp]], K_FOLDS)
  base  <- fit_model(spec, terms, data)
  cv0   <- cv_score(spec, terms, d, folds)
  res   <- data.frame()
  for (it in INTERACTIONS) {
    # un facteur peut etre present sous sa forme groupee (veh_fuel_grp...)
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
  # graine propre a chaque modele : les folds ne dependent pas de l'ordre
  # dans lequel les modeles sont construits (resultats reproductibles)
  set.seed(SEED + match(key, names(MODELS)))
  cat("\n================ ", spec$label, " ================\n")
  fw <- forward_cv(spec, train_df)
  write.csv(fw$history, file.path(OUT_DIR, paste0(key, "_forward_cv.csv")), row.names = FALSE)
  terms <- backward(spec, fw$terms, train_df)
  terms <- try_grouping(spec, terms, train_df, "veh_fuel", "veh_fuel_grp")
  terms <- try_grouping(spec, terms, train_df, "veh_use",  "veh_use_grp")
  terms <- backward(spec, terms, train_df)
  inter <- add_interactions(spec, terms, train_df)
  if (nrow(inter$table))
    write.csv(inter$table, file.path(OUT_DIR, paste0(key, "_interactions.csv")), row.names = FALSE)
  inter$terms
}

# Termes de repli (RUN_SELECTION = FALSE) : resultat de la selection obtenue
# sur le fichier d'origine avec SEED = 2025 (identique a RUN_SELECTION = TRUE).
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
# 4. Evaluation sur test : GAM contre GLM (memes variables, en lineaire)
# ----------------------------------------------------------------------------
glm_terms <- function(terms) unique(unlist(lapply(terms, function(t) {
  if (!grepl("^(s|ti|te)\\(", t)) return(t)
  v <- setdiff(all.vars(str2lang(t)), "driv_y_add_of")
  if (grepl("^ti\\(", t)) return(paste(v, collapse = ":"))   # interaction lineaire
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

# Quatre variantes sont comparees (choix par CV sur le train, verification sur test) :
#   constante (aucune variable), GAM complet, GAM sans les interactions, GLM.
#   La meilleure est retenue.
# (test.csv sert de jeu de verification ; les contrats "game" ont des sinistres inconnus.)
is_interaction <- function(t)
  grepl("^ti\\(", t) | (grepl("by =", t) & !grepl("driv_y_age", t))

variantes <- function(terms) {
  v <- list(GAM = terms)
  if (any(is_interaction(terms))) v$GAM_sans_inter <- terms[!is_interaction(terms)]
  v
}

fit_variant <- function(spec, nom, terms, data)
  if (nom == "GLM") fit_glm(spec, terms, data) else fit_model(spec, terms, data)

FIT   <- list()   # variante retenue, estimee sur train
CHOIX <- list()   # nom et termes de la variante retenue
EVAL  <- data.frame()
for (k in names(MODELS)) {
  spec <- MODELS[[k]]
  set.seed(SEED + 100 + match(k, names(MODELS)))
  d_tr <- model_data(spec, train_df)
  folds <- make_folds(d_tr[[spec$resp]], K_FOLDS)
  te <- model_data(spec, test_df); y <- te[[spec$resp]]
  # "Constante" = aucune variable (frequence ou cout moyen identique pour tous)
  cand <- c(list(Constante = character(0)), variantes(FINAL[[k]]),
            list(GLM = FINAL[[k]]))
  # CHOIX de la variante : deviance par validation croisee sur le TRAIN uniquement
  dev_cv <- sapply(names(cand), function(n)
    tryCatch(sum(sapply(folds, function(f) {
      m <- fit_variant(spec, n, cand[[n]], d_tr[-f, ])
      model_deviance(spec, d_tr[[spec$resp]][f], predict(m, d_tr[f, ], type = "response"))
    })), error = function(e) Inf))
  best <- names(which.min(dev_cv))
  # VERIFICATION sur le TEST (ne sert pas au choix)
  dev_te <- sapply(names(cand), function(n) {
    m <- fit_variant(spec, n, cand[[n]], train_df)
    model_deviance(spec, y, predict(m, te, type = "response"))
  })
  CHOIX[[k]] <- list(nom = best, terms = cand[[best]])
  FIT[[k]] <- fit_variant(spec, best, cand[[best]], train_df)
  EVAL <- rbind(EVAL, data.frame(modele = spec$label, n_test = length(y),
                                 variante = names(cand), deviance_cv_train = dev_cv,
                                 deviance_test = dev_te, retenue = names(cand) == best))
  sink(file.path(OUT_DIR, paste0(k, "_summary.txt"))); print(summary(FIT[[k]])); sink()
  cat("\n----", spec$label, ": variante retenue (CV sur train) =", best, "----\n"); print(summary(FIT[[k]]))
}
cat("\n==== Deviance : validation croisee sur train (choix) et test (verification) ====\n")
print(EVAL, digits = 6, row.names = FALSE)
write.csv(EVAL, file.path(OUT_DIR, "evaluation_variantes.csv"), row.names = FALSE)

# ----------------------------------------------------------------------------
# 5. Evaluation train / test et figures (modele retenu pour chacun des 4 modeles)
# ----------------------------------------------------------------------------
# Pour chaque modele : tableaux (deviance et AIC, coefficients, evaluation train / test),
# effets non lineaires, dependances partielles calculees sur le test,
# observe vs predit (10 groupes de risque) sur le train ET sur le test.
sauver <- function(nom, fn, w = 11, h = 7) {
  png(file.path(OUT_DIR, nom), width = w, height = h, units = "in", res = 150); fn(); invisible(dev.off())
  pdf(file.path(OUT_DIR, sub("\\.png$", ".pdf", nom)), width = w, height = h); fn(); invisible(dev.off())
  if (interactive()) fn()          # affichage dans le panneau Plots
}
set_var <- function(nd, v, val) {  # remplace une variable chez tous les contrats
  nd[[v]] <- rep(val, nrow(nd))
  if (v == "driv_y_add_flg")
    nd$driv_y_add_of <- factor(as.character(nd$driv_y_add_flg), levels = c("non", "oui"), ordered = TRUE)
  nd
}
moy_pred <- function(spec, m, d) {   # frequence moyenne (freq) ou cout moyen (sev) predit
  mu <- as.numeric(predict(m, d, type = "response"))
  if (spec$type == "freq") sum(mu) / sum(d$admi_risk_exposure) else mean(mu)
}
bilan_modele <- function(spec, m, m0, d, nom) {
  d <- model_data(spec, d); y <- d[[spec$resp]]
  mu  <- as.numeric(predict(m,  d, type = "response"))
  mu0 <- as.numeric(predict(m0, d, type = "response"))
  dv <- model_deviance(spec, y, mu); dv0 <- model_deviance(spec, y, mu0)
  if (spec$type == "freq") {
    e <- d$admi_risk_exposure
    out <- data.frame(echantillon = nom, n = nrow(d), sinistres_obs = sum(y),
                      sinistres_pred = round(sum(mu), 1), freq_obs = round(sum(y) / sum(e), 5),
                      freq_pred = round(sum(mu) / sum(e), 5), biais_global = round(sum(mu) / sum(y), 3))
  } else {
    out <- data.frame(echantillon = nom, n = nrow(d), cout_moyen_obs = round(mean(y)),
                      cout_moyen_pred = round(mean(mu)), biais_global = round(mean(mu) / mean(y), 3))
  }
  cbind(out, deviance = round(dv, 2), deviance_moyenne = round(dv / nrow(d), 5),
        deviance_constante_train = round(dv0, 2), pct_deviance_expliquee = round(100 * (1 - dv / dv0), 2))
}
calib_base <- function(spec, m, d, titre) {   # observe (pointilles) vs predit (bleu) par groupe de risque
  d <- model_data(spec, d); y <- d[[spec$resp]]
  mu <- as.numeric(predict(m, d, type = "response")); e <- d$admi_risk_exposure
  G <- if (nrow(d) < 200) 5 else N_GROUPES
  if (spec$type == "freq") {
    g <- cut(rank(mu / e, ties.method = "first"), breaks = G, labels = FALSE)
    obs <- tapply(y, g, sum) / tapply(e, g, sum); pred <- tapply(mu, g, sum) / tapply(e, g, sum)
    yl <- "Frequence de sinistres"
  } else {
    g <- cut(rank(mu, ties.method = "first"), breaks = G, labels = FALSE)
    obs <- tapply(y, g, mean); pred <- tapply(mu, g, mean); yl <- "Cout moyen par sinistre"
  }
  plot(seq_len(G), obs, type = "b", lty = 3, pch = 1, ylim = range(c(obs, pred)),
       xlab = "Groupe de risque predit (1 = plus faible)", ylab = yl, main = titre, cex.main = 0.9)
  lines(seq_len(G), pred, type = "b", pch = 16, col = "blue")
}
N_GROUPES <- 10
EVAL_FIG <- data.frame()
for (k in names(MODELS)) {
  spec <- MODELS[[k]]; m <- FIT[[k]]
  cat("\n====", spec$label, ": variante", CHOIX[[k]]$nom, "====\n")
  m0 <- fit_variant(spec, "Constante", character(0), train_df)
  tr <- model_data(spec, train_df); te <- model_data(spec, test_df)

  # tableaux
  tab1 <- data.frame(Modele = c("Modele nul", paste("Modele final :", CHOIX[[k]]$nom)),
                     Deviance = c(deviance(m0), deviance(m)), AIC = c(AIC(m0), AIC(m)))
  write.csv(tab1, file.path(OUT_DIR, paste0(k, "_tableau1_nul_vs_final.csv")), row.names = FALSE)
  sm <- summary(m)
  unif <- function(tp, ty) {      # colonnes homogenes : estimation (ou edf), erreur std (ou ref.df), stat, p-value
    d <- data.frame(Type = ty, Terme = rownames(tp), tp[, 1:4, drop = FALSE], row.names = NULL)
    names(d) <- c("Type", "Terme", "Estimation_ou_edf", "ErreurStd_ou_refdf", "Stat", "p_value"); d
  }
  tab2 <- rbind(if (!is.null(sm$p.table)) unif(sm$p.table, "Parametrique"),
                if (!is.null(sm$s.table)) unif(sm$s.table, "Lisse (edf)"))
  if (is.null(tab2)) tab2 <- data.frame(Type = "Parametrique", Terme = names(coef(m)), Estimation_ou_edf = coef(m), row.names = NULL)
  write.csv(tab2, file.path(OUT_DIR, paste0(k, "_tableau2_coefficients.csv")), row.names = FALSE)
  ev <- rbind(bilan_modele(spec, m, m0, train_df, "train"), bilan_modele(spec, m, m0, test_df, "test"))
  print(ev, row.names = FALSE)
  write.csv(ev, file.path(OUT_DIR, paste0(k, "_tableau4_evaluation.csv")), row.names = FALSE)
  EVAL_FIG <- rbind(EVAL_FIG, cbind(modele = spec$label, variante = CHOIX[[k]]$nom, ev[, c("echantillon", "biais_global", "deviance_moyenne", "pct_deviance_expliquee")]))

  # effets non lineaires estimes (echelle du log)
  nsm <- length(m$smooth)
  if (nsm > 0) sauver(paste0(k, "_effets_non_lineaires.png"), function() {
    par(mfrow = c(ceiling(nsm / 3), min(3, nsm)))
    plot(m, pages = 0, scale = 0, se = TRUE, scheme = 2)
    par(mfrow = c(1, 1))
  }, h = 3.2 * ceiling(nsm / 3))

  # dependances partielles (calculees sur le test, echelle reelle)
  vars <- setdiff(all.vars(m$formula), c(spec$resp, "log_expo", "driv_y_add_of"))
  vars <- vars[vars %in% names(train_df)]
  cont <- vars[vapply(vars, function(v) is.numeric(train_df[[v]]), logical(1))]
  cate <- vars[vapply(vars, function(v) is.factor(train_df[[v]]), logical(1))]
  ylab <- if (spec$type == "freq") "Frequence predite (test)" else "Cout moyen predit (test)"
  glob <- if (spec$type == "freq") sum(te[[spec$resp]]) / sum(te$admi_risk_exposure) else mean(te[[spec$resp]])
  pdp <- function(v, grid, fixe = NULL) sapply(grid, function(g) {
    nd <- set_var(te, v, g)
    for (f in names(fixe)) nd <- set_var(nd, f, fixe[[f]])
    moy_pred(spec, m, nd)
  })
  oui <- factor("oui", levels = levels(train_df$driv_y_add_flg))
  if (length(cont)) sauver(paste0(k, "_dependances_partielles_continues.png"), function() {
    par(mfrow = c(ceiling(length(cont) / 2), min(2, length(cont))))
    for (v in cont) {
      x <- train_df[[v]]
      g <- seq(quantile(x, 0.01), quantile(x, 0.99), length.out = 40)
      y <- if (v == "driv_y_age") pdp(v, g, list(driv_y_add_flg = oui)) else pdp(v, g)
      plot(g, y, type = "l", lwd = 2, xlab = v, ylab = ylab,
           main = if (v == "driv_y_age") "driv_y_age (avec second conducteur)" else v)
      abline(h = glob, lty = 2, col = "grey60")
    }
    par(mfrow = c(1, 1))
  }, h = 3.2 * ceiling(max(length(cont), 2) / 2))
  if (length(cate)) sauver(paste0(k, "_dependances_partielles_categorielles.png"), function() {
    par(mfrow = c(1, length(cate)), mar = c(8, 4, 3, 1))
    for (v in cate) {
      lv <- levels(train_df[[v]])
      y <- sapply(lv, function(l) pdp(v, list(factor(l, levels = lv))[[1]][1]))
      barplot(y, names.arg = lv, las = 2, col = "lightblue", main = v, ylab = ylab)
      abline(h = glob, lty = 2, col = "red")
    }
    par(mfrow = c(1, 1), mar = c(5, 4, 4, 2) + 0.1)
  }, w = 4 * length(cate) + 2, h = 5)

  # observe vs predit : train ET test
  sauver(paste0(k, "_observe_vs_predit.png"), function() {
    par(mfrow = c(1, 2))
    calib_base(spec, m, train_df, "Train : observe (pointilles) vs predit (bleu)")
    calib_base(spec, m, test_df,  "Test : observe (pointilles) vs predit (bleu)")
    par(mfrow = c(1, 1))
  }, w = 11, h = 4.5)
}
write.csv(EVAL_FIG, file.path(OUT_DIR, "evaluation_train_test_tous_modeles.csv"), row.names = FALSE)

# ----------------------------------------------------------------------------
# 6. Modeles finaux sur train + test et prediction des contrats "game"
# ----------------------------------------------------------------------------
# freq_* = nombre de sinistres attendu pour l'exposition du contrat ; sev_* = cout moyen attendu
predict_all <- function(models, data) {
  p <- sapply(names(MODELS), function(k) as.numeric(predict(models[[k]], data, type = "response")))
  if (is.null(dim(p))) p <- t(p)
  data.frame(id = data$id, exposition = data$admi_risk_exposure,
             freq_md = p[, "freq_md"], sev_md = p[, "sev_md"],
             freq_bi = p[, "freq_bi"], sev_bi = p[, "sev_bi"])
}
FIT_ALL <- NULL
if (PREDIRE_GAME && nrow(game) > 0) {
  FIT_ALL <- lapply(setNames(names(MODELS), names(MODELS)), function(k)
    fit_variant(MODELS[[k]], CHOIX[[k]]$nom, CHOIX[[k]]$terms, train_test_df))
  PG <- predict_all(FIT_ALL, game)
  stopifnot(nrow(PG) > 0, !anyNA(PG))
  write.csv(PG, file.path(OUT_DIR, "predictions_game.csv"), row.names = FALSE)
  cat("\n==== Jeu game : predictions ====\n")
  print(summary(PG[, c("freq_md", "sev_md", "freq_bi", "sev_bi")]))
}

# ----------------------------------------------------------------------------
# 7. Graphiques des effets en relativite (modeles estimes sur train)
# ----------------------------------------------------------------------------
# Chaque courbe vaut 1 a la valeur mediane de la variable ;
# relativite(x) = exp(f(x) - f(ref)), IC 95 % calcule avec m$Vp.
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
       ylab = paste0("Relativite (ref. = ", round(ref, 1), ")"), main = titre)
  polygon(c(xs, rev(xs)), c(lo, rev(hi)), col = "#d6e4f3", border = NA)
  lines(xs, y, lwd = 2, col = couleur)
  abline(h = 1, lty = 2, col = "grey50"); abline(v = ref, lty = 3, col = "grey60")
  invisible(data.frame(x = xs, relativite = y, ic_bas = lo, ic_haut = hi))
}
carte_spatiale <- function(m, data, titre = "Effet geographique (relativite)") {
  tt <- predict(m, data, type = "terms")
  z  <- tt[, grep("geo_postcode_lat", colnames(tt))[1]]
  pts <- unique(data.frame(lng = data$geo_postcode_lng, lat = data$geo_postcode_lat, z = z))
  rel <- exp(pts$z - median(z))
  pal <- colorRampPalette(c("#2c7bb6", "#ffffbf", "#d7191c"))(50)
  br  <- seq(log(min(rel)), log(max(rel)), length.out = 51)
  plot(pts$lng, pts$lat, pch = 16, asp = 1.5, xlab = "Longitude", ylab = "Latitude",
       col = pal[cut(log(rel), br, include.lowest = TRUE)], main = titre)
  legend("bottomleft", bty = "n", pch = 16, title = "Relativite",
         legend = sprintf("%.2f", exp(br[c(1, 26, 51)])), col = pal[c(1, 25, 50)])
}
TITRES <- c(driv_m_age = "Age du conducteur principal",
            cont_seniority = "Anciennete du contrat (annees)",
            veh_age = "Age du vehicule (annees)", veh_value = "Valeur du vehicule (EUR)",
            veh_power = "Puissance (kW)", veh_weight = "Poids (kg)",
            driv_y_age = "Age du second conducteur")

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
  m <- FIT[[k]]; d <- model_data(MODELS[[k]], train_df)
  col <- if (grepl("bi", k)) "#a23b3b" else "#1f5f9e"
  if (!inherits(m, "gam") || !length(m$smooth)) next
  if (interactive()) trace_effets(m, d, col, MODELS[[k]]$label)
  haut <- if (length(m$smooth) <= 3) 600 else 1100   # 1 ou 2 rangees de graphiques
  png(file.path(OUT_DIR, paste0(k, "_effets.png")), 1650, haut, res = 140)
  trace_effets(m, d, col, MODELS[[k]]$label); invisible(dev.off())
}

# Verification par backfitting (cours) : frequence MD, age du conducteur
if (inherits(FIT$freq_md, "gam") && "s(driv_m_age)" %in% CHOIX$freq_md$terms) {
  tmp <- train_df; tmp$pred <- fitted(FIT$freq_md)
  mm  <- aggregate(cbind(obs = claim_nb_tpl_md, exp = pred) ~ driv_m_age, tmp, sum)
  corr <- gam(obs ~ s(driv_m_age), offset = log(exp), family = poisson(), data = mm)
  cat("Correction backfitting (devrait etre ~1) : range =",
      round(range(exp(predict(corr))), 3), "\n")
}

saveRDS(list(FIT = FIT, FIT_ALL = FIT_ALL, FINAL = FINAL, CHOIX = CHOIX, EVAL = EVAL),
        file.path(OUT_DIR, "modeles.rds"))
cat("\nTermine. Resultats dans :", normalizePath(OUT_DIR), "\n")