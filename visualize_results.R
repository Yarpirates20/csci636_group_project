# Visualize the Python experiment outputs using base R only.
# Run from the project root after run_experiments.py has generated reports:
#   Rscript visualize_results.R dev
#   Rscript visualize_results.R final

args <- commandArgs(trailingOnly = TRUE)
tag <- if (length(args) >= 1) tolower(args[1]) else "dev"
if (!tag %in% c("dev", "final")) {
  stop("Choose 'dev' or 'final': Rscript visualize_results.R dev")
}

report_dir <- "reports"
results_file <- file.path(report_dir, paste0("results_", tag, ".csv"))
returns_file <- file.path(report_dir, paste0("daily_returns_", tag, ".csv"))

if (!file.exists(results_file)) stop("Cannot find: ", results_file)
if (!file.exists(returns_file)) stop("Cannot find: ", returns_file)

results <- read.csv(results_file, stringsAsFactors = FALSE, check.names = FALSE)
daily <- read.csv(returns_file, stringsAsFactors = FALSE, check.names = FALSE)

# The first column in the daily-returns CSV is the date index written by pandas.
names(daily)[1] <- "date"
daily$date <- as.Date(daily$date)
if (anyNA(daily$date)) stop("Could not parse dates in ", returns_file)

# Convert daily return columns to numeric, preserving missing values.
for (nm in setdiff(names(daily), "date")) {
  daily[[nm]] <- as.numeric(daily[[nm]])
}

# Exclude the standalone benchmark rows (Buy & Hold; dataset "-") from
# the per-dataset model comparisons.
model_results <- subset(results, dataset %in% c("baseline", "enhanced") & model != "BuyHold")
if (nrow(model_results) == 0) stop("No model comparison rows found in ", results_file)

# Helper: grouped bars (baseline vs enhanced per model). `ref` is an optional single number,
# the Buy & Hold value, drawn as a dotted reference line across all models instead of a bar.
grouped_bars <- function(mat, ref = NA_real_, main, ylab = "", ylim = NULL,
                         legend_pos = "topleft") {
  has_ref <- length(ref) == 1 && !is.na(ref)
  # Plain numeric matrix: a table/data.frame here would turn the values into text.
  mat <- matrix(as.numeric(mat), nrow = nrow(mat), dimnames = dimnames(mat))
  if (is.null(ylim)) {
    ylim <- range(c(0, mat, if (has_ref) ref), na.rm = TRUE)
    ylim <- ylim + c(-1, 1) * 0.08 * diff(ylim)
    if (min(mat, ref, na.rm = TRUE) >= 0) ylim[1] <- 0
  }
  barplot(mat, beside = TRUE, col = c("gray55", "steelblue3"), ylim = ylim,
          main = main, ylab = ylab, las = 2, cex.names = 0.8, cex.main = 0.95)
  abline(h = 0, col = "gray40")
  leg <- c("baseline", "enhanced"); fills <- c("gray55", "steelblue3")
  ltys <- c(NA, NA); lwds <- c(NA, NA)
  if (has_ref) {
    abline(h = ref, lty = 3, lwd = 2.5, col = "black")  # Buy & Hold reference
    leg <- c(leg, "Buy & Hold"); fills <- c(fills, NA); ltys <- c(ltys, 3); lwds <- c(lwds, 2.5)
  }
  legend(legend_pos, legend = leg, fill = fills, border = ifelse(is.na(fills), NA, "black"),
         lty = ltys, lwd = lwds, bty = "n", cex = 0.75)
}

pdf_file <- file.path(report_dir, paste0("visualizations_", tag, ".pdf"))
pdf(pdf_file, width = 11, height = 8.5)

# -----------------------------------------------------------------------------
# 1. Compare classification metrics: accuracy, F1, and AUC.
# Bars are grouped by model; baseline and enhanced datasets are compared.
# -----------------------------------------------------------------------------
metric_names <- c("acc", "f1", "auc")
metric_titles <- c("Accuracy", "F1 score", "AUC")
old_par <- par(no.readonly = TRUE)
par(mfrow = c(1, 3), mar = c(8, 4, 3, 1))

for (i in seq_along(metric_names)) {
  metric <- metric_names[i]
  if (!metric %in% names(model_results)) next

  tab <- as.matrix(xtabs(model_results[[metric]] ~ model + dataset, data = model_results))
  grouped_bars(t(tab), main = metric_titles[i], ylab = metric_titles[i], ylim = c(0, 1))
  abline(h = 0.5, lty = 3, col = "gray40")
}
par(old_par)

# Helper: calculate cumulative wealth from daily returns.
# Missing returns are treated as 0% for that date (no recorded position/return).
wealth_from_returns <- function(return_matrix) {
  apply(return_matrix, 2, function(x) cumprod(1 + ifelse(is.na(x), 0, x)))
}

# Helper: plot cumulative wealth for a dataset and Buy & Hold.
plot_equity <- function(dataset_prefix, title_text) {
  model_cols <- grep(paste0("^", dataset_prefix, "_"), names(daily), value = TRUE)
  cols <- c(model_cols, intersect("BuyHold", names(daily)))
  if (length(cols) == 0) return(invisible(NULL))

  ret_mat <- as.matrix(daily[, cols, drop = FALSE])
  storage.mode(ret_mat) <- "numeric"
  wealth <- wealth_from_returns(ret_mat)
  matplot(daily$date, wealth, type = "l", lty = 1, lwd = 2,
          xaxt = "n", xlab = "Date", ylab = "Growth of $1",
          main = title_text)
  axis.Date(1, at = pretty(daily$date), format = "%Y-%m")
  abline(h = 1, lty = 3, col = "gray40")
  legend("topleft", legend = colnames(wealth),
         col = seq_len(ncol(wealth)), lty = 1, lwd = 2,
         bty = "n", cex = 0.75)
}

# -----------------------------------------------------------------------------
# 2. Cumulative return / growth-of-$1 comparisons.
# Buy & Hold is the benchmark column produced by the Python script.
# -----------------------------------------------------------------------------
par(mfrow = c(1, 1), mar = c(5, 5, 3, 2))
plot_equity("baseline", "Baseline features: model strategies vs Buy & Hold")
plot_equity("enhanced", "Enhanced features: model strategies vs Buy & Hold")

# -----------------------------------------------------------------------------
# 3. Drawdown comparisons, calculated from the same daily return series.
# -----------------------------------------------------------------------------
plot_drawdown <- function(dataset_prefix, title_text) {
  model_cols <- grep(paste0("^", dataset_prefix, "_"), names(daily), value = TRUE)
  cols <- c(model_cols, intersect("BuyHold", names(daily)))
  if (length(cols) == 0) return(invisible(NULL))

  ret_mat <- as.matrix(daily[, cols, drop = FALSE])
  storage.mode(ret_mat) <- "numeric"
  wealth <- wealth_from_returns(ret_mat)
  running_peak <- apply(wealth, 2, cummax)
  drawdown <- wealth / running_peak - 1
  matplot(daily$date, drawdown, type = "l", lty = 1, lwd = 2,
          xaxt = "n", xlab = "Date", ylab = "Drawdown",
          main = title_text)
  axis.Date(1, at = pretty(daily$date), format = "%Y-%m")
  abline(h = 0, lty = 3, col = "gray40")
  legend("bottomleft", legend = colnames(drawdown),
         col = seq_len(ncol(drawdown)), lty = 1, lwd = 2,
         bty = "n", cex = 0.75)
}

plot_drawdown("baseline", "Baseline features: drawdown comparison")
plot_drawdown("enhanced", "Enhanced features: drawdown comparison")

# -----------------------------------------------------------------------------
# 3b. Summary charts per model: total return, max drawdown and the share of months
# each model beat Buy & Hold. Buy & Hold is a dotted reference line across all models.
# Covers the evaluation set of this run (2025 for dev, 2026 for final).
# -----------------------------------------------------------------------------
eval_label <- if (tag == "final") "2026" else "2025"
bh_row <- head(subset(results, model == "BuyHold"), 1)
pct <- function(v) if (all(v <= 1, na.rm = TRUE)) v * 100 else v  # months_beating_BH may be a share

summary_metrics <- list(
  list(col = "total_return",       title = "Total return (%)",                 scale = function(v) v * 100, bh = TRUE),
  list(col = "max_drawdown",       title = "Max drawdown (%)",                 scale = function(v) v * 100, bh = TRUE),
  list(col = "months_beating_BH",  title = "Months beating Buy & Hold (%)",    scale = pct,                 bh = FALSE)
)
summary_metrics <- Filter(function(m) m$col %in% names(model_results), summary_metrics)

# 3b-i. One chart per summary metric, all models side by side.
if (length(summary_metrics) > 0) {
  par(mfrow = c(1, length(summary_metrics)), mar = c(8, 4, 3, 1))
  for (m in summary_metrics) {
    tab <- as.matrix(xtabs(model_results[[m$col]] ~ model + dataset, data = model_results))
    mat <- t(tab); mat[] <- m$scale(mat)
    ref <- NA_real_
    if (m$bh && nrow(bh_row) == 1 && m$col %in% names(bh_row))
      ref <- m$scale(as.numeric(bh_row[[m$col]]))
    grouped_bars(mat, ref, main = paste0(m$title, ", ", eval_label),
                 legend_pos = if (m$col == "max_drawdown") "bottomleft" else "topleft")
    if (m$col == "months_beating_BH") abline(h = 50, lty = 3, col = "gray40")
  }
  par(mfrow = c(1, 1))
}

# 3b-ii. Scorecard per model: baseline vs enhanced on all summary metrics (one panel per model).
score_models <- intersect(c("LogReg", "RandForest", "LSTM", "Ensemble"), model_results$model)
if (length(summary_metrics) > 0 && length(score_models) > 0) {
  par(mfrow = c(2, 2), mar = c(7, 4, 3, 1))
  for (mod in score_models) {
    mat <- sapply(summary_metrics, function(m) {
      sapply(c("baseline", "enhanced"), function(k) {
        v <- model_results[[m$col]][model_results$model == mod & model_results$dataset == k]
        if (length(v) == 0) NA_real_ else m$scale(as.numeric(v[1]))
      })
    })
    colnames(mat) <- sapply(summary_metrics, function(m) sub(" \\(%\\)$", "", m$title))
    rng <- range(c(0, mat), na.rm = TRUE)
    if (all(is.finite(rng))) rng <- rng + c(-1, 1) * 0.1 * diff(rng)
    mids <- barplot(mat, beside = TRUE, col = c("gray55", "steelblue3"), ylim = rng,
                    main = paste0(mod, " (", eval_label, ", % scale)"), las = 2, cex.names = 0.75)
    abline(h = 0, col = "gray40")
    # Buy & Hold reference: dotted line across the return and drawdown groups.
    if (nrow(bh_row) == 1) {
      for (j in seq_along(summary_metrics)) {
        if (summary_metrics[[j]]$bh) {
          v <- summary_metrics[[j]]$scale(as.numeric(bh_row[[summary_metrics[[j]]$col]]))
          segments(min(mids[, j]) - 0.5, v, max(mids[, j]) + 0.5, v, lty = 3, lwd = 2.5, col = "black")
        }
      }
    }
    legend("topleft", legend = c("baseline", "enhanced", "Buy & Hold"),
           fill = c("gray55", "steelblue3", NA), border = c("black", "black", NA),
           lty = c(NA, NA, 3), lwd = c(NA, NA, 2.5), bty = "n", cex = 0.7)
  }
  par(mfrow = c(1, 1))
}

# -----------------------------------------------------------------------------
# 4. Optional Random Forest SHAP importance plots, if those CSVs exist.
# -----------------------------------------------------------------------------
for (kind in c("baseline", "enhanced")) {
  shap_file <- file.path(report_dir,
                         paste0("shap_importance_", kind, "_", tag, ".csv"))
  if (!file.exists(shap_file)) {
    message("SHAP file not found: ", shap_file,
            " (check the run_experiments.py output for 'SHAP skipped')")
  }
  if (file.exists(shap_file)) {
    shap <- read.csv(shap_file, stringsAsFactors = FALSE, check.names = FALSE)
    # pandas Series.to_csv writes the feature name in the first column.
    if (ncol(shap) >= 2) {
      names(shap)[1:2] <- c("feature", "mean_abs_shap")
      shap <- shap[order(shap$mean_abs_shap, decreasing = TRUE), ]
      shap <- head(shap, 15)
      par(mar = c(5, 11, 3, 2))
      barplot(rev(shap$mean_abs_shap), names.arg = rev(shap$feature),
              horiz = TRUE, las = 1, cex.names = 0.8,
              xlab = "Mean absolute SHAP value",
              main = paste(kind, "Random Forest: top 15 features"))
    }
  }
}

# -----------------------------------------------------------------------------
# 5. EXTRA: predicted-model performance on 2026 data only.
# Shows the model strategies (LogReg, RandForest, LSTM, Ensemble) for the baseline and
# enhanced datasets against Buy & Hold.
# Needs 2026 rows, so it is produced by the "final" run (the dev run covers 2025).
# -----------------------------------------------------------------------------
d26 <- daily[format(daily$date, "%Y") == "2026", , drop = FALSE]
ds_cols <- grep("^(baseline|enhanced)_", names(d26), value = TRUE)
ds_cols <- setdiff(ds_cols, c("baseline_Persistence", "enhanced_Persistence"))  # legacy columns
# Buy & Hold is a single series (not split by dataset).
pred_cols <- c(ds_cols, intersect("BuyHold", names(d26)))

if (nrow(d26) == 0 || length(ds_cols) == 0) {
  message("No 2026 model data found (run 'python run_experiments.py --final' and ",
          "'Rscript visualize_results.R final'); skipping 2026 model-only graphs.")
} else {
  ret26 <- as.matrix(d26[, pred_cols, drop = FALSE])
  storage.mode(ret26) <- "numeric"
  wealth26 <- wealth_from_returns(ret26)
  dd26 <- wealth26 / apply(wealth26, 2, cummax) - 1

  # Consistent colours across graphs: one colour per model, solid = baseline, dashed = enhanced.
  # Buy & Hold is a single thick black line.
  model_names <- sub("^(baseline|enhanced)_", "", pred_cols)
  ds_models <- setdiff(unique(model_names), "BuyHold")
  pal <- c("firebrick3", "darkgreen", "royalblue3", "purple3", "gray50", "brown")
  col26 <- ifelse(pred_cols == "BuyHold", "black", pal[match(model_names, ds_models)])
  lty26 <- ifelse(grepl("^enhanced_", pred_cols), 2, 1)
  lwd26 <- ifelse(pred_cols == "BuyHold", 3, 2)
  nice_names <- ifelse(pred_cols == "BuyHold", "Buy & Hold", gsub("_", " ", pred_cols))

  # 5a. Growth of $1, 2026: model strategies vs Buy & Hold.
  par(mfrow = c(1, 1), mar = c(5, 5, 3, 2))
  matplot(d26$date, wealth26, type = "l", lty = lty26, lwd = lwd26, col = col26,
          xaxt = "n", xlab = "Date", ylab = "Growth of $1",
          main = "2026 model strategies vs Buy & Hold: growth of $1")
  axis.Date(1, at = pretty(d26$date), format = "%Y-%m")
  abline(h = 1, lty = 3, col = "gray40")
  legend("topleft", legend = nice_names, col = col26, lty = lty26,
         lwd = lwd26, bty = "n", cex = 0.7, ncol = 2)

  # 5b. Drawdown, 2026: model strategies vs Buy & Hold.
  matplot(d26$date, dd26, type = "l", lty = lty26, lwd = lwd26, col = col26,
          xaxt = "n", xlab = "Date", ylab = "Drawdown",
          main = "2026 model strategies vs Buy & Hold: drawdown")
  axis.Date(1, at = pretty(d26$date), format = "%Y-%m")
  abline(h = 0, lty = 3, col = "gray40")
  legend("bottomleft", legend = nice_names, col = col26, lty = lty26,
         lwd = lwd26, bty = "n", cex = 0.7, ncol = 2)

  # 5c. Summary bars computed from the 2026 daily returns:
  # total return, annualised Sharpe ratio (252 days, rf = 0) and max drawdown.
  total_ret <- wealth26[nrow(wealth26), ] - 1
  sharpe <- apply(ret26, 2, function(x) {
    x <- x[!is.na(x)]
    if (length(x) < 2 || sd(x) == 0) NA_real_ else mean(x) / sd(x) * sqrt(252)
  })
  max_dd <- apply(dd26, 2, min)

  as_grid <- function(v) {
    is_ds <- pred_cols %in% ds_cols
    kind <- ifelse(grepl("^baseline_", pred_cols), "baseline", "enhanced")
    m <- matrix(NA_real_, nrow = 2, ncol = length(ds_models),
                dimnames = list(c("baseline", "enhanced"), ds_models))
    for (i in which(is_ds)) m[kind[i], model_names[i]] <- v[i]
    m
  }
  # Buy & Hold value (or NA) drawn as a dotted reference line instead of a bar.
  bh_of <- function(v) if ("BuyHold" %in% pred_cols) unname(v[["BuyHold"]]) else NA_real_

  par(mfrow = c(1, 3), mar = c(8, 4, 3, 1))
  grouped_bars(as_grid(total_ret * 100), bh_of(total_ret * 100), main = "Total return 2026 (%)")
  grouped_bars(as_grid(sharpe), bh_of(sharpe), main = "Sharpe ratio 2026 (annualised)")
  grouped_bars(as_grid(max_dd * 100), bh_of(max_dd * 100), main = "Max drawdown 2026 (%)",
               legend_pos = "bottomleft")

  # 5d. 2026 classification metrics from the results CSV .
  par(mfrow = c(1, 3), mar = c(8, 4, 3, 1))
  for (i in seq_along(metric_names)) {
    metric <- metric_names[i]
    if (!metric %in% names(model_results)) next
    tab <- as.matrix(xtabs(model_results[[metric]] ~ model + dataset, data = model_results))
      grouped_bars(t(tab), main = paste(metric_titles[i], "(2026)"),
                 ylab = metric_titles[i], ylim = c(0, 1))
    abline(h = 0.5, lty = 3, col = "gray40")
  }

  # 5e. SHAP feature importance on the 2026 evaluation set (Random Forest).
  # Reads the CSVs written by run_experiments.py (mean |SHAP| per feature).
  read_shap <- function(kind) {
    f <- file.path(report_dir, paste0("shap_importance_", kind, "_", tag, ".csv"))
    if (!file.exists(f)) {
      message("SHAP file not found, skipping: ", f)
      return(NULL)
    }
    d <- read.csv(f, stringsAsFactors = FALSE, check.names = FALSE)
    d <- data.frame(feature = d[[1]], value = as.numeric(d[[2]]), stringsAsFactors = FALSE)
    d[order(-d$value), ]
  }
  shap_list <- list(baseline = read_shap("baseline"), enhanced = read_shap("enhanced"))
  shap_list <- shap_list[!vapply(shap_list, is.null, logical(1))]

  if (length(shap_list) > 0) {
    top_n <- 15
    # Top features per dataset, labelled as 2026 results.
    for (kind in names(shap_list)) {
      d <- head(shap_list[[kind]], top_n)
      d <- d[nrow(d):1, ]  # largest feature ends up on top
      par(mfrow = c(1, 1), mar = c(5, 12, 3, 2))
      barplot(d$value, names.arg = d$feature, horiz = TRUE, las = 1, cex.names = 0.8,
              col = if (kind == "baseline") "gray55" else "steelblue3",
              xlab = "Mean |SHAP value|",
              main = paste0("2026 Random Forest SHAP importance, ", kind, " features"))
      cat("\nTop 10 SHAP features, 2026,", kind, "dataset:\n")
      print(head(shap_list[[kind]], 10), row.names = FALSE)
    }

    # Baseline vs enhanced side by side, for features present in both datasets.
    if (length(shap_list) == 2) {
      both <- merge(shap_list$baseline, shap_list$enhanced, by = "feature",
                    suffixes = c("_baseline", "_enhanced"))
      if (nrow(both) > 0) {
        both$total <- both$value_baseline + both$value_enhanced
        both <- head(both[order(-both$total), ], top_n)
        both <- both[nrow(both):1, ]
        m <- rbind(both$value_enhanced, both$value_baseline)
        par(mfrow = c(1, 1), mar = c(5, 12, 3, 2))
        barplot(m, beside = TRUE, horiz = TRUE, names.arg = both$feature, las = 1,
                cex.names = 0.8, col = c("steelblue3", "gray55"),
                xlab = "Mean |SHAP value|",
                main = "2026 SHAP importance: baseline vs enhanced (shared features)")
        legend("bottomright", legend = c("baseline", "enhanced"),
               fill = c("gray55", "steelblue3"), bty = "n", cex = 0.8)
      }
    }
  }
  par(mfrow = c(1, 1))
}

invisible(dev.off())
cat("Visualizations saved to:", pdf_file, "\n")
cat("Buy & Hold is shown as a single series / dotted reference line.\n")
