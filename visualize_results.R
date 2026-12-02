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

# Exclude the standalone Buy & Hold row from classification comparisons.
model_results <- subset(results, dataset %in% c("baseline", "enhanced") & model != "BuyHold")
if (nrow(model_results) == 0) stop("No model comparison rows found in ", results_file)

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

  tab <- xtabs(model_results[[metric]] ~ model + dataset, data = model_results)
  tab <- as.matrix(tab)
  barplot(t(tab), beside = TRUE, ylim = c(0, 1),
          col = c("gray55", "steelblue3"),
          main = metric_titles[i], ylab = metric_titles[i],
          xlab = "Model", las = 2, cex.names = 0.8)
  legend("topleft", legend = rownames(t(tab)),
         fill = c("gray55", "steelblue3"), bty = "n", cex = 0.8)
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
  cols <- c(model_cols, if ("BuyHold" %in% names(daily)) "BuyHold")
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
  cols <- c(model_cols, if ("BuyHold" %in% names(daily)) "BuyHold")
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
# 4. Optional Random Forest SHAP importance plots, if those CSVs exist.
# -----------------------------------------------------------------------------
for (kind in c("baseline", "enhanced")) {
  shap_file <- file.path(report_dir,
                         paste0("shap_importance_", kind, "_", tag, ".csv"))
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

invisible(dev.off())
cat("Visualizations saved to:", pdf_file, "\n")
cat("Persistence is shown as its own model in the classification and return comparisons.\n")
