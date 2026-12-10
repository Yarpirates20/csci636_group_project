# Visualize the Python experiment outputs using base R only.
# Only the TEST PERIOD is plotted: 1 January 2026 to 23 May 2026.
# Run from the project root after `python run_experiments.py --final` has generated reports:
#   Rscript visualize_results.R          (defaults to the final run)
#   Rscript visualize_results.R final

args <- commandArgs(trailingOnly = TRUE)
tag <- if (length(args) >= 1) tolower(args[1]) else "final"
if (!tag %in% c("dev", "final")) {
  stop("Choose 'dev' or 'final': Rscript visualize_results.R final")
}

# Test period shown in every graph.
test_start <- as.Date("2026-01-01")
test_end   <- as.Date("2026-05-23")
period_label <- paste(format(test_start, "%d %b %Y"), "-", format(test_end, "%d %b %Y"))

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

# Keep only the test period.
daily <- daily[daily$date >= test_start & daily$date <= test_end, , drop = FALSE]
daily <- daily[order(daily$date), , drop = FALSE]
if (nrow(daily) == 0) {
  stop("No daily returns between ", test_start, " and ", test_end, " in ", returns_file,
       " (the test period is produced by 'python run_experiments.py --final').")
}

# Model columns (baseline/enhanced) plus the single Buy & Hold series.
ds_cols <- grep("^(baseline|enhanced)_", names(daily), value = TRUE)
ds_cols <- setdiff(ds_cols, c("baseline_Persistence", "enhanced_Persistence"))  # legacy columns
if (length(ds_cols) == 0) stop("No model return columns found in ", returns_file)
pred_cols <- c(ds_cols, intersect("BuyHold", names(daily)))

# Exclude the standalone benchmark rows (Buy & Hold; dataset "-") from model comparisons.
model_results <- subset(results, dataset %in% c("baseline", "enhanced") & model != "BuyHold")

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

# Helper: cumulative wealth from daily returns.
# Missing returns are treated as 0% for that date (no recorded position/return).
wealth_from_returns <- function(return_matrix) {
  w <- apply(return_matrix, 2, function(x) cumprod(1 + ifelse(is.na(x), 0, x)))
  matrix(w, nrow = nrow(return_matrix), dimnames = list(NULL, colnames(return_matrix)))
}

# Helper: date axis spanning the test period, one tick per month.
date_axis <- function() {
  ticks <- seq(test_start, test_end, by = "month")
  axis.Date(1, at = c(ticks, test_end), format = "%d %b")
}

ret <- as.matrix(daily[, pred_cols, drop = FALSE])
storage.mode(ret) <- "numeric"
wealth <- wealth_from_returns(ret)
dd <- wealth / apply(wealth, 2, cummax) - 1

# Consistent colours: one colour per model, solid = baseline, dashed = enhanced.
# Buy & Hold is a single thick black line.
model_names <- sub("^(baseline|enhanced)_", "", pred_cols)
ds_models <- setdiff(unique(model_names), "BuyHold")
pal <- c("firebrick3", "darkgreen", "royalblue3", "purple3", "gray50", "brown")
cols <- ifelse(pred_cols == "BuyHold", "black", pal[match(model_names, ds_models)])
ltys <- ifelse(grepl("^enhanced_", pred_cols), 2, 1)
lwds <- ifelse(pred_cols == "BuyHold", 3, 2)
nice_names <- ifelse(pred_cols == "BuyHold", "Buy & Hold", gsub("_", " ", pred_cols))

pdf_file <- file.path(report_dir, paste0("visualizations_", tag, ".pdf"))
pdf(pdf_file, width = 11, height = 8.5)

# -----------------------------------------------------------------------------
# 1. Growth of $1 over the test period: model strategies vs Buy & Hold.
# -----------------------------------------------------------------------------
par(mfrow = c(1, 1), mar = c(5, 5, 3, 2))
matplot(daily$date, wealth, type = "l", lty = ltys, lwd = lwds, col = cols,
        xlim = c(test_start, test_end), xaxt = "n", xlab = "Date", ylab = "Growth of $1",
        main = paste0("Test period (", period_label, "): growth of $1"))
date_axis()
abline(h = 1, lty = 3, col = "gray40")
legend("topleft", legend = nice_names, col = cols, lty = ltys,
       lwd = lwds, bty = "n", cex = 0.7, ncol = 2)

# -----------------------------------------------------------------------------
# 2. Drawdown over the test period.
# -----------------------------------------------------------------------------
matplot(daily$date, dd, type = "l", lty = ltys, lwd = lwds, col = cols,
        xlim = c(test_start, test_end), xaxt = "n", xlab = "Date", ylab = "Drawdown",
        main = paste0("Test period (", period_label, "): drawdown"))
date_axis()
abline(h = 0, lty = 3, col = "gray40")
legend("bottomleft", legend = nice_names, col = cols, lty = ltys,
       lwd = lwds, bty = "n", cex = 0.7, ncol = 2)

# -----------------------------------------------------------------------------
# 3. Summary bars computed from the test-period daily returns: total return,
# annualised Sharpe ratio (252 days, rf = 0), max drawdown and the share of
# months each model beat Buy & Hold (May is a partial month, up to 23 May).
# -----------------------------------------------------------------------------
total_ret <- wealth[nrow(wealth), ] - 1
sharpe <- apply(ret, 2, function(x) {
  x <- x[!is.na(x)]
  if (length(x) < 2 || sd(x) == 0) NA_real_ else mean(x) / sd(x) * sqrt(252)
})
max_dd <- apply(dd, 2, min)

month_key <- format(daily$date, "%Y-%m")
monthly_ret <- apply(ret, 2, function(x) {
  tapply(ifelse(is.na(x), 0, x), month_key, function(r) prod(1 + r) - 1)
})
monthly_ret <- matrix(monthly_ret, ncol = length(pred_cols), dimnames = list(NULL, pred_cols))
months_beat <- if ("BuyHold" %in% pred_cols) {
  colMeans(monthly_ret > monthly_ret[, "BuyHold"]) * 100
} else {
  setNames(rep(NA_real_, length(pred_cols)), pred_cols)
}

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

par(mfrow = c(2, 2), mar = c(8, 4, 3, 1))
grouped_bars(as_grid(total_ret * 100), bh_of(total_ret * 100), main = "Total return, test period (%)")
grouped_bars(as_grid(sharpe), bh_of(sharpe), main = "Sharpe ratio, test period (annualised)")
grouped_bars(as_grid(max_dd * 100), bh_of(max_dd * 100), main = "Max drawdown, test period (%)",
             legend_pos = "bottomleft")
if ("BuyHold" %in% pred_cols) {
  grouped_bars(as_grid(months_beat), main = "Months beating Buy & Hold, test period (%)",
               ylim = c(0, 100))
  abline(h = 50, lty = 3, col = "gray40")
}

# -----------------------------------------------------------------------------
# 4. Classification metrics (accuracy, F1, AUC) from the results CSV.
# These are computed by run_experiments.py on its evaluation set; for the final
# run that set should be the 1 Jan - 23 May 2026 test period.
# -----------------------------------------------------------------------------
metric_names <- c("acc", "f1", "auc")
metric_titles <- c("Accuracy", "F1 score", "AUC")
if (nrow(model_results) > 0) {
  par(mfrow = c(1, 3), mar = c(8, 4, 3, 1))
  for (i in seq_along(metric_names)) {
    metric <- metric_names[i]
    if (!metric %in% names(model_results)) next
    tab <- as.matrix(xtabs(model_results[[metric]] ~ model + dataset, data = model_results))
    grouped_bars(t(tab), main = paste(metric_titles[i], "(test period)"),
                 ylab = metric_titles[i], ylim = c(0, 1))
    abline(h = 0.5, lty = 3, col = "gray40")
  }
}

# -----------------------------------------------------------------------------
# 5. Random Forest SHAP importance on the evaluation set (from run_experiments.py).
# -----------------------------------------------------------------------------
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
  for (kind in names(shap_list)) {
    d <- head(shap_list[[kind]], top_n)
    d <- d[nrow(d):1, ]  # largest feature ends up on top
    par(mfrow = c(1, 1), mar = c(5, 12, 3, 2))
    barplot(d$value, names.arg = d$feature, horiz = TRUE, las = 1, cex.names = 0.8,
            col = if (kind == "baseline") "gray55" else "steelblue3",
            xlab = "Mean |SHAP value|",
            main = paste0("Test period Random Forest SHAP importance, ", kind, " features"))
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
              main = "Test period SHAP importance: baseline vs enhanced (shared features)")
      legend("bottomright", legend = c("baseline", "enhanced"),
             fill = c("gray55", "steelblue3"), bty = "n", cex = 0.8)
    }
  }
}
par(mfrow = c(1, 1))

invisible(dev.off())
cat("Test period:", format(test_start), "to", format(test_end),
    "(", nrow(daily), "trading days )\n")
cat("Visualizations saved to:", pdf_file, "\n")
