#!/usr/bin/env Rscript
# Unmodified Compositional estimator, with explicit output/likelihood checks.
# Usage: Rscript compositional_adapter.R INPUT.csv K SEED OUTPUT.json [R_LIBRARY]
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L || length(args) > 5L) stop("Expected INPUT.csv K SEED OUTPUT.json [R_LIBRARY]")
if (length(args) == 5L) .libPaths(c(normalizePath(args[5L], mustWork = TRUE), .libPaths()))
if (!requireNamespace("jsonlite", quietly = TRUE)) stop("jsonlite is required")
output <- args[4L]
if (file.exists(output)) stop("Refusing to overwrite adapter output")
started <- proc.time()[["elapsed"]]
warnings_seen <- character()
result <- tryCatch(withCallingHandlers({
  if (!requireNamespace("Compositional", quietly = TRUE)) stop("Compositional is not installed")
  K <- as.integer(args[2L]); seed <- as.integer(args[3L])
  if (is.na(K) || K < 1L || K > 6L || is.na(seed)) stop("Invalid K or seed")
  x <- as.matrix(utils::read.csv(args[1L], header = FALSE, check.names = FALSE))
  storage.mode(x) <- "double"
  if (ncol(x) < 2L || ncol(x) > 5L || nrow(x) < K + 1L ||
      any(!is.finite(x)) || any(x <= 0) || max(abs(rowSums(x) - 1)) > 1e-10)
    stop("Expected strictly positive compositions with 2<=p<=5")
  set.seed(seed)
  fit <- Compositional::mix.diri(x, g = K, tol = 1e-8)
  param <- as.matrix(fit$param)
  actual_K <- nrow(param)
  if (ncol(param) != ncol(x) + 1L || any(!is.finite(param))) stop("Invalid returned parameter shape/values")
  pi <- as.numeric(param[, 1L]); alpha <- param[, -1L, drop = FALSE]
  if (any(pi <= 0) || abs(sum(pi) - 1) > 1e-8 || any(alpha <= 0)) stop("Invalid returned weights or alpha")
  # The package's returned pi is updated from the final responsibilities, so its
  # stored likelihood can refer to the preceding weights. Reevaluate at exactly
  # the returned parameters without polishing or modifying those parameters.
  lp <- log(x) %*% t(alpha - 1)
  lp <- sweep(lp, 2L, lgamma(rowSums(alpha)) - rowSums(lgamma(alpha)) + log(pi), "+")
  mx <- apply(lp, 1L, max)
  normalizer <- mx + log(rowSums(exp(lp - mx)))
  posterior <- exp(lp - normalizer)
  common_ll <- sum(normalizer)
  native_ll <- as.numeric(fit$loglik)
  native_probs <- as.matrix(fit$probs)
  if (!is.finite(common_ll) || length(native_ll) != 1L || !is.finite(native_ll)) stop("Nonfinite likelihood")
  list(status = if (actual_K == K) "returned" else "component_count_changed",
       requested_K = K, returned_K = actual_K,
       pi = I(pi), alpha = alpha, log_likelihood = common_ll,
       native_log_likelihood = native_ll,
       native_likelihood_discrepancy = native_ll - common_ll,
       responsibilities = posterior,
       native_posterior_max_discrepancy = if (identical(dim(native_probs),dim(posterior))) max(abs(native_probs-posterior)) else NA_real_,
       native_iterations = as.integer(fit$iters),
       convergence = "native_increment_stopping_only; no stationarity flag supplied",
       package = "Compositional", package_version = as.character(utils::packageVersion("Compositional")),
       R_version = R.version.string, seed = seed, tolerance = 1e-8,
       initialisation = "native raw-simplex kmeans, nstart=20; no API for shared partitions",
       parameter_modification = "none; likelihood and posterior reevaluated at returned parameters")
}, warning = function(w) {warnings_seen <<- c(warnings_seen, conditionMessage(w)); invokeRestart("muffleWarning")}),
error = function(e) list(status = "error", message = conditionMessage(e)))
result$warnings <- warnings_seen
result$elapsed_seconds <- proc.time()[["elapsed"]] - started
temporary <- tempfile(pattern = "compositional-", tmpdir = dirname(output))
jsonlite::write_json(result, temporary, auto_unbox = TRUE, digits = 17L, null = "null", na = "null", matrix = "rowmajor", pretty = FALSE)
if (!file.link(temporary, output)) stop("Could not publish exclusive adapter output")
unlink(temporary)
