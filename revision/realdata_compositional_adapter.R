#!/usr/bin/env Rscript
# Adapter only: Compositional::mix.diri and returned parameters are unchanged.
args <- commandArgs(trailingOnly=TRUE)
if(length(args)!=5L) stop("Expected INPUT.csv K SEED OUTPUT.json R_LIBRARY")
.libPaths(c(normalizePath(args[5L],mustWork=TRUE),.libPaths()))
if(!requireNamespace("jsonlite",quietly=TRUE)) stop("jsonlite is required")
output <- args[4L]
if(file.exists(output)) stop("Refusing output overwrite")
started <- proc.time()[["elapsed"]]
warnings_seen <- character()
result <- tryCatch(withCallingHandlers({
  if(!requireNamespace("Compositional",quietly=TRUE)) stop("Compositional is not installed")
  if(as.character(utils::packageVersion("Compositional"))!="8.5") stop("Expected frozen Compositional8.5")
  K <- as.integer(args[2L]); seed <- as.integer(args[3L])
  if(is.na(K)||K!=2L||is.na(seed)) stop("Only the declared K2 pilot is supported")
  x <- as.matrix(utils::read.csv(args[1L],header=FALSE,check.names=FALSE))
  storage.mode(x) <- "double"
  if(ncol(x)<2L||ncol(x)>20000L||nrow(x)<3L||nrow(x)>1000L||
     any(!is.finite(x))||any(x<=0)||max(abs(rowSums(x)-1))>1e-10) stop("Invalid positive compositions")
  if((ncol(x)>20L||nrow(x)>300L)&&Sys.getenv("SLURM_JOB_ID")=="") stop("High-dimensional execution requires Slurm")
  set.seed(seed)
  fit <- Compositional::mix.diri(x,g=K,tol=1e-8)
  param <- as.matrix(fit$param)
  if(ncol(param)!=ncol(x)+1L||any(!is.finite(param))) stop("Invalid returned parameters")
  pi <- as.numeric(param[,1L]); alpha <- param[,-1L,drop=FALSE]
  if(any(pi<=0)||abs(sum(pi)-1)>1e-10||any(alpha<=0)) stop("Invalid weights or shapes; no repair performed")
  list(status=if(nrow(param)==K) "returned" else "component_count_changed",requested_K=K,returned_K=nrow(param),
       pi=I(pi),alpha=alpha,native_log_likelihood=as.numeric(fit$loglik),
       native_responsibilities=as.matrix(fit$probs),native_iterations=as.integer(fit$iters),
       native_converged=NULL,convergence="native increment stopping only; no stationarity certificate",
       package="Compositional",package_version=as.character(utils::packageVersion("Compositional")),
       R_version=R.version.string,seed=seed,tolerance=1e-8,
       initialisation="native raw-simplex kmeans,nstart20; no shared-partition API",
       parameter_modification="none; common Python density/score evaluation is separate")
},warning=function(w){warnings_seen<<-c(warnings_seen,conditionMessage(w));invokeRestart("muffleWarning")}),
error=function(e)list(status="error",message=conditionMessage(e)))
result$warnings <- warnings_seen
result$elapsed_seconds <- proc.time()[["elapsed"]]-started
temporary <- tempfile(pattern="compositional-",tmpdir=dirname(output))
jsonlite::write_json(result,temporary,auto_unbox=TRUE,digits=17L,null="null",na="null",matrix="rowmajor",pretty=FALSE)
if(!file.link(temporary,output)) stop("Could not publish exclusive output")
unlink(temporary)
