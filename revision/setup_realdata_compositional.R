#!/usr/bin/env Rscript
# Install unchanged released packages into the new study library only.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 2L) stop("Expected isolated library and original Compositional tarball")
lib <- normalizePath(args[1L], mustWork=TRUE)
tarball <- normalizePath(args[2L], mustWork=TRUE)
.libPaths(c(lib, .libPaths()))
options(repos=c(CRAN="https://cloud.r-project.org"), timeout=600)
Sys.setenv(RGL_USE_NULL="true", MAKEFLAGS="-j1")
scratch <- tempfile("compositional-description-")
dir.create(scratch)
untar(tarball, files="Compositional/DESCRIPTION", exdir=scratch)
description <- read.dcf(file.path(scratch,"Compositional/DESCRIPTION"))
stopifnot(description[1L,"Version"] == "8.5")
imports <- trimws(gsub("\\s*\\([^)]*\\)", "", strsplit(description[1L,"Imports"], ",")[[1L]]))
required <- unique(c(imports, "jsonlite"))
available <- rownames(installed.packages())
missing <- setdiff(required, available)
if (length(missing)) {
    cat("Installing dependencies:", paste(missing, collapse=", "), "\n")
    install.packages(missing, lib=lib, dependencies=NA, Ncpus=1L,
                     INSTALL_opts=c("--no-docs", "--no-html", "--no-multiarch"))
}
absent <- required[!vapply(required, requireNamespace, quietly=TRUE, FUN.VALUE=logical(1L))]
if (length(absent)) stop("Dependencies unavailable after installation: ",paste(absent,collapse=", "))
install.packages(tarball, lib=lib, repos=NULL, type="source",
                 INSTALL_opts=c("--no-docs", "--no-html", "--no-multiarch"))
stopifnot(as.character(packageVersion("Compositional")) == "8.5")
set.seed(271828)
x <- rbind(matrix(rgamma(90,shape=3),30,3),matrix(rgamma(90,shape=6),30,3))
x <- x/rowSums(x)
model <- Compositional::mix.diri(x,g=2,tol=1e-8)
stopifnot(all(is.finite(model$param)), all(model$param>0),is.finite(model$loglik))
writeLines(capture.output(sessionInfo()),file.path(dirname(lib),"R-session.txt"))
write.csv(installed.packages()[,c("Package","Version","LibPath")],
          file.path(dirname(lib),"R-packages.csv"),row.names=FALSE)
receipt <- list(package="Compositional",version=as.character(packageVersion("Compositional")),
                R=R.version.string,library_paths=.libPaths(),
                synthetic_smoke=list(N=60L,p=3L,K=2L,loglik=model$loglik),
                source_tarball=tarball,algorithm_modified=FALSE)
output <- file.path(dirname(lib),"R-ready.json")
if (file.exists(output)) stop("Refusing to overwrite readiness receipt")
jsonlite::write_json(receipt,output,auto_unbox=TRUE,pretty=TRUE,digits=17L)
cat("Compositional 8.5 setup and small synthetic smoke passed.\n")
