# Run in an R kernel. Install the official CRAN package if needed.
if (!requireNamespace("MultiKink", quietly = TRUE)) {
  install.packages("MultiKink", repos = "https://cloud.r-project.org")
}
library(MultiKink)
library(quantreg)
stopifnot(as.character(packageVersion("MultiKink")) == "0.2.0")
print(sessionInfo())


# Set the working directory to the extracted project folder if necessary.
args_full <- commandArgs(trailingOnly=FALSE)
file_arg <- grep("^--file=", args_full, value=TRUE)
HERE <- if(length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
if(!file.exists(file.path(HERE, "simulation.py"))) stop("Run this script from experiment 01 or via Rscript path/to/official_mk.R")
DATA_DIR <- file.path(HERE, "results", "rerun_r", "input")
OUT_DIR <- file.path(HERE, "results", "rerun_r")
dir.create(OUT_DIR, recursive=TRUE, showWarnings=FALSE)
PYTHON <- Sys.getenv("PYTHON", "python3")
if(system2(PYTHON, c(shQuote(file.path(HERE,"simulation.py")), "--export-r", shQuote(DATA_DIR))) != 0L) stop("Python data export failed")
TAU <- 0.8
ALPHA <- 0.05
NB <- 200L  # matches the previous Python experiment; change for sensitivity only
B <- 1000L
CHUNK <- 25L
# On macOS/Linux use fork workers; use 1 for sequential execution.
CORES <- if (.Platform$OS.type == "windows") 1L else 4L
SEED <- 6642027L
manifest <- read.csv(file.path(DATA_DIR, "manifest.csv"), stringsAsFactors=FALSE)
stopifnot(nrow(manifest)==24, all(manifest$B==B), all(file.exists(file.path(DATA_DIR, manifest$file))))
# Separate checkpoints for different settings and package versions.
CHECKPOINT <- file.path(OUT_DIR, paste0("checkpoints_NB", NB, "_v", packageVersion("MultiKink"), "_qr", packageVersion("quantreg"), "_R", getRversion(), "_seed", SEED, "_tau", TAU, "_alpha", ALPHA))
dir.create(CHECKPOINT, recursive=TRUE, showWarnings=FALSE)


# NumPy C-order binary export: (replicate, observation, variable).
# Read exactly the original double-precision X and Y values.
load_collection <- function(cfg) {
  f <- file.path(DATA_DIR, cfg$file)
  nval <- as.integer(cfg$B * cfg$n * 2)
  stopifnot(file.info(f)$size == 8*nval)
  con <- file(f, "rb"); on.exit(close(con))
  z <- readBin(con, what="double", n=nval, size=8, endian="little")
  stopifnot(length(z)==nval, all(is.finite(z)))
  array(z, dim=c(2L, cfg$n, cfg$B))
}

run_one <- function(arr, cfg, b) {
  # Unique seed for each dataset, independent of worker count/order.
  set.seed(SEED + as.integer(cfg$seed_offset) + as.integer(b))
  d <- t(arr[,,b]); x <- d[,1]; y <- d[,2]
  # Match the predictor ordering used in the prior Python comparison.
  ord <- order(x); x <- x[ord]; y <- y[ord]
  warns <- character(); err <- ""; tm <- proc.time()[[3]]
  fit <- tryCatch(withCallingHandlers({
    # Direct unmodified call to the authors' package. No extra covariates.
    invisible(capture.output(ans <- MultiKink::KinkTest(
      y=y, thre.x=x, cont.z=NULL, id=NULL,
      tau=TAU, NB=NB, sparsity="nid", bandwidth_type="Hall-Sheather"
    )))
    ans
  }, warning=function(w) {
    warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning")
  }), error=function(e) {err <<- conditionMessage(e); NULL})
  pv <- if (is.null(fit)) NA_real_ else as.numeric(fit$pv)[1]
  tn <- if (is.null(fit)) NA_real_ else as.numeric(fit$Tn)[1]
  nb_ok <- if (is.null(fit)) 0L else sum(is.finite(fit$Tn.NB))
  # Require all requested bootstrap statistics to be finite. Do not hide failures.
  ok <- is.finite(pv) && pv>=0 && pv<=1 && is.finite(tn) && nb_ok==NB
  if (!ok && !nzchar(err)) err <- "Non-finite statistic/p-value or incomplete bootstrap"
  data.frame(predictor=cfg$predictor, n=cfg$n, hetero=cfg$hetero,
             scenario=cfg$scenario, replicate=b-1L, pvalue=pv, statistic=tn,
             bootstrap_valid=nb_ok, reject=if(ok) as.integer(pv<ALPHA) else NA_integer_,
             reject_le=if(ok) as.integer(pv<=ALPHA) else NA_integer_,
             ok=ok, error=err, warning=paste(unique(warns), collapse=" | "),
             seconds=proc.time()[[3]]-tm, stringsAsFactors=FALSE)
}


# Smoke test: first archived affine-null dataset, direct package call.
cfg <- manifest[1,]; arr <- load_collection(cfg)
print(run_one(arr, cfg, 1L))
# Check p-value and warnings before starting the full experiment.


# Full evaluation, 24 x 1000 datasets. Checkpoints permit resumption.
# Re-running this cell skips completed chunks (including recorded failures).
run_all <- function() {
  files <- character()
  for (j in seq_len(nrow(manifest))) {
    cfg <- manifest[j,]; arr <- load_collection(cfg)
    for (first in seq.int(1L, B, by=CHUNK)) {
      ids <- seq.int(first, min(B, first+CHUNK-1L))
      path <- file.path(CHECKPOINT, sprintf("%s_%04d_%04d.rds",cfg$key, min(ids), max(ids)))
      files <- c(files,path)
      if (file.exists(path)) {
        saved <- readRDS(path)
        stopifnot(nrow(saved)==length(ids), identical(as.integer(saved$replicate), as.integer(ids-1L)))
        next
      }
      worker <- function(b) run_one(arr,cfg,b)
      results <- if (CORES>1L && .Platform$OS.type!="windows") {
        parallel::mclapply(ids,worker,mc.cores=CORES,mc.set.seed=FALSE)
      } else lapply(ids,worker)
      if (!all(vapply(results,is.data.frame,logical(1)))) stop("Worker failure: chunk not saved; rerun after checking memory.")
      result <- do.call(rbind,results)
      saveRDS(result,paste0(path,".tmp")); stopifnot(file.rename(paste0(path,".tmp"),path))
      cat(cfg$key, max(ids), "/", B, "successful:", sum(result$ok), "/", nrow(result), "\n")
    }
  }
  do.call(rbind,lapply(files,readRDS))
}
if ("--smoke" %in% commandArgs(trailingOnly=TRUE)) quit(save="no", status=0)
results <- run_all()
stopifnot(nrow(results)==24L*B, !anyDuplicated(results[c("predictor","n","hetero","scenario","replicate")]))
write.csv(results,file.path(OUT_DIR,"official_mk_decisions.csv"),row.names=FALSE)


# Report all failures, and never treat a failed test as non-rejection.
keys <- c("predictor","n","hetero","scenario")
rate_summary <- do.call(rbind, lapply(split(results, results[keys], drop=TRUE),function(z) {
  k <- sum(z$ok); r <- sum(z$reject,na.rm=TRUE)
  data.frame(z[1,keys], B=nrow(z), valid=k, failed=nrow(z)-k,
             rejected=r, rate_percent=if(k==nrow(z)) 100*r/k else NA_real_,
             valid_only_percent=if(k>0) 100*r/k else NA_real_,
             rate_le_percent=if(k==nrow(z)) 100*mean(z$reject_le) else NA_real_,
             lower_bound_percent=100*r/nrow(z),
             upper_bound_percent=100*(r+nrow(z)-k)/nrow(z))
}))
rate_summary <- rate_summary[order(rate_summary$scenario,rate_summary$n,rate_summary$predictor,rate_summary$hetero),]
print(rate_summary, row.names=FALSE)
write.csv(rate_summary,file.path(OUT_DIR,"official_mk_rates.csv"),row.names=FALSE)
# Assemble the appendix table from ART-C archived decisions and the new official R run.
centered <- read.csv(file.path(HERE,"results","decisions.csv"))
centered <- centered[centered$method=="ART-centered",]
ac <- aggregate(reject~predictor+n+hetero+scenario,centered,function(z)100*mean(z))
main <- expand.grid(n=c(30,60),scenario=0:2)[,c("scenario","n")]
for(p in 0:1) for(h in 0:1) {
  z <- ac[ac$predictor==p & ac$hetero==h,]; z <- z[match(paste(main$scenario,main$n),paste(z$scenario,z$n)),]
  v <- rate_summary[rate_summary$predictor==p & rate_summary$hetero==h,]; v <- v[match(paste(main$scenario,main$n),paste(v$scenario,v$n)),]
  main[[sprintf("p%d_h%d_ART-centered",p,h)]] <- z$reject
  main[[sprintf("p%d_h%d_MK-WB-R",p,h)]] <- v$rate_percent
}
print(main,row.names=FALSE)
write.csv(main,file.path(OUT_DIR,"table3_alternative_methods.csv"),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(OUT_DIR,"R_session_info.txt"))
