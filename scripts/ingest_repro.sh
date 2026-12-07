#!/usr/bin/env bash
# Download campaign artifacts for a run id and copy small files into results/repro/<config>/<seed>/
set -euo pipefail
RUN=$1; DL=/tmp/grok_dl_$RUN
mkdir -p "$DL" results/repro
gh run download "$RUN" -D "$DL" -p 'repro-campaign-*' || true
for d in "$DL"/repro-campaign-*/*/*/; do
  cfg=$(basename "$(dirname "$d")"); seed=$(basename "$d")
  mkdir -p "results/repro/$cfg/$seed"
  cp "$d"/{metrics.csv,args.json,runinfo.json,log.txt} "results/repro/$cfg/$seed/" 2>/dev/null || true
done
du -sh results/repro
