#!/usr/bin/env bash
# Unpack the shipped run archives into results/<name>/ (about 350 MB on disk).
set -euo pipefail
cd "$(dirname "$0")/../results"
for a in runs/*.tar.gz; do
    printf 'unpacking %s\n' "$a"
    tar xzf "$a"
done
