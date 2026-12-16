#!/bin/bash
set -eu
sha256sum -c enh_pythia_payload.sha256
cd portable_probe
tar -xzkf ../enh_pythia_payload.tar.gz
for file in reviewer.py reviewer_protocol.json; do
    if [ ! -e "enhancements/$file" ]; then
        cp "../enh_enhancements_$file" "enhancements/$file"
    fi
    cmp "../enh_enhancements_$file" "enhancements/$file"
done
