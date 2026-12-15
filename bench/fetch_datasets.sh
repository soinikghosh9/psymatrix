#!/usr/bin/env bash
# Downloads the public datasets used by bench/ into $1 (default ./datasets). Resumable: finished files are skipped.
# Writes progress to $1/fetch_status.txt.
set -u
DEST="${1:-datasets}"
mkdir -p "$DEST"; cd "$DEST" || exit 1
ST="$PWD/fetch_status.txt"
UA="Mozilla/5.0"  # mtg.upf.edu refuses curl's default agent; zenodo refuses this one
say() { echo "$(date '+%F %T') $*" | tee -a "$ST" "$ST.run"; }
: > "$ST.run"
get() { # url out
  [ -s "$2.done" ] && return 0
  local ua=(-A "$UA"); case "$1" in *zenodo.org*) ua=();; esac
  if curl -fL "${ua[@]}" --retry 5 --retry-delay 5 -C - -o "$2" "$1"; then echo ok > "$2.done"; else say "FAILED $1"; return 1; fi
}

say "start"
mkdir -p ballroom && ( cd ballroom
  get https://mtg.upf.edu/ismir2004/contest/tempoContest/data1.tar.gz data1.tar.gz && [ ! -d BallroomData ] && tar xzf data1.tar.gz && rm -f data1.tar.gz
  get https://github.com/CPJKU/BallroomAnnotations/archive/master.zip beats.zip && unzip -qo beats.zip )
say "ballroom done"

mkdir -p gskey && ( cd gskey
  get "https://zenodo.org/record/1095691/files/keys.zip?download=1" keys.zip && unzip -qo keys.zip
  get "https://zenodo.org/record/1095691/files/audio.zip?download=1" audio.zip && [ ! -d audio ] && unzip -qo audio.zip && rm -f audio.zip )
say "giantsteps_key done"

mkdir -p giantsteps_tempo && ( cd giantsteps_tempo
  get https://github.com/GiantSteps/giantsteps-tempo-dataset/archive/refs/heads/master.zip ann.zip && unzip -qo ann.zip
  mkdir -p audio
  n=0
  for f in giantsteps-tempo-dataset-master/md5/*.md5; do
    id=$(basename "$f" .md5); id=${id%.LOFI}
    [ -s "audio/$id.LOFI.mp3.done" ] || get "https://www.cp.jku.at/datasets/giantsteps/backup/$id.LOFI.mp3" "audio/$id.LOFI.mp3"
    n=$((n+1)); [ $((n % 50)) -eq 0 ] && say "giantsteps_tempo $n files"
  done )
say "giantsteps_tempo done"

mkdir -p leveau && ( cd leveau
  get http://perso.telecom-paristech.fr/grichard/Onset_Labellizer/Leveau.zip Leveau.zip && unzip -qo Leveau.zip && cd Leveau && unzip -qo sounds.zip -d sounds && unzip -qo goodlabels.zip -d goodlabels )
say "leveau done"

mkdir -p gtzan && ( cd gtzan
  get https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz genres.tar.gz && [ ! -d genres ] && tar xzf genres.tar.gz && rm -f genres.tar.gz
  get https://github.com/TempoBeatDownbeat/gtzan_tempo_beat/archive/refs/heads/main.zip beats.zip && unzip -qo beats.zip )
say "gtzan done"
if grep -q FAILED "$ST.run" 2>/dev/null; then say "RUN HAD FAILURES"; exit 1; fi
say "ALL DONE"
