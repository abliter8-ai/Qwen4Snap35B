#!/usr/bin/env bash
# IP-549: memory read bandwidth of the CPU, of the iGPU, and of both in the same window. Run ON a Snap, in the folder
# that holds bw2.c, vkbw.c and vkbw4.comp. The Qwen4 lane can stay up; the script prints its request counters before and
# after (a request inside the run makes the run void). Each window is 5 s.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=native -pthread -o bw2 bw2.c
gcc -O2 -o vkbw vkbw.c -lvulkan
glslc -O vkbw4.comp -o vkbw4.spv
# 128 MiB is the largest storage buffer of the Adreno X1-45; 256-byte parts gave the highest read rate (56 GB/s alone)
W=${W:-5}; MB=${MB:-128}; CK=${CK:-16}
lane() { curl -s -m 3 http://127.0.0.1:8091/metrics 2>/dev/null | grep -E '^llamacpp:(prompt_tokens_total|tokens_predicted_total|requests_processing) ' | tr '\n' ' '; echo; }
gpuf() { echo "gpu clock $(( $(cat /sys/class/devfreq/3d00000.gpu/cur_freq) / 1000000 )) MHz"; }
win() { s=$(( $(date +%s) + 3 )); echo "$s $(( s + W ))"; }
echo "lane before: $(lane)"; free -m | sed -n 2p
for nt in 1 2 4 6 8; do read -r s e <<<"$(win)"; ./bw2 "$nt" "$s" "$e"; done
for r in 1 2; do read -r s e <<<"$(win)"; ./vkbw 0 "$MB" "$s" "$e" vkbw4.spv "$CK"; gpuf; done
for nt in 8 6 4 2; do
  read -r s e <<<"$(win)"; echo "-- together, cpu threads=$nt"
  ./bw2 "$nt" "$s" "$e" & ./vkbw 0 "$MB" "$s" "$e" vkbw4.spv "$CK"; wait; gpuf
done
read -r s e <<<"$(win)"; ./bw2 8 "$s" "$e"
echo "lane after:  $(lane)"
