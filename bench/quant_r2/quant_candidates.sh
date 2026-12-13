#!/bin/bash
# Build quantisation candidates from the Q8_0 file on the Pi (run detached with setsid nohup).
# usage: quant_candidates.sh  (expects ~/vehiclegpt-q40/build/bin/{llama-quantize,llama-imatrix})
set -u
W=$HOME/vehiclegpt-q40
Q=$W/build/bin
M=$W/models
SRC=$HOME/vehiclegpt/models/MiniCPM5-1B-Q8_0.gguf
cd "$M" || exit 1
echo "START $(date -Is)"
# (a) plain Q4_0 from Q8_0 (double quantisation)
"$Q/llama-quantize" --allow-requantize "$SRC" q4_0.gguf Q4_0 2
echo "DONE q4_0 $?"
# (b) Q4_0 with importance matrix from 210 bench prompts (not held-out)
"$Q/llama-imatrix" -m "$SRC" -f "$W/calib.txt" -o imatrix.dat -t 2 -c 512 -ngl 0
echo "DONE imatrix $?"
"$Q/llama-quantize" --allow-requantize --imatrix imatrix.dat "$SRC" q4_0_imat.gguf Q4_0 2
echo "DONE q4_0_imat $?"
# (c) IQ4_NL (fast path check later; no imatrix)
"$Q/llama-quantize" --allow-requantize "$SRC" iq4_nl.gguf IQ4_NL 2
echo "DONE iq4_nl $?"
sha256sum q4_0.gguf q4_0_imat.gguf iq4_nl.gguf > SHA256SUMS.txt
ls -l *.gguf >> SHA256SUMS.txt
echo "ALL_DONE $(date -Is)"
