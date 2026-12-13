#!/bin/sh
set -eu
dir=${EMBED_DIR:-.local/e5}
mkdir -p "$dir"
url=https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx
for file in tokenizer.json model.onnx; do
    if ! test -s "$dir/$file"; then
        curl -fLsS --retry 3 "$url/$file" -o "$dir/$file.tmp"
        mv "$dir/$file.tmp" "$dir/$file"
    fi
done
(cd "$dir" && sha256sum -c - <<'HASH'
ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665  model.onnx
0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39  tokenizer.json
HASH
)
