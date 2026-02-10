#!/bin/bash
source .cred

echo "$LOGIN@$IP"

tempfile=$(mktemp)
git ls-files --cached --others --exclude-standard > "$tempfile"
rsync -a --update --progress --files-from="$tempfile" ./ "$LOGIN@$IP:ucnet/"
