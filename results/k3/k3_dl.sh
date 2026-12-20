#!/bin/bash
# Download v3 member probs (Validation) from short-lived signed URLs, then delete the URL list.
cd ~/k123/members || exit 1
while IFS=$'\t' read -r name url; do
  ( curl -sS --fail --retry 3 -o "$name.part" "$url" && mv "$name.part" "$name" && echo "OK $name" || echo "FAIL $name" ) &
done < urls.tsv
wait
rm -f urls.tsv
echo "== download done $(date '+%F %T')"
