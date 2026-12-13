#!/bin/bash
# alternating order to cancel drift: A1, A2, A2, A1
for spec in "A1 1" "A2 1" "A2 2" "A1 2"; do
  set -- $spec
  bash $HOME/r2_profile/run_one.sh $1 $2 0
  echo "finished $1 $2 rc=$?"
done
echo ALL_DONE
