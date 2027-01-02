#!/bin/bash
set -eu
for row in 'AS0 0 2 0 0' 'AS1 1 2 0 0' 'AS2 1 3 0 0' 'AS3 1 3 0 1' 'AS4 1 3 0 2' 'BS2 1 3 1 0' 'CS2 1 3 2 0' 'DS3 1 3 3 1'; do
 read -r name solo motor stage aux <<< "$row"
 for seed in 1701 1702;do
  echo "$name $seed 2 4 5 2 1 1 $solo $motor 1 1 1 $stage $aux 1"
 done
done
