#!/bin/bash
# Os / Oz x86-64 builds for the 42 ARM64 packages (same recipes, only the optimisation flag changes)
cd ~/arm_xbuild
for o in Os Oz; do ./build.sh x86_64 $o 2>&1 | grep -E "^OK|DONE"; done > osz/build_A.txt
cd cohortB
pk="abduco argon2 brotli cares chibicc clzip diffstat dnsmasq figlet giflib hoedown iperf3 jsonc kilo lame md4c monocypher msmtp mtools mxml nasm ngircd opus rhash samurai tinycdb tinyproxy tinyscheme tomlc99 traceroute unzip xxhash"
for o in Os Oz; do for p in $pk; do echo "$p x86_64 $o"; done; done > osz_jobs.txt
xargs -a osz_jobs.txt -P 8 -L 1 ./build_one.sh 2>/dev/null | grep -E "^OK|^FAIL" | sort > ../osz/build_B.txt
echo BUILD_DONE
