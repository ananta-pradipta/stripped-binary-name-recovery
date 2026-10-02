# Zero-shot ARM64 evaluation: candidate ledger (61 C candidates -> 42 packages)

Eligibility: absent from LineageBench; far transfer under the LineageBench rules (max family Jaccard < 0.35 and verbatim-name overlap < 60%); same source version builds for x86-64 and ARM64 with the same compiler (zig cc / clang 21.1, glibc 2.31) at O0 and O2; >= 20 protocol functions; Ghidra decompiles both builds. Inclusion never depended on model accuracy. Build recipes: `build.sh` (first ten), `cohortB/build_one.sh` (rest, with the rules file written before builds and inference).

| Outcome | Count | Packages |
|---|---:|---|
| Included | 42 | abduco, argon2, bearssl, brotli, bzip3, c-ares, chibicc, clzip, cmark, darkhttpd, diffstat, dnsmasq, duktape, figlet, giflib, hoedown, iperf3, jimtcl, jo, json-c, kilo, lame, md4c, monocypher, msmtp, mtools, mujs, mxml, nasm, ngircd, opus, rhash, samurai, tinycdb, tinyproxy, tinyscheme, tomlc99, traceroute, unzip, xxhash, xz, zopfli |
| No usable source archive | 3 | tre (corrupt archive), inotify-tools and wolfssl (no release tarball) |
| No paired O0/O2 builds for both architectures | 13 | quickjs (build needs a host-compiled bootstrap tool), dropbear, fzy, libdeflate, civetweb, flac, libconfig, mosquitto, socat, unqlite, cabextract, dosfstools, yasm |
| Fewer than 20 protocol functions | 2 | dtach, yajl |
| Related software (far-transfer rule) | 1 | oniguruma (76.9% verbatim names; vendored by jq) |

Notes: jimtcl ignores CFLAGS, so only its O2 build is used. The far-transfer check for the first ten packages was computed with the analysis (all far transfer); for the remaining candidates it was computed before inference (`results/archxB/settings_preinference.json`).
