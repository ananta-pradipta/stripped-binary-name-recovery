#!/bin/bash
# build_one.sh PKG ARCH OPT  -> ~/arm_xbuild/cohortB/out/<pkg>_<bin>_<arch>_<opt>
P=$1; ARCH=$2; OPT=$3; B=~/arm_xbuild; C=$B/cohortB; export PATH=$B/bin:$PATH
CC="$B/bin/zcc-$ARCH"; HOST=$ARCH-linux-gnu
CF="-$OPT -fno-sanitize=all -fno-omit-frame-pointer -w -Wno-error -Wno-implicit-function-declaration -Wno-int-conversion -Wno-incompatible-pointer-types -Wno-implicit-int"
W=$C/work/${ARCH}_$OPT/$P; rm -rf $W; mkdir -p $W $C/out $C/logs; cp -r $C/src/$P/. $W/; cd $W; L=$C/logs/${P}_${ARCH}_$OPT.log
put(){ [ -f "$2" ] && cp "$2" "$C/out/${P}_$1_${ARCH}_${OPT}" && echo "OK ${P}_$1_${ARCH}_${OPT}" || echo "FAIL $P $ARCH $OPT ($2 missing)"; }
cfg(){ CC="$CC" CFLAGS="$CF" ./configure --host=$HOST --build=x86_64-linux-gnu "$@" >>$L 2>&1; }
cmk(){ mkdir -p b; cd b; cmake .. -DCMAKE_C_COMPILER="$CC" -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=$ARCH -DCMAKE_BUILD_TYPE=None -DCMAKE_C_FLAGS="$CF" -DBUILD_SHARED_LIBS=OFF "$@" >>$L 2>&1; }
fe(){ find . -type f -name "$1" -perm -u+x | head -1; }
case $P in
 xxhash) make -j2 CC="$CC" CFLAGS="$CF" xxhsum >>$L 2>&1; put xxhsum xxhsum;;
 tomlc99) make -j2 CC="$CC" CFLAGS="$CF" toml_json >>$L 2>&1; put toml_json toml_json;;
 hoedown) make -j2 CC="$CC" CFLAGS="$CF -Isrc" hoedown >>$L 2>&1; put hoedown hoedown;;
 md4c) cmk; make -j2 md2html >>$L 2>&1; put md2html "$(fe md2html)";;
 yajl) cmk; make -j2 json_reformat >>$L 2>&1; put json_reformat "$(fe json_reformat)";;
 jsonc) cmk -DBUILD_TESTING=OFF -DBUILD_APPS=ON -DDISABLE_WERROR=ON; make -j2 json_parse >>$L 2>&1; put json_parse "$(fe json_parse)";;
 brotli) cmk -DBROTLI_DISABLE_TESTS=ON; make -j2 brotli >>$L 2>&1; put brotli "$(fe brotli)";;
 clzip) ./configure CC="$CC" CFLAGS="$CF" >>$L 2>&1; make -j2 >>$L 2>&1; put clzip clzip;;
 cabextract) cfg; make -j2 >>$L 2>&1; put cabextract cabextract;;
 unzip) make -f unix/Makefile unzips CC="$CC" LD="$CC" CF="$CF -I. -DUNIX -DNO_LCHMOD" LF2="" >>$L 2>&1; put unzip unzip;;
 tinyscheme) $CC $CF -DSTANDALONE=1 -DUSE_DL=0 -DUSE_MATH=1 -DUSE_ASCII_NAMES=0 scheme.c -o scheme -lm >>$L 2>&1; put scheme scheme;;
 kilo) $CC $CF -std=c99 kilo.c -o kilo >>$L 2>&1; put kilo kilo;;
 dtach) cfg; make -j2 >>$L 2>&1; put dtach dtach;;
 abduco) cp config.def.h config.h 2>/dev/null; $CC $CF -std=c99 -D_POSIX_C_SOURCE=200809L -D_XOPEN_SOURCE=700 -D_DEFAULT_SOURCE -DVERSION=\"0.6\" abduco.c -o abduco >>$L 2>&1; put abduco abduco;;
 tinycdb) make -j2 CC="$CC" CFLAGS="$CF" cdb >>$L 2>&1; put cdb cdb;;
 unqlite) s=$(ls samples/*kv_intro*.c samples/1.c 2>/dev/null | head -1); $CC $CF -I. unqlite.c $s -o unqlite_kv -lpthread >>$L 2>&1; put unqlite_kv unqlite_kv;;
 monocypher) $CC $CF -Isrc -Isrc/optional -Itests src/monocypher.c src/optional/monocypher-ed25519.c tests/utils.c tests/test.c -o monotest >>$L 2>&1; put test monotest;;
 argon2) $CC $CF -Iinclude -Isrc -pthread src/argon2.c src/core.c src/blake2/blake2b.c src/thread.c src/encoding.c src/ref.c src/run.c -o argon2 >>$L 2>&1; put argon2 argon2;;
 rhash) ./configure --cc="$CC" --extra-cflags="$CF" --disable-openssl --disable-gettext --enable-static --disable-lib-shared >>$L 2>&1; make -j2 >>$L 2>&1; put rhash rhash;;
 figlet) make -j2 CC="$CC" LD="$CC" CFLAGS="$CF" figlet >>$L 2>&1; put figlet figlet;;
 mxml) cfg --disable-shared; make -j2 testmxml >>$L 2>&1; put testmxml testmxml;;
 libconfig) cfg --disable-shared --disable-cxx; make -j2 >>$L 2>&1; put example1 "$(fe example1)";;
 giflib) make -j2 CC="$CC" CFLAGS="$CF -std=gnu99" giftool >>$L 2>&1; put giftool giftool;;
 lame) cfg --disable-shared --disable-gtktest --disable-decoder; make -j2 >>$L 2>&1; put lame frontend/lame;;
 opus) cfg --disable-shared --disable-doc; make -j2 opus_demo >>$L 2>&1; put opus_demo opus_demo;;
 flac) cfg --disable-shared --disable-ogg --disable-cpplibs --disable-doxygen-docs --disable-xmms-plugin --disable-programs=no; make -j2 >>$L 2>&1; put flac src/flac/flac;;
 nasm) cfg; make -j2 nasm >>$L 2>&1; put nasm nasm;;
 yasm) CC_FOR_BUILD=cc cfg; make -j2 yasm >>$L 2>&1; put yasm yasm;;
 chibicc) make -j2 CC="$CC" CFLAGS="$CF -std=c11 -fno-common" chibicc >>$L 2>&1; put chibicc chibicc;;
 samurai) make -j2 CC="$CC" CFLAGS="$CF -std=c99 -D_POSIX_C_SOURCE=200809L" >>$L 2>&1; put samu samu;;
 diffstat) cfg; make -j2 >>$L 2>&1; put diffstat diffstat;;
 traceroute) make -j2 CC="$CC" CFLAGS="$CF" LDFLAGS="" >>$L 2>&1; put traceroute traceroute/traceroute;;
 msmtp) cfg --without-tls --without-libidn --without-libsecret --disable-nls; make -j2 >>$L 2>&1; put msmtp src/msmtp;;
 ngircd) cfg --without-zlib --without-iconv; make -j2 >>$L 2>&1; put ngircd src/ngircd/ngircd;;
 tinyproxy) cfg --disable-manpage_support; make -j2 >>$L 2>&1; put tinyproxy src/tinyproxy;;
 dnsmasq) make -j2 CC="$CC" CFLAGS="$CF" >>$L 2>&1; put dnsmasq src/dnsmasq;;
 socat) cfg --disable-openssl --disable-readline --disable-libwrap; make -j2 socat >>$L 2>&1; put socat socat;;
 iperf3) cfg --disable-shared --without-openssl --without-sctp; make -j2 >>$L 2>&1; put iperf3 src/iperf3;;
 cares) cmk -DCARES_STATIC=ON -DCARES_SHARED=OFF -DCARES_BUILD_TOOLS=ON -DCARES_BUILD_TESTS=OFF; make -j2 adig >>$L 2>&1; put adig "$(fe adig)";;
 mosquitto) cmk -DWITH_TLS=OFF -DWITH_CJSON=OFF -DDOCUMENTATION=OFF -DWITH_STATIC_LIBRARIES=ON -DWITH_SHARED_LIBRARIES=OFF -DWITH_CLIENTS=OFF -DWITH_APPS=OFF -DWITH_PLUGINS=OFF; make -j2 mosquitto >>$L 2>&1; put mosquitto "$(fe mosquitto)";;
 civetweb) make -j2 build CC="$CC" COPT="$CF -DNO_SSL" WITH_ALL=0 >>$L 2>&1; put civetweb civetweb;;
 oniguruma) cfg --disable-shared; make -j2 >>$L 2>&1; make -C sample simple >>$L 2>&1; put simple sample/simple;;
 dosfstools) cfg; make -j2 >>$L 2>&1; put fsck src/fsck.fat;;
 mtools) cfg; make -j2 mtools >>$L 2>&1; put mtools mtools;;
esac
