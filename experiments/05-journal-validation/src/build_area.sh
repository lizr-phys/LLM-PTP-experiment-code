#!/bin/bash
set -eu
U=$(cd "$(dirname "$0")"/.. && pwd)
cd "$U"
MC=$HOME/workspace/gem5/ext/mcpat/cacti
mkdir -p build/area/obj_opt
test -z "$(find "$MC" -type l -print -quit)"
(cd "$MC"; sha256sum *.cc *.h cacti.mk cache.cfg) > checks/cacti-sources.sha256
g++ --version > checks/area-compiler.txt
cp "$MC"/*.cc "$MC"/*.h "$MC"/cache.cfg "$MC"/cacti.mk build/area/
cd build/area
make -j1 -f cacti.mk TAG=opt CXX=g++ CXXFLAGS="-std=gnu++11 -O1 -DNTHREADS=1 -fcommon" all
