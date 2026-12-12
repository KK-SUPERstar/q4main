

set -ex



test -f $PREFIX/include/msgpack.h
test -f $PREFIX/include/msgpack.hpp
test -f $PREFIX/lib/libmsgpackc.a
test -f $PREFIX/lib/libmsgpackc.so
exit 0
