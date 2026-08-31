# Third-party notices

TPHT itself is under the BSD 2-Clause License; see [LICENSE](LICENSE).  It has
no dependencies, but `tpht.c` carries two small pieces of third-party work.

## xxHash / XXH3

`tpht.c` embeds a dependency-free subset of XXH3 -- the 4-to-8-byte path and
its two secret constants -- so hashing needs no secret table or streaming
state.  Results are bit-identical to `XXH3_64bits_withSeed()` over the key's
little-endian bytes.

    xxHash Library
    Copyright (c) 2012-2021 Yann Collet
    All rights reserved.
    https://github.com/Cyan4973/xxHash

xxHash is distributed under the BSD 2-Clause License -- the same terms as
TPHT, reproduced in [LICENSE](LICENSE), with Yann Collet as the copyright
holder for that portion.

## splitmix64

`tpht_splitmix64` is Sebastiano Vigna's SplitMix64 finalizer, used to separate
hash streams and to spread the entropy behind a generated seed.  It is
dedicated to the public domain (CC0-1.0) and imposes no conditions; it is
listed here for completeness.  http://prng.di.unimi.it/splitmix64.c
