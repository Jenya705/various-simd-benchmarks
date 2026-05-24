It seems that:
- sequential load for 512-bit and 128-bit vectors does **NOT** depend on alignment, which means that unaligned load is as fast as aligned load. **BUT** for a 256-bit vector it does matter if alignment is right.
- sequential store **DOES** depend on alignment, but it doesn't matter if vmovups or vmovaps was used just the factual alignment.
- non-sequential load and stores's performances do not depend on alignment.

