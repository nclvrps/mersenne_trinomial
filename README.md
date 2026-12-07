## Overview ##

This repository contains programs
that test trinomials x<sup>r</sup>&nbsp;+ x<sup>s</sup>&nbsp;+&nbsp;1 (with prime *r*) over GF(2) for polynomial factors and irreducibility.

* **coarse_sieve**: for a given *r*, finds all smallest factors of degree *M* or less, globally across all *s*. Currently *M*&nbsp;=&nbsp;55 is feasible.
* **tsfactor_cpu, tsfactor_gpu**: for a given *r* and a list of *s*, exhaustively search for the smallest factor of each trinomial.
* **irred_cpu, irred_gpu**: for a given *r* and *s*, determine whether the trinomial is irreducible.  If not, the residue is output.
* **check-ntl, verify_gf2_trinomial.py**: verify that each claimed factor actually does divide its corresponding trinomial. 

and also:

* **factor_ec** (superseded by tsfactor_cpu)

## Getting started ##

[docs/quickstart.md](docs/quickstart.md) walks through the whole pipeline:
* building and self-testing;
* the CPU stage and the GPU stage;
* interrupting and resuming;
* checking the results.

In brief, for the *s* below one million:

    tsfactor_cpu 136279841 out55.survivors.txt -u 55 --maxd 279 --range 0-1M --workers 6 --out cpu
    tsfactor_gpu 136279841 cpu.results.txt --range 0-1M --out gpu

The first command scans each survivor of coarse_sieve (no factor of degree&nbsp;55 or less) up to degree&nbsp;279, on 6&nbsp;cores.
The second continues each `s u279` line from degree&nbsp;280 on the GPU, until it finds a factor or reaches degree&nbsp;⌊*r*/3⌋.

The polynomial factors are recorded in the same format that Brent et al. used
in their [certificate files](https://maths-people.anu.edu.au/~brent/trinomlg.html).

## Mersenne-prime trinomials ##

In 2016 and earlier, Brent et al. looked for primitive trinomials
by testing some trinomials whose degree&nbsp;*r* is the degree of a Mersenne prime.
See the [Search for Primitive Trinomials](https://maths-people.anu.edu.au/~brent/trinom.html) page
and [arXiv:1605.09213 [math.NT]](https://arxiv.org/abs/1605.09213).

Brent et al. did not test *r*&nbsp;=&nbsp;136279841 since the corresponding Mersenne prime was only discovered in 2024.
The programs in this repository are currently being used to do so.

On November 20, 2026 it was found that x<sup>r</sup>&nbsp;+ x<sup>s</sup>&nbsp;+&nbsp;1 is primitive
for *r*&nbsp;=&nbsp;136279841 and *s*&nbsp;=&nbsp;12338357.
The search continues.

## Acknowledgements ##

These programs are vibe-coded. They were written entirely by Claude AI, except:
* **irred_cpu** was modified by Claude from Richard Brent's irred.c program.
* **factor_ec** was modified by Claude from the factor.cpp program from the gf2x library's apps subdirectory.
* **check-ntl** was modified by Claude (and partly also by hand) from check-ntl.c 1.01 by Paul Zimmermann and Richard Brent.

In the course of its work, Claude was also asked to examine the source code of the above programs
and also of the gf2x and NTL libraries. All of that source code is licensed under either GPL or LGPL,
and these programs are also licensed under GPL v3.

These programs have the following advantages:
* most *s* values are determined in advance, leaving only a few percent of survivors needing to be tested
* Gerbicz-style error-checking of both squarings and GCD (certified)
* automated checkpoints allow resuming seamlessly after interruption
* CPU and GPU variants for cost/speed tradeoffs, that can use each other's saved state files
* greater speed (especially the GPU variants: when r=136279841, irred_gpu confirms irreducibility in a few hours)
* memory usage is constant (does not increase with degree depth or interval width)
* only a few minutes to start when skipping degrees smaller than some value D (even for large D)

Several of these programs link to the NTL and gf2x libraries.
For performance reasons it is crucial to compile the NTL and especially gf2x libraries yourself.
Simply installing the package libgf2x-dev for Ubuntu results in a severe slowdown, by orders of magnitude.

The **libmisc** subdirectory contains tips for compiling the NTL, gf2x, and GMP libraries
and some small patches to enable tuning gf2x properly.
These tips are specific to Ubuntu 26.04, but may be helpful for other Linux distributions.

## Background ##

If a polynomial has no factors, it is *irreducible*.
If *r* is the exponent of a Mersenne prime,
then irreducible trinomials x<sup>r</sup>&nbsp;+ x<sup>s</sup>&nbsp;+&nbsp;1 over GF(2) are in fact *primitive*.

By Swan's theorem, if *r*&nbsp;=&nbsp;±3&nbsp;(mod&nbsp;8), then the trinomial will have an odd number of factors iff *s*&nbsp;=&nbsp;2.
So only the trinomial having *s*&nbsp;=&nbsp;2 could be irreducible, and testing is trivial.
Such *r* include 77232917 and 82589933, which are the degrees of Mersenne primes discovered in 2017 and 2018.

By contrast, if *r*&nbsp;=&nbsp;±1&nbsp;(mod&nbsp;8), then the situation is the opposite:
the trinomial will have an odd number of factors iff *s*&nbsp;≠&nbsp;2.
So all trinomials having *s*&nbsp;≠&nbsp;2 could potentially be irreducible.
Such *r* include 74207281 and 136279841, which are the degrees of Mersenne primes discovered in 2016 and 2024.

Since x<sup>r</sup>&nbsp;+ x<sup>s</sup>&nbsp;+&nbsp;1 is irreducible iff x<sup>r</sup>&nbsp;+ x<sup>r−s</sup>&nbsp;+&nbsp;1 is irreducible,
we only need to test *s* from 1 through ⌊*r*/2⌋, skipping *s*&nbsp;=&nbsp;2 if desired.

Since the number of factors of each non-irreducible trinomial will be at least three,
then for eligible&nbsp;*s* we only need to search for factors up to degree ⌊*r*/3⌋ or less.

In GF(2) the coefficient of each polynomial term is either 0 or 1.
So a polynomial of degree *d* can be recorded very compactly as a binary bitmask of *d+1* bits,
which can be written conveniently as a hexadecimal number.

For example, x<sup>136279841</sup>&nbsp;+ x<sup>3</sup>&nbsp;+&nbsp;1
in GF(2) has the factor
x<sup>8</sup>&nbsp;+ x<sup>7</sup>&nbsp;+ x<sup>5</sup>&nbsp;+ x<sup>3</sup>&nbsp;+&nbsp;1,
so the bitmask of coefficients is 1&thinsp;1010&thinsp;1001, which is hexadecimal `1a9`.
This factor of degree&nbsp;8 for *s*&nbsp;=&nbsp;3 is recorded in the certificate file as the line:
`3 8 p1a9`

By contrast, for *r*&nbsp;=&nbsp;136279841 and *s*&nbsp;=&nbsp;843, the smallest factor in GF(2) is of degree 7139.
If we searched fruitlessly up to degree 4000, this would be recorded in the certificate file as the line:
`843 u4000`

In practice, it is perfectly feasible to find factors for all non-irreducible trinomials, and Brent et al. did so.
Any `u` lines are therefore just interim results pending a deeper search.

Note that if a trinomial has two or more factors of the same degree *d*,
then the terms of lower degree *d−1* etc. are the tiebreakers in determining the smallest factor.
For example, if a factor x<sup>8</sup>&nbsp;+ x<sup>6</sup>&nbsp;+&nbsp;... existed,
it would be considered smaller than x<sup>8</sup>&nbsp;+ x<sup>7</sup>&nbsp;+&nbsp;..., and so on.

## Theory and empirical observations ##

Brent et al. found between zero to five values of&nbsp;*s* such that x<sup>r</sup>&nbsp;+ x<sup>s</sup>&nbsp;+&nbsp;1 over GF(2) is a primitive trinomial,
for *r* being the degree of a Mersenne prime having *r*&nbsp;=&nbsp;±1&nbsp;(mod&nbsp;8).

The search is made easier by the fact that pathologically large factors are extremely rare, and factors of small degree are very common.
For example, when tallied over the complete range of&nbsp;*s*,
one-third of the trinomials x<sup>r</sup>&nbsp;+ x<sup>s</sup>&nbsp;+&nbsp;1 over GF(2) have a factor of degree&nbsp;2.

From the [certificate files](https://maths-people.anu.edu.au/~brent/trinomlg.html) generated by Brent et al.,
we empirically observe that the histogram probabilities for occurrence of&nbsp;*d* as the degree of the smallest factor
follow the same overall pattern and same asymptotic behavior regardless of which Mersenne prime exponent is chosen for&nbsp;*r*.

For larger *d*, the asymptotic probabilities fit the curve p(*d*)&nbsp;=&nbsp;*C*&nbsp;/&nbsp;*d*<sup>2</sup>,
where the constant *C* is close to 16/9.
Knowing this curve helps shape the intervals of *d* used by the factor search.
