/* check-ntl - NTL program to check log files produced by the 'irred' program.

  Copyright 2003 Paul Zimmermann and Richard Brent.
  Version 1.01, 31 December  2003.

  This program is free software; you can redistribute it and/or modify it
  under the terms of the GNU General Public License as published by the
  Free Software Foundation; either version 2 of the License, or (at your
  option) any later version.

  This program is distributed in the hope that it will be useful, but WITHOUT
  ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
  FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
  more details.

  You should have received a copy of the GNU General Public License along
  with this program; see the file COPYING.  If not, write to the Free
  Software Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA
  02111-1307, USA. */

/* The original version 1.01 of this file can be found at:
      https://web.archive.org/web/20130513132848/http://maths-people.anu.edu.au/~brent/ftp/trinom/check-ntl.c

   and as check-ntl-1.01.c in the same directory as this file

   Apart from "s d p_hex" lines, it parsed only "s primitive" lines.
*/

/* A slightly modified version from 2016 can be found at:
      https://web.archive.org/web/20160728170157/http://maths-people.anu.edu.au/~brent/ftp/trinom/check-ntl.c
   and later,
   and (as of 2026) it is still at:
      https://maths-people.anu.edu.au/~brent/ftp/trinom/check-ntl.c
   which is linked to at:
      https://maths-people.anu.edu.au/~brent/trinom.html

   and as check-ntl-1.02.c in the same directory as this file

   That version removed the copyright/license header,
   and the only substantial change
   (other than minor formatting and housekeeping)
   was parsing "s u" lines.

   It had no version information, but here we designate it as version 1.02
*/

/* Version 1.03   2026-12-05
   Modifications copyright Gord Palameta

  This program is free software; you can redistribute it and/or modify it
  under the terms of the GNU General Public License as published by the
  Free Software Foundation; either version 3 of the License, or (at your
  option) any later version.

  This version modifies version 1.01 as follows:
  * parses "s irreducible" lines
    ("s primitive" lines are still accepted)
  * parses "s u" lines (which version 1.02 also accepted)
  * parses "s uD" lines, where D is the highest degree searched
  * a filename can be specified on the command line
    (reading from stdin is still accepted)
  * --version, --help, and also --verbose as an alternate for -v
*/

/* Version 1.04   2026-12-06

  * a malformed line is an error, where 1.01-1.03 hung or misread:
    - a line with s and k but no factor: the search for the next 'p'
      read on into the following line (whose s was then never checked),
      or never ended at the end of the file (a truncated file)
    - a factor with more hexadecimal digits than its degree allows
      overflowed its buffer; one with fewer read past its end
    - "P" or uppercase digits, or other text after the factor
  * the usage example "< (zcat ...)" corrected
*/

/* Certificate files created by Brent et al. in 2016 and earlier
   are suitable for input to this program.

   They can be found at https://maths-people.anu.edu.au/~brent/ftp/trinom/
   under the names:
   i<r>.log-ext.gz
   where <r> is the degree of a Mersenne prime 2^r - 1
   such that r = ±1 (mod 8)
   (not including r = 136279841, which was only discovered in 2024).
*/

/* Checks an extended log file with NTL.
   Usage: check-ntl r < xxx.log-ext
   where xxx.log-ext contains lines 's k pxxx', for example:
   1 2 p7
   meaning that x^r+x^s+1 has a factor of degree k,
   whose hexadecimal encoding is pxxx. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <NTL/GF2X.h>

NTL_CLIENT

/* checks that the polynomial whose hexadecimal representation is s
   divides x^r+x^s+1 */
static void
check (unsigned long r, unsigned long s, unsigned long k, char *str,
       int verbose)
{
  unsigned long n, i, j;
  GF2X f, t, u, v;
  char c;
  
  n = 1 + (k / 4); /* length of str */
  for (i = 0; i < n; i++)
    {
      c = str[i]; /* '0' to 'f' */
      c = (c < 'a') ? c - '0' : c - 'a' + 10;
      for (j = 4; j-- > 0;)
        if (c & (1 << j))
          SetCoeff (f, (n - 1 - i) * 4 + j);
    }
  if (deg (f) != (long)k)
    {
      fprintf (stderr, "Error, factor degree (%lu) does not match given degree (%lu)\n", deg (f), k);
      printf ("s=%lu k=%lu\n", s, k);
      cout << f << endl;
      exit (1);
    }

  GF2XModulus F(f);

  SetX (t);
  PowerMod (t, t, r, F);
  SetX (u);
  PowerMod (u, u, s, F);
  add (t, t, u);
  SetCoeff (v, 0); /* v = 1 */
  add (t, t, v);
  if (IsZero (t) == 0)
    {
      fprintf (stderr, "Error, given factor of degree %lu does not divide x^%lu+x^%lu+1\n", k, r, s);
      exit (1);
    }
  if (verbose)
    printf ("%lu %lu\n", s, k);
}

void
usage (int status)
{
  fprintf (stderr, "Usage: check-ntl [options] r [filename]\n");
  fprintf (stderr, "Options:\n");
  fprintf (stderr, "   -v, --verbose        print out s and degree for all lines with factors\n");
  fprintf (stderr, "   --version            version\n");
  fprintf (stderr, "   -h, --help, -?       this help text\n");
  fprintf (stderr, "\nExamples:\n");
  fprintf (stderr, "   ./check-ntl 74207281 <(zcat i74207281.log-ext.gz)\n");
  fprintf (stderr, "   zcat i74207281.log-ext.gz | ./check-ntl 74207281\n");
  fprintf (stderr, "   ./check-ntl 74207281 i74207281.log-ext\n");
  fprintf (stderr, "\n");
  
  exit (status);
}

int
main (int argc, char *argv[])
{
  unsigned long r, s, k;
  char *factor = NULL;
  unsigned long alloc = 0; /* allocated size of factor */
  unsigned long n; /* length of factor in hexadecimal */
  unsigned long trinomial = 0;
  unsigned long primitive = 0;
  int verbose = 0;
  char str[12];
  FILE *fp;
  int c;
  unsigned long i;

  while (argc > 1 && argv[1][0] == '-')
    {
      if (strcmp (argv[1], "-h") == 0 || strcmp (argv[1], "--help") == 0 ||
          strcmp (argv[1], "-?") == 0)
        {
          usage (EXIT_SUCCESS);
        }
      else if (strcmp (argv[1], "--version") == 0)
        {
          fprintf (stderr, "check-ntl version 1.04 (2026)\n");
          exit (EXIT_SUCCESS);
        }
      else if (strcmp (argv[1], "-v") == 0 || strcmp (argv[1], "--verbose") == 0)
        {
          verbose ++;
          argc --;
          argv ++;
        }
      else
        {
          fprintf (stderr, "Unknown option: %s\n\n", argv[1]);
          usage (EXIT_FAILURE);
        }
    }

  if (argc < 2)
    usage (EXIT_FAILURE);

  r = atol (argv[1]);
  
  fp = stdin;

  if (argc > 2 && (strcmp (argv[2], "-") != 0))
    {
      fp = fopen (argv[2], "r");
      if (!fp)
        {
          fprintf (stderr, "Unable to open file %s\n", argv[2]);
          exit (EXIT_FAILURE);
        }
    }

  while (!feof (fp))
    {
      if (fscanf (fp, "%lu", &s) != 1)
        {
          if (feof (fp))
            break;
          fprintf (stderr, "Error while reading s at line %lu\n",
                   trinomial + 1);
          exit (1);
        }
      trinomial ++;
      k = 0;
      if (fscanf (fp, "%lu", &k) != 1 || k == r)
        {
          if (fscanf (fp, "%11s", str) != 1 || (strcmp (str, "primitive") != 0 &&
                                                strcmp (str, "irreducible") != 0 &&
                                                strncmp (str, "u", 1) != 0))
            {
              fprintf (stderr, "Error while reading k and/or primitive\n");
              exit (1);
            }
          /* trinomial is claimed primitive */
          primitive ++;
          continue;
        }

      n = 1 + (k / 4); /* a polynomial of degree k has k+1 coefficients,
                          and ceil((k+1)/4) = 1 + floor(k/4) */
      if (alloc < n + 1)
        {
          factor = (char*) realloc (factor, (n + 1) * sizeof (char));
          alloc = n + 1;
        }
      /* the factor: 'p' and exactly n hexadecimal digits (0-9, a-f), on
         the same line as s and k, and nothing after them on that line */
      do
        c = fgetc (fp);
      while (c == ' ' || c == '\t');
      if (c != 'p')
        {
          fprintf (stderr, "Error while reading factor of s=%lu (line %lu): "
                   "no \"p\" after the degree\n", s, trinomial);
          exit (1);
        }
      for (i = 0; (c = fgetc (fp)) != EOF; i++)
        {
          if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            break;
          if (i >= n)
            {
              fprintf (stderr, "Error while reading factor of s=%lu (line "
                       "%lu): more than %lu hexadecimal digits for degree "
                       "%lu\n", s, trinomial, n, k);
              exit (1);
            }
          factor[i] = (char) c;
        }
      while (c == ' ' || c == '\t' || c == '\r')
        c = fgetc (fp);
      if (i != n || (c != '\n' && c != EOF))
        {
          fprintf (stderr, "Error while reading factor of s=%lu (line %lu): "
                   "%s\n", s, trinomial, i != n ? "too few hexadecimal "
                   "digits for its degree" : "unexpected text after it");
          exit (1);
        }
      factor[n] = '\0';
      check (r, s, k, factor, verbose);
    }
  fprintf (stderr, "Read %lu trinomials (%lu primitive or unknown)\n",
           trinomial, primitive);
  free (factor);

  if (fp != stdin)
    fclose (fp);

  return EXIT_SUCCESS;
}

