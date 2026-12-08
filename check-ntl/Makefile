all: check-ntl

CC       ?= cc
CXX      ?= g++
CFLAGS   ?= -O2 -march=native
CXXFLAGS ?= -O2 -march=native

check-ntl: check-ntl.c
	$(CXX) $(CXXFLAGS) -DHAVE_CONFIG_H -I.     -Wall -W -fopenmp  -o $@ $< -lntl -lgf2x -lgmp

check-ntl-static: check-ntl.c
	$(CXX) $(CXXFLAGS) -DHAVE_CONFIG_H -I.     -Wall -W -fopenmp  -o $@ $< -Wl,-Bstatic -lntl -lgf2x -lgmp -Wl,-Bdynamic

clean:
	rm check-ntl
