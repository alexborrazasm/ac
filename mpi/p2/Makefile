CC=mpicc
CFLAGS=-Wall -Wextra -g
LIBS=-lm

SRC=p2.c

PROGS=p2_split.out p2_cart.out

all: $(PROGS)

p2_split.out: $(SRC)
	$(CC) $(CFLAGS) -o $@ $< $(LIBS)

p2_cart.out: $(SRC)
	$(CC) $(CFLAGS) -DUSE_CART_TOPOLOGY -o $@ $< $(LIBS)

clean:
	rm -f *.out *.o *~