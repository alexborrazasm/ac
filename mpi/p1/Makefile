CC=mpicc
CFLAGS=-Wall -Wextra -g
LIBS=
OBJS=matrixMatrixAlpha.o

PROGS=matrixMatrixAlpha ref

all: $(PROGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $<

matrixMatrixAlpha: $(OBJS)
	$(CC) $(CFLAGS) -o $@.out $(OBJS) $(LIBS)

ref: matrixVectorRef.o
	$(CC) $(CFLAGS) -o $@.out $^ $(LIBS)

clean:
	rm -f *.out *.o *~
