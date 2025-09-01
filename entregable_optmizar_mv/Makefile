CC=gcc
CFLAGS=-O2 -Wall -Wextra $(FLAGS)
LIBS=-I$(PAPI_DIR)/include -L$(PAPI_DIR)/lib -lpapi

OBJS=mv.o
PROGS=mv

all: $(PROGS)

$(PROGS): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LIBS)

%.o: %.c
	$(CC) $(CFLAGS) $(LIBS) -c $< -o $@

clean:
	rm -f $(PROGS) *.o *~