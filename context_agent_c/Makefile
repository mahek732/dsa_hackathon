CC = gcc
CFLAGS = -std=c11 -Wall -Wextra -Werror -pedantic -O2 -Iinclude
LDFLAGS = -lm

SRCS = src/embedding.c src/tree_ops.c src/decision.c src/context_agent.c src/main.c
OBJS = $(SRCS:.c=.o)
TARGET = context_agent

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS)

src/%.o: src/%.c include/context_agent.h
	$(CC) $(CFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET) --benchmark

clean:
	rm -f $(OBJS) $(TARGET)
