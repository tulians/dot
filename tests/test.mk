# Makefile for host tests

CC=gcc
CFLAGS=-Ilibs/unity/inc -I$(PROGRAM_PATH_AND_NAME)/inc -Wall -Wextra
TEST_SRC=libs/unity/src/unity.c tests/src/test_dot.c \
	$(PROGRAM_PATH_AND_NAME)/src/matrix.c \
	$(PROGRAM_PATH_AND_NAME)/src/nn.c \
	$(PROGRAM_PATH_AND_NAME)/src/tests.c \
	$(PROGRAM_PATH_AND_NAME)/src/benchmark.c

test:
	@echo Building and running host tests...
	$(CC) $(CFLAGS) $(TEST_SRC) -o tests/runner -lm
	./tests/runner
	@rm tests/runner
