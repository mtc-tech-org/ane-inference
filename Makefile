# Makefile for ANE Inference

CC = xcrun clang
CFLAGS = -O2 -Wall
FRAMEWORKS = -framework Foundation -framework IOSurface -framework CoreML -framework Accelerate
LDFLAGS = -ldl -lobjc

TARGET = ane_inference
SRC = src/main.m
INCLUDES = -Iinclude

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(INCLUDES) $(FRAMEWORKS) $(LDFLAGS) -o $(TARGET) $(SRC)

clean:
	rm -f $(TARGET)
	rm -rf $(TARGET).dSYM

run: $(TARGET)
	./$(TARGET)

.DEFAULT_GOAL := all
