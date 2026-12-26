CXX      ?= clang++
UNAME_S  := $(shell uname -s)
UNAME_M  := $(shell uname -m)

# TARGET=native (default) or TARGET=rpi5 (Cortex-A76 ARMv8.2-A+dotprod+fp16)
TARGET   ?= native

CXXFLAGS := -std=c++20 -O3 -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math \
            -MMD -MP -Wall -Wextra -Wno-unused-parameter -Iinclude -Isrc -pthread
LDFLAGS  := -pthread -lm

ifeq ($(TARGET),rpi5)
  CXXFLAGS += -mcpu=cortex-a76 -march=armv8.2-a+dotprod+fp16 -DCT2N_TARGET_RPI5=1
else ifeq ($(UNAME_S),Darwin)
  # Restrict to ARMv8.2-A dotprod+fp16 so kernels match Cortex-A76 ISA on Raspberry Pi 5
  CXXFLAGS += -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),aarch64)
  CXXFLAGS += -mcpu=native
endif

ifdef DEBUG
  CXXFLAGS := -std=c++20 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Iinclude -Isrc -pthread
  LDFLAGS  := -pthread -lm -fsanitize=address,undefined
endif

BUILD_DIR := build

LIB_SRCS := \
	src/thread_pool.cpp \
	src/kernels_ref.cpp \
	src/kernels_neon.cpp \
	src/hf_loader.cpp \
	src/model.cpp \
	src/audio.cpp \
	src/tokenizer.cpp \
	src/encoder.cpp \
	src/decoder.cpp \
	src/align.cpp \
	src/ct2n.cpp

LIB_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(LIB_SRCS))
DEPS     := $(LIB_OBJS:.o=.d) $(BUILD_DIR)/main.d

.PHONY: all clean test bench

all: $(BUILD_DIR)/ct2n-cli

-include $(DEPS)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/ct2n-cli: $(LIB_OBJS) $(BUILD_DIR)/main.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_kernels: $(BUILD_DIR)/kernels_ref.o $(BUILD_DIR)/kernels_neon.o $(BUILD_DIR)/thread_pool.o tests/test_kernels.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/test_kernels
	./$(BUILD_DIR)/test_kernels

clean:
	rm -rf $(BUILD_DIR)
