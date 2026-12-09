# Go parameters
GOCMD=go
GOBUILD=$(GOCMD) build
GOCLEAN=$(GOCMD) clean
GOTEST=$(GOCMD) test
GOGET=$(GOCMD) get
BINARY_NAME=vexel
METAL_TAGS=-tags metal

# On macOS, detect an Xcode vs. CommandLineTools SDK mismatch (e.g. Xcode 26.x
# selected on macOS 27+ where CLT's MacOSX.sdk uses arm64e.x1-macos that older
# Xcode ld/tapi cannot parse) and fall back to CommandLineTools when neither
# DEVELOPER_DIR nor SDKROOT is explicitly set.
ifeq ($(shell uname -s),Darwin)
ifndef DEVELOPER_DIR
ifndef SDKROOT
_XCODE_DEV_DIR := $(shell xcode-select -p 2>/dev/null)
_XCRUN_SDK_PATH := $(shell xcrun --show-sdk-path 2>/dev/null)
ifneq ($(findstring /Library/Developer/CommandLineTools,$(_XCRUN_SDK_PATH)),)
ifeq ($(findstring /Library/Developer/CommandLineTools,$(_XCODE_DEV_DIR)),)
ifneq ($(wildcard /Library/Developer/CommandLineTools/usr/bin/clang),)
export DEVELOPER_DIR := /Library/Developer/CommandLineTools
endif
endif
endif
endif
endif
endif

# Default target
all: test build

# Build the unified vexel binary (requires Metal on macOS)
build:
	CGO_ENABLED=1 $(GOBUILD) $(METAL_TAGS) -o $(BINARY_NAME) ./inference/cmd/vexel/

# Build all packages (including non-Metal)
build-all:
	$(GOBUILD) -v ./...

# Run all tests
test:
	$(GOTEST) -v ./...

# Run tests with Metal backend
test-metal:
	CGO_ENABLED=1 $(GOTEST) $(METAL_TAGS) -v ./...

# Clean build artifacts
clean:
	$(GOCLEAN)
	rm -f $(BINARY_NAME)

# Install dependencies
deps:
	$(GOGET) ./...

# Format code
fmt:
	$(GOCMD) fmt ./...

# Run vet
vet:
	$(GOCMD) vet ./...

# Vet with Metal tags
vet-metal:
	CGO_ENABLED=1 $(GOCMD) vet $(METAL_TAGS) ./...

# Run linting (assumes golangci-lint is installed)
lint:
	golangci-lint run

# Generate coverage report
coverage:
	$(GOTEST) -coverprofile=coverage.out ./...
	$(GOCMD) tool cover -html=coverage.out -o coverage.html

.PHONY: all build build-all test test-metal clean deps fmt vet vet-metal lint coverage
