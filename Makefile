SRC = flame/csrc
BUILD = build
TARGET = flame/libtensor.so

CXX = g++
CXXFLAGS = -std=c++11 -O2 -fPIC

ifneq ($(shell which nvcc 2>/dev/null),)
NVCC = nvcc
CUDALIBS = -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcudart -lcuda
OBJS = $(BUILD)/tensor.o $(BUILD)/cpu.o $(BUILD)/cuda.cu.o $(BUILD)/distributed.o

$(TARGET): $(OBJS)
	$(NVCC) --shared -o $@ $^ $(CUDALIBS) -lmpi_cxx -lnccl -lmpi

$(BUILD)/cuda.cu.o: $(SRC)/cuda.cu | $(BUILD)
	$(NVCC) -std=c++11 -arch=sm_75 -Xcompiler -fPIC -c $< -o $@

$(BUILD)/distributed.o: $(SRC)/distributed.cpp | $(BUILD)
	mpicc -std=c++11 -fPIC -c $< -o $@ $(CUDALIBS)

$(BUILD)/%.o: $(SRC)/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@ $(CUDALIBS)
else
OBJS = $(BUILD)/tensor.o $(BUILD)/cpu.o $(BUILD)/nocuda.o

$(TARGET): $(OBJS)
	$(CXX) -shared -o $@ $^

$(BUILD)/nocuda.o: $(SRC)/nocuda/nocuda.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(SRC)/nocuda -c $< -o $@

$(BUILD)/%.o: $(SRC)/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(SRC)/nocuda -c $< -o $@
endif

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD) $(TARGET)
