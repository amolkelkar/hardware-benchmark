"""
File for Hardware benchmarking
"""

import time
import os
import tempfile
import platform
import multiprocessing
import math

# Try to import torch for GPU benchmarking
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

def print_header(title):
    print(f"\n{'-'*10} {title} {'-'*10}")

def get_system_info():
    print_header("SYSTEM INFO")
    print(f"OS:        {platform.system()} {platform.release()}")
    print(f"Machine:   {platform.machine()}")
    print(f"Processor: {platform.processor()}")
    print(f"CPU Cores: {multiprocessing.cpu_count()} (Logical)")
    
    if HAS_TORCH:
        if torch.cuda.is_available():
            print(f"GPU:       {torch.cuda.get_device_name(0)} (CUDA/NVIDIA)")
        elif torch.backends.mps.is_available():
            print("GPU:       Apple Silicon GPU (MPS)")
        else:
            print("GPU:       No compatible GPU found by PyTorch. Using CPU fallback.")
    else:
        print("GPU:       PyTorch not installed. Skipping GPU detection.")

def cpu_benchmark(target=5 * 10**6):
    print_header("CPU BENCHMARK")
    print(f"Calculating square roots up to {target}...")
    
    start_time = time.perf_counter()
    # Intensive math operation
    results = [math.sqrt(i) for i in range(1, target)]
    end_time = time.perf_counter()
    
    duration = end_time - start_time
    print(f"CPU Time: {duration:.4f} seconds")
    return duration

def memory_benchmark(size_mb=1024):
    print_header("MEMORY (RAM) BENCHMARK")
    print(f"Allocating and writing {size_mb} MB of data in memory...")
    
    start_time = time.perf_counter()
    # Allocate a large list of integers
    # 1 integer is roughly 28 bytes in python, adjusting to hit ~size_mb
    elements = int((size_mb * 1024 * 1024) / 28)
    data = [0] * elements
    
    # Write operation
    for i in range(0, elements, 1000): # Modify periodically
        data[i] = 1
        
    end_time = time.perf_counter()
    duration = end_time - start_time
    print(f"Memory Allocation & Write Time: {duration:.4f} seconds")
    del data # Free up memory
    return duration

def disk_io_benchmark(file_size_mb=500):
    print_header("DISK I/O BENCHMARK (SSD vs HDD Test)")
    print(f"Testing sequential Write/Read speeds using a {file_size_mb} MB file...")
    
    temp_dir = tempfile.gettempdir()
    test_file = os.path.join(temp_dir, "disk_benchmark_test.tmp")
    data_chunk = os.urandom(1024 * 1024) # 1 MB chunk of random bytes
    
    # Write Test
    start_time = time.perf_counter()
    with open(test_file, "wb") as f:
        for _ in range(file_size_mb):
            f.write(data_chunk)
    write_time = time.perf_counter() - start_time
    write_speed = file_size_mb / write_time
    
    # Read Test
    start_time = time.perf_counter()
    with open(test_file, "rb") as f:
        while f.read(1024 * 1024): # Read 1MB at a time
            pass
    read_time = time.perf_counter() - start_time
    read_speed = file_size_mb / read_time
    
    # Cleanup
    os.remove(test_file)
    
    print(f"Write Speed: {write_speed:.2f} MB/s")
    print(f"Read Speed:  {read_speed:.2f} MB/s")

def gpu_benchmark(matrix_size=10000):
    print_header("GPU BENCHMARK")
    if not HAS_TORCH:
        print("PyTorch is not installed. Run 'pip install torch' to enable GPU testing.")
        return

    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda") # NVIDIA
    elif torch.backends.mps.is_available():
        device = torch.device("mps") # Apple Silicon
        
    if device.type == "cpu":
        print("No hardware acceleration detected. Skipping GPU test.")
        return

    print(f"Running matrix multiplication ({matrix_size}x{matrix_size}) on {device.type.upper()}...")
    
    # Create large matrices on the GPU
    a = torch.rand(matrix_size, matrix_size, device=device)
    b = torch.rand(matrix_size, matrix_size, device=device)
    
    # Warm-up (Important for GPUs as initial allocation takes time)
    torch.matmul(a, b)
    if device.type == "cuda":
        torch.cuda.synchronize()
        
    # Actual Benchmark
    start_time = time.perf_counter()
    c = torch.matmul(a, b)
    if device.type == "cuda":
        torch.cuda.synchronize() # Wait for GPU to finish
        
    end_time = time.perf_counter()
    duration = end_time - start_time
    print(f"GPU Math Time: {duration:.4f} seconds")
    del a, b, c
    
if __name__ == "__main__":
    print("Starting Hardware Benchmark Suite...")
    get_system_info()
    cpu_benchmark()
    memory_benchmark()
    disk_io_benchmark()
    gpu_benchmark()
    print("\nBenchmark Complete!")