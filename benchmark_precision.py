import torch
import torch.nn as nn
import onnxruntime as ort
import numpy as np
import time
import os
import onnx
from onnx import helper, TensorProto

print("Setting up benchmark: Generating dummy models...")

# 1. Create FP32 Dummy CNN
class DummyYolox(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in [32, 64, 128, 256, 256, 256]:
            layers.append(nn.Conv2d(in_channels, out_channels, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.SiLU())
            layers.append(nn.MaxPool2d(2, 2))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Conv2d(256, 85, 1)

    def forward(self, x):
        x = self.features(x)
        return self.head(x)

model = DummyYolox().eval()
dummy_input = torch.randn(1, 3, 640, 640)

fp32_path = "dummy_yolox_fp32.onnx"
torch.onnx.export(model, dummy_input, fp32_path, opset_version=14, input_names=['images'], output_names=['output'])

# 2. Create FP32 Model with FP16 Weights
fp32_fp16weights_path = "dummy_yolox_fp32_fp16weights.onnx"
model_fp32 = onnx.load(fp32_path)
new_initializers = []
cast_nodes = []

for tensor in list(model_fp32.graph.initializer):
    if tensor.data_type == TensorProto.FLOAT:
        fp32_array = np.frombuffer(tensor.raw_data, dtype=np.float32)
        fp16_array = fp32_array.astype(np.float16)
        
        # Create FP16 initializer
        new_name = tensor.name + "_fp16"
        new_tensor = helper.make_tensor(new_name, TensorProto.FLOAT16, tensor.dims, fp16_array.tobytes(), raw=True)
        new_initializers.append(new_tensor)
        
        # Create Cast node: FP16 -> FP32
        cast_node = helper.make_node(
            'Cast',
            inputs=[new_name],
            outputs=[tensor.name],
            to=TensorProto.FLOAT
        )
        cast_nodes.append(cast_node)
        
        # Remove old initializer
        model_fp32.graph.initializer.remove(tensor)

model_fp32.graph.initializer.extend(new_initializers)
model_fp32.graph.node.extend(cast_nodes)
onnx.save(model_fp32, fp32_fp16weights_path)

# 3. Create Full FP16 Model
fp16_path = "dummy_yolox_full_fp16.onnx"
model_fp16 = model.half()
dummy_input_fp16 = dummy_input.half()
torch.onnx.export(model_fp16, dummy_input_fp16, fp16_path, opset_version=14, input_names=['images'], output_names=['output'])

print(f"1. Pure FP32 Model Size: {os.path.getsize(fp32_path) / (1024*1024):.2f} MB")
print(f"2. FP32 Model (FP16 Weights) Size: {os.path.getsize(fp32_fp16weights_path) / (1024*1024):.2f} MB")
print(f"3. Full FP16 Model Size: {os.path.getsize(fp16_path) / (1024*1024):.2f} MB")

# Benchmark Function
def benchmark_model(model_path, name, input_type, iterations=50):
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 4
    
    sess = ort.InferenceSession(model_path, session_options, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    
    if input_type == "FP16":
        dummy_in = np.random.randn(1, 3, 640, 640).astype(np.float16)
    else:
        dummy_in = np.random.randn(1, 3, 640, 640).astype(np.float32)

    print(f"\n--- Benchmarking {name} ---")
    for _ in range(5):
        sess.run(None, {input_name: dummy_in})
        
    start_time = time.time()
    for _ in range(iterations):
        sess.run(None, {input_name: dummy_in})
    end_time = time.time()
    
    avg_time_ms = ((end_time - start_time) / iterations) * 1000
    print(f"Avg Time per Inference: {avg_time_ms:.2f} ms")
    return avg_time_ms

avg_fp32 = benchmark_model(fp32_path, "1. Pure FP32 Model", "FP32")
avg_fp32_fp16w = benchmark_model(fp32_fp16weights_path, "2. FP32 Model with FP16 Weights", "FP32")
avg_full_fp16 = benchmark_model(fp16_path, "3. Pure FP16 Model", "FP16")

print("\n--- Summary CPU ---")
print(f"Pure FP32: {avg_fp32:.2f} ms")
print(f"FP32 (FP16 Weights): {avg_fp32_fp16w:.2f} ms")
print(f"Pure FP16: {avg_full_fp16:.2f} ms")


