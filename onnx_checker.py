import onnx
onnx_model = onnx.load("/home/zadmin/Desktop/schueco-poc/android/app/src/main/assets/new_combined.onnx")
onnx.checker.check_model(onnx_model)
print("ONNX model is valid!")
