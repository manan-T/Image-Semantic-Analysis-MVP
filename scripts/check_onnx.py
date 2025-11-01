import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("exports/model.onnx", providers=["CPUExecutionProvider"])
x = np.random.randn(1, 3, 384, 384).astype("float32")
(y,) = sess.run(None, {"images": x})
print("ONNX ok | in:", x.shape, "out:", y.shape)
