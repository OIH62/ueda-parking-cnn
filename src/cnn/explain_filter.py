"""낮 사진에서 YOLOX의 첫 합성곱 값을 검산한다."""

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from .detector import MODEL, ROOT, prepare_input


# 입력의 3×3 영역에 필터를 곱해 더하고 편향을 더한다.
def convolve_at(features, kernel, bias, y, x):
    patch = features[:, y - 1:y + 2, x - 1:x + 2]
    return (patch * kernel).sum() + bias


# 낮 사진에서 직접 계산한 첫 합성곱 값과 모델이 낸 값을 비교한다.
def main():
    with Image.open(ROOT / "data/ueda-history/day.jpg") as photo:
        tensor, _ = prepare_input(photo.convert("RGB"), (0, 0, *photo.size))

    model = onnx.shape_inference.infer_shapes(onnx.load(MODEL))
    conv = next(node for node in model.graph.node if node.op_type == "Conv")
    weights = {value.name: value for value in model.graph.initializer}
    kernels = onnx.numpy_helper.to_array(weights[conv.input[1]])
    biases = onnx.numpy_helper.to_array(weights[conv.input[2]])

    input_name = model.graph.input[0].name
    outputs = [conv.input[0], conv.output[0]]
    prefix = onnx.utils.Extractor(model).extract_model([input_name], outputs)
    session = ort.InferenceSession(prefix.SerializeToString(), providers=["CPUExecutionProvider"])
    features, result = session.run(outputs, {input_name: tensor})

    y, x = 100, 100
    manual = convolve_at(features[0], kernels[0], biases[0], y, x)
    actual = result[0, 0, y, x]
    print(f"첫 필터 (y={y}, x={x})  직접 계산 {manual:.6f}  ONNX {actual:.6f}")
    np.testing.assert_allclose(manual, actual, rtol=1e-5, atol=1e-5)
    print("두 계산이 허용 오차 안에서 일치합니다.")


if __name__ == "__main__":
    main()
