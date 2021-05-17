## リンク

[How to Choose the Right Deep Learning Framework for Your Deployment: A Guide](https://medium.com/trueface-ai/deep-learning-framework-benchmarks-cpu-inference-speed-and-memory-usage-9cc58f5dd220)

## ONNX Runtime

[Summary of supported Execution Providers](https://www.onnxruntime.ai/docs/reference/execution-providers/#summary-of-supported-execution-providers)

- TensorRT, OpenVINOなど

- quantization あるっぽい https://www.onnxruntime.ai/docs/how-to/quantization.html#quantization-api

- TensorRT FP16, INT8 https://www.onnxruntime.ai/docs/reference/execution-providers/TensorRT-ExecutionProvider.html#configuration-options

- INT8はcalibrataionが必要. (TensorRTでのcalibrationのやり方を知らないが)
> ORT_TENSORRT_INT8_CALIBRATION_TABLE_NAME: Specify INT8 calibration table file name. By default the name is “INT8_calibration_table”.
