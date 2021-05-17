## リンク

[How to Choose the Right Deep Learning Framework for Your Deployment: A Guide](https://medium.com/trueface-ai/deep-learning-framework-benchmarks-cpu-inference-speed-and-memory-usage-9cc58f5dd220)

## ONNX Runtime

- [Summary of supported Execution Providers](https://www.onnxruntime.ai/docs/reference/execution-providers/#summary-of-supported-execution-providers)

TensorRT, OpenVINOなどがある

- quantization あるっぽい https://www.onnxruntime.ai/docs/how-to/quantization.html#quantization-api https://www.onnxruntime.ai/docs/how-to/quantization.html

- TensorRT FP16, INT8 https://www.onnxruntime.ai/docs/reference/execution-providers/TensorRT-ExecutionProvider.html#configuration-options

- INT8はcalibrataionが必要. 
TensorRTのcalib tableとonnxruntime方式のcalibration両方あるらしい (TensorRTでのcalibrationのやり方を知らないが)
> ORT_TENSORRT_INT8_CALIBRATION_TABLE_NAME: Specify INT8 calibration table file name. By default the name is “INT8_calibration_table”.  
> ORT_TENSORRT_INT8_USE_NATIVE_CALIBRATION_TABLE: Select what calibration table is used. If 1, native TensorRT generated calibration table is used; if 0, ONNXRUNTIME tool generated calibration table is used. Default value: 0. **Note: Please copy up-to-date calibration table file to
