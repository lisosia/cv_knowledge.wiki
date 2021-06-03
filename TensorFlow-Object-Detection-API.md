Object Detection API
https://github.com/tensorflow/models/tree/master/research/object_detection

検証 ver 0c9253b4a0b34935cf78bd13e6520bbeee2f5f92

host env
- nvidia driver 450.119.03
```
apt purge nvidia-driver-440
apt purge nvidia*
apt autoremove
apt install nvidia-driver-450
```
- cuda 11.0. install by `apt install nvidia-driver-450`

# centernet to tflite

### 1. tf2 docker build
rewrite Dockerfile `2.2.0 -> 2.4.1-gpu` and then build
```
docker build -f research/object_detection/dockerfiles/tf2/Dockerfile -t od .
```
### 2. fix docker container 

pip3 uninstall tensorflow==2.5.0 ( duplicate with tensorflow-gpu )

sudo docker exec -u root od_api apt-get install -y libgl1-mesa-dev

export時のエラー解消(参考https://qiita.com/Hiroki-Fujimoto/items/b078bfb680fb710c38c1)  
pip3 uninstall h5py
pip3 install h5py==2.10.0

### 3. donwload CenterNet MobileNetV2 FPN 512x512 from https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md

tflite model の他に saved_model, pipeline.config、checkpoint を含む

### 4. modify code in /home/tensorflow/.local/lib/python3.6/site-packages/object_detection/export_tflite_graph_lib_tf2.py

class CenterNetModule の inference_fn() を修正。
exported model がpostprocessを含まないようにする。
https://github.com/tensorflow/models/blob/master/research/object_detection/meta_architectures/center_net_meta_arch.py の postprocess()関数を参考に修正。

```
    prediction_dict = self._model.predict(image, None)
    ### RETURN HERE, ADDED ###
    return (prediction_dict["object_center"],
            prediction_dict["box/scale"],
            prediction_dict["box/offset"])

```
### 5. modify config

delete (keypoint系のaugなので一応消す. 不要かも)
```
data_augmentation_options {
  random_horizontal_flip {
  }
}
```
modify to use fixed_shapre_resizer
```
    image_resizer {
      fixed_shape_resizer {
        height: 512
        width: 512
      }
    }
```
### 6. export_tflite_graph_lib.py <options>
```
python3 export_tflite_graph_tf2.py --nocenternet_include_keypoints --keypoint_label_map_path $P/label_map.txt --output_directory outdir --pipeline_config_path $P/pipeline.config --trained_checkpoint_dir $P/checkpoint/
```

### 7. export tflite model (this is same as typical procedure)
reference https://www.tensorflow.org/lite/performance/post_training_quantization?hl=ja

for normal
```
import sys
saved_model_dir = sys.argv[1]

import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
# converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quant_model = converter.convert()

with open("a.tflite", "wb") as f:
    f.write(tflite_quant_model)
```
for full quant
```
import sys
saved_model_dir = sys.argv[1]

import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

import cv2
import numpy as np
i = cv2.imread("/host_home/in.jpg")
i = cv2.resize(i, (512,512))
i = np.array(i, dtype=np.float32)  # / 128 - 1.0
def representative_dataset_gen():
  for _ in range(1):
    yield [i]

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset_gen

tflite_quant_model = converter.convert()

with open("a.tflite", "wb") as f:
    f.write(tflite_quant_model)

```

---

以下メモ

benckmark_model バイナリでベンチマーク

```
# 量子化なしモデル centernet-512
==============Summary of All Runs w/ Different Performance Options==============
cpu w/ 4 threads (xnnpack): count=50 first=35016 curr=34532 min=34362 max=36808 avg=35320.2 std=706
cpu w/ 2 threads (xnnpack): count=50 first=55263 curr=54239 min=53375 max=61278 avg=55636.5 std=1808
cpu w/ 1 threads (xnnpack): count=50 first=97311 curr=93708 min=91907 max=97311 avg=93288.5 std=1305
          cpu w/ 4 threads: count=50 first=1220575 curr=1316147 min=1218909 max=1393287 avg=1.28101e+06 std=52742
          cpu w/ 2 threads: count=50 first=2364444 curr=2342058 min=2315876 max=2427485 avg=2.36269e+06 std=30547
          cpu w/ 1 threads: count=33 first=4574612 curr=4710048 min=4571254 max=4724631 avg=4.62886e+06 std=40813
               gpu-default: count=33 first=4634984 curr=4578466 min=4571416 max=4739880 avg=4.63061e+06 std=35466

# 量子化
==============Summary of All Runs w/ Different Performance Options==============
cpu w/ 4 threads (xnnpack): count=50 first=1303811 curr=1394895 min=1303213 max=1549460 avg=1.41305e+06 std=53497
cpu w/ 2 threads (xnnpack): count=50 first=2489959 curr=2495503 min=2481272 max=2597536 avg=2.5322e+06 std=33391
cpu w/ 1 threads (xnnpack): count=31 first=4929642 curr=5086501 min=4899967 max=5092619 avg=4.97023e+06 std=66207
          cpu w/ 4 threads: count=50 first=1283003 curr=1410736 min=1281193 max=1439219 avg=1.33212e+06 std=58438
          cpu w/ 2 threads: count=50 first=2594396 curr=2580371 min=2560113 max=2668763 avg=2.57819e+06 std=19768
          cpu w/ 1 threads: count=30 first=5019733 curr=5080499 min=4903670 max=5105044 avg=5.0009e+06 std=60454
               gpu-default: count=30 first=5045491 curr=4912109 min=4912109 max=5176342 avg=5.02367e+06 std=54849
```

--- 

- [ここ](https://software.intel.com/content/www/us/en/develop/articles/intel-optimization-for-tensorflow-installation-guide.html#inpage-nav-6) からとべるdockerで推論してみた => 同じく遅い

同じような結果. "Intel Containers at docker.com" 2.4.0-mkl 2.4.0-ubuntu-20.04

- 原因らしきもの

- INT8はx86ように最適化されていない. ただXNNPACK有効なら、ついでで float演算ははやくなっている、とのこと
https://github.com/tensorflow/tensorflow/issues/40183#issuecomment-641754983

> My suggestion for all is to run the tflite model on arm platform since that's what tflite models are optimized for. If you are benchmarking a tflite model against a CPU graph model is not ideal.

> TFLite on x86 CPUs may not have been fully optimized for quantized models. But w/ XNNPACK delegate, as mentioned in #40183 (comment), will deliver significant x86 performance improvements for float models.

- Ruy有効化でx86ではやくなるかも https://github.com/tensorflow/tensorflow/issues/40183#issuecomment-641973106

- というかそもそもアーキ的に、int演算は早くないらしい, 2018/8/ 情報
https://github.com/tensorflow/tensorflow/issues/21698#issuecomment-414764709
This is likely because quantized int requires an arm neon to be faster than float. On a PC (which is what I assume you are running on, float is likely better). This is because quantized int relies on special instructions that have not been emphasized on intel x86_64.