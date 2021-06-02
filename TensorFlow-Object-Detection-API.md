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

for normal
```
import sys
saved_model_dir = sys.argv[1]

import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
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