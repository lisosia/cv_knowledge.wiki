# TensorFlow Lite メモ

## TFLite_Detection_PostProcess とは

### 概要 
TensorFlow Lite はカスタムオペレータ（C++実装）を導入することができる。  
TFLite_Detection_PostProcess は 公式で実装されているカスタムオペレータの一種。

### 実装箇所
- https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/detection_postprocess.cc 
- https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/register_ref.cc
- https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/register.cc

```
  AddCustom("TFLite_Detection_PostProcess",
            tflite::ops::custom::Register_DETECTION_POSTPROCESS());
```

### 使用例

TFLiteフォーマットとして保存する際に特殊な書き方をすることで、その部分をカスタムオペレータとできる模様
```
    return self._get_postprocess_fn(num_anchors,
                                    self._num_classes)(box_encodings,
                                                       class_predictions,
                                                       anchors)[::-1]
```

### 他のカスタムオペレータ追加例1: https://zenn.dev/pinto0309/articles/a0e40c2817f2ee

mediapipeリポジトリに実装された　max_pool_argmax　max_unpooling　transpose_conv_bias　オペレータを追加した TensorFlow Liteバイナリをビルドする記事  
max_pool_argmax.cc max_pool_argmax.h 等をtensorflow/tensorflow/lite/kernels/いかに追加しビルド対象に加えてビルドする

### 他のカスタムオペレータ追加例2 : [物体検出器 EfficientDet をブラウザで高速推論](https://tech-blog.optim.co.jp/entry/2020/06/12/130000)

"TFLite_Detection_PostProcess" を修正した TFLite_EfficientDet_PostProcess を実装している

> C++ による TFLite_EfficientDet_PostProcess の実装は、公式実装を見ながら移植していくだけです。以下のように実装しました。
> 1. 信頼度に対して Top-K を実行して処理対象を絞り込み、そのインデクスを保持する
> 2. 絞り込んだ信頼度をアドレスが連続になるように配置する (Gather)
> 3. 絞り込んだインデクスに対応する位置をデコードしつつ、アドレスが連続になるように配置する (Gather)
> 4. NMS で検出結果をまとめる
