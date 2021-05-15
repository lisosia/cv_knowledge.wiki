
# カスタムオペレータ TFLite_Detection_PostProcess とは

### 概要 
TensorFlow Lite はカスタムオペレータ（C++実装）を導入することができる。  
TFLite_Detection_PostProcess は 公式で実装されているカスタムオペレータの一種。

ドキュメントは https://www.tensorflow.org/lite/guide/ops_custom?hl=ja にあるが、  
いつも通り理解に苦しむ内容なので、下記内容をすべて読んだ後に読むべし。

### 実装箇所
- https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/detection_postprocess.cc 
- https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/register_ref.cc
- https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/kernels/register.cc

```
  AddCustom("TFLite_Detection_PostProcess",
            tflite::ops::custom::Register_DETECTION_POSTPROCESS());
```

### 使用例

object detection API において [tfliteフォーマットのモデルをexportしている例](https://github.com/tensorflow/models/blob/6d6cd4ac610c9c2fc679fca4f795ab2587e8674a/research/object_detection/export_tflite_graph_lib_tf2.py#L136)

TFLiteフォーマットとして保存する際に特殊な書き方をすることで、その部分をカスタムオペレータとできる模様

class SSDModule にて @tf.function inference_fn() を定義。その中で特殊な書き方をしている
( experimental_implements については [doc](https://www.tensorflow.org/api_docs/python/tf/function#args_1) があるがこれだけ読んで理解するのは無理だろう)
  
その後 SSDModule#inference_fn.get_concrete_function(...) をエクスポート

```
class SSDModule(tf.Module):
  // 略
  @tf.function
  def inference_fn(self, image):
    // 前半部分の略式コード:
    // box_encoddings, class_predictions = xxx(image) // 推論本体
    // num_anchors, anchors = yyy() // アンカー用意
    return self._get_postprocess_fn(num_anchors,
                                    self._num_classes)(box_encodings,
                                                       class_predictions,
                                                       anchors)[::-1]

  detection_module = SSDModule(pipeline_config, detection_model,
                                 max_detections, use_regular_nms)

  concrete_function = detection_module.inference_fn.get_concrete_function(
      tf.TensorSpec(
          shape=detection_module.input_shape(), dtype=tf.float32, name='input'))

  # Export SavedModel.
  tf.saved_model.save(
      detection_module,
      output_saved_model_directory,
      signatures=concrete_function)
```

```
  def postprocess_implements_signature(self):
    """Returns tf.implements signature for MLIR legalization of TFLite NMS."""
    implements_signature = [
        'name: "%s"' % _DETECTION_POSTPROCESS_FUNC,
        'attr { key: "max_detections" value { i: %d } }' % self._max_detections,
        'attr { key: "max_classes_per_detection" value { i: %d } }' %
        _MAX_CLASSES_PER_DETECTION,
        'attr { key: "use_regular_nms" value { b: %s } }' %
        str(self._use_regular_nms).lower(),
        'attr { key: "nms_score_threshold" value { f: %f } }' %
        self._nms_score_threshold,
        'attr { key: "nms_iou_threshold" value { f: %f } }' %
        self._nms_iou_threshold,
        'attr { key: "y_scale" value { f: %f } }' %
        self._scale_values['y_scale'],
        'attr { key: "x_scale" value { f: %f } }' %
        self._scale_values['x_scale'],
        'attr { key: "h_scale" value { f: %f } }' %
        self._scale_values['h_scale'],
        'attr { key: "w_scale" value { f: %f } }' %
        self._scale_values['w_scale'],
        'attr { key: "num_classes" value { i: %d } }' % self._num_classes
    ]
    implements_signature = ' '.join(implements_signature)
    return implements_signature

  def _get_postprocess_fn(self, num_anchors, num_classes):
    # There is no TF equivalent for TFLite's custom post-processing op.
    # So we add an 'empty' composite function here, that is legalized to the
    # custom op with MLIR.
    @tf.function(
        experimental_implements=self.postprocess_implements_signature())
    # pylint: disable=g-unused-argument,unused-argument
    def dummy_post_processing(box_encodings, class_predictions, anchors):
      boxes = tf.constant(0.0, dtype=tf.float32, name='boxes')
      scores = tf.constant(0.0, dtype=tf.float32, name='scores')
      classes = tf.constant(0.0, dtype=tf.float32, name='classes')
      num_detections = tf.constant(0.0, dtype=tf.float32, name='num_detections')
      return boxes, classes, scores, num_detections

    return dummy_post_processing
```

### 他のカスタムオペレータ追加例1

[Add a custom OP to the TFLite runtime to build the whl installer](https://zenn.dev/pinto0309/articles/a0e40c2817f2ee)

mediapipeリポジトリに実装された　max_pool_argmax　max_unpooling　transpose_conv_bias　オペレータを追加した TensorFlow Liteバイナリをビルドする記事  
max_pool_argmax.cc max_pool_argmax.h 等をtensorflow/tensorflow/lite/kernels/いかに追加しビルド対象に加えてビルドする

### 他のカスタムオペレータ追加例2

[物体検出器 EfficientDet をブラウザで高速推論](https://tech-blog.optim.co.jp/entry/2020/06/12/130000)

"TFLite_Detection_PostProcess" を修正した TFLite_EfficientDet_PostProcess を実装している

> C++ による TFLite_EfficientDet_PostProcess の実装は、公式実装を見ながら移植していくだけです。以下のように実装しました。
> 1. 信頼度に対して Top-K を実行して処理対象を絞り込み、そのインデクスを保持する
> 2. 絞り込んだ信頼度をアドレスが連続になるように配置する (Gather)
> 3. 絞り込んだインデクスに対応する位置をデコードしつつ、アドレスが連続になるように配置する (Gather)
> 4. NMS で検出結果をまとめる
