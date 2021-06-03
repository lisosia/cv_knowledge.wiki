TensorFlow環境構築 @ Ubuntu20.04

参考記事 https://qiita.com/konzo_/items/a6f2e8818e5e8fcdb896　
参考記事 https://qiita.com/chin_self_driving_car/items/f00af2dbd022b65c9068  
こちらも見ても良いかも https://www.tensorflow.org/install/gpu?hl=ja

以下は tf 2.4 を docker で動かせるようにした際の手順.

---

TF Versionは、Nvidia Driver Version, CUDA versionの制約があるので、
そこに注意するのが大切。
以下手順にすれば良い。

1. 使いたい tf ver を決める
2. [テスト済みのビルド設定](https://www.tensorflow.org/install/source?hl=ja#gpu_support_2) で tf vers に対応する cuda ver を調べる. XX.Y の Yの桁まで重要.
3. [Table 3. CUDA Toolkit and Corresponding Driver Versions](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) を見て、cuda version に対応する driver を特定する。最新のを入れるより、ピッタリものを入れるほうが無難だと思われる(例えばCUDA 11.0だったら Driver 450.X。バグが治っていることがあったのでXは大きいほうがよい)  
※Driver Versionは 400系/450系/455系/460系/... と大別される
4. apt で目的の driver ver をいれる. 以下の例は455.Xを入れたい場合
```
# nvidia-*-440 など, 今あるものを削除
apt purge nvidia*
apt purge libnvidia*
apt autoremove
apt install nvidia-driver-455
```
5. 以下どちらかで tf を導入  
a. docker使用. apt install nvidia-docker2; #dockerリスタート等 ;docker pull tensorflow/tensorflow:2.4.0-gpu など docker image を pull し使用. docker 使用時は host に cuda不要のはず  
b. host に cuda をいれて、host に tf をインストール ※未検証


