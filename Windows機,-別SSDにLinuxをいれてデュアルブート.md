1. usb に ubuntu 焼く
2. bios で選択して usb を起動
3. ubuntu を SSD に焼く
- 自身でパーティションを切らずにインストーラに任せると, このときにブートローダ がssd に焼かれない問題があった. この手順でインストーラでインストールを進めると, 最後に 「nvme0n0p0(←例. ubuntu入れようとしているのとは別のディスク)に書き込めない」という旨のエラーがでたので, 別のディスクに焼こうとしているのかも?   
これが, usb がさされている状態でないとbiosでssd選択してもubuntuが起動しない問題の原因になっていたようだった.
- 以下参考に, ubuntuインストール時に, efi パーティション+ルートパーティション の２つを作成することで問題解決した.  
[Ubuntu 18.04 インストール（UEFI） その2 - UEFIのPCにUbuntu 18.04をインストールする（パーティションの作成 〜 ブートローダーの設定）](https://kledgeb.blogspot.com/2018/04/ubuntu-1804-uefi-2-uefipcubuntu-1804.html)

4. はっきり覚えていないが, ubuntu起動後一度, boot-repair で "recommnended repair" の実行が必要だったかも
https://kledgeb.blogspot.com/2018/06/ubuntu-1804-146-boot-repair.html