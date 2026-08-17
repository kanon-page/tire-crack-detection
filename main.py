import cv2
import numpy as np
import os


# 画像が入っているフォルダ
folder = "Tire_Texture_Recognition"

# 閾値→エッジ密度がこの値より大きければ異常と判定
# 実験結果から0.10が正常・異常を分ける適切な値と判断した
#実験の結果とははじめに一枚ずつの閾値を確認することでだした。
kijun= 0.10

correct = 0  # 正解数
total = 0    # 総画像数

for filename in os.listdir(folder):
    if filename.endswith(".jpg"):

        # 画像を読み込む
        img = cv2.imread(os.path.join(folder, filename))

        # 画像サイズがバラバラなので256×256に統一する
        img = cv2.resize(img, (256, 256))

        # グレースケールに変換色情報を除いて明るさだけにする
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # ヒストグラム平坦化で画像全体の明るさを統一する
        # 照明条件が違う画像でも同じ基準で比較できるようになる
        equalized = cv2.equalizeHist(gray)

        # ガウシアンブラーでノイズを除去する
        blur = cv2.GaussianBlur(equalized, (5, 5), 0)

        # Cannyエッジ検出でひびのエッジを検出する
        edges = cv2.Canny(blur, 100, 200)

        # エッジの密度を計算する（エッジのピクセル数 ÷ 総ピクセル数）
        density = np.sum(edges > 0) / (256 * 256)

        # 閾値と比較して正常・異常を判定する
        if density > kijun:
            result = "異常"
        else:
            result = "正常"

        # ファイル名から正解ラベルを決める
        if "Cracked" in filename:
            label = "異常"
        else:
            label = "正常"

        # 判定が正解かチェックする
        if result == label:
            correct += 1
        total += 1

        print(f"{filename}: スコア={density:.4f} 判定={result} 正解={label} {'✅' if result == label else '❌'}")

# 正解率を表示する
print(f"\n正解率: {correct}/{total} = {correct/total*100:.1f}%")
