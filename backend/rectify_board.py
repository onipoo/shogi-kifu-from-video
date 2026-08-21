import cv2
import numpy as np
import os
import argparse

# クリックされた座標を格納するリスト
points = []

def mouse_callback(event, x, y, flags, param):
    """
    マウスのクリックイベントを処理し、座標を記録する。
    """
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        # クリックした位置に印をつける
        cv2.circle(param['display_img'], (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Select 4 Corners (TL, TR, BR, BL)", param['display_img'])
        print(f"Clicked: ({x}, {y})")

def rectify_board(image_path, output_path, target_size=900):
    """
    4隅の座標をもとに、画像を正方形に補正して保存する。
    """
    global points
    points = [] # リセット

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    # 表示用にリサイズ（画面に収まらない場合を考慮）
    h, w = img.shape[:2]
    scale = 1.0
    if h > 800 or w > 1200:
        scale = min(800/h, 1200/w)
        display_img = cv2.resize(img, (int(w * scale), int(h * scale)))
    else:
        display_img = img.copy()

    params = {'display_img': display_img}

    cv2.namedWindow("Select 4 Corners (TL, TR, BR, BL)")
    cv2.setMouseCallback("Select 4 Corners (TL, TR, BR, BL)", mouse_callback, params)

    print("Click the 4 corners of the board in this order: Top-Left, Top-Right, Bottom-Right, Bottom-Left.")
    print("Press 'q' to quit.")

    while len(points) < 4:
        cv2.imshow("Select 4 Corners (TL, TR, BR, BL)", display_img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    # クリックされた座標を元の解像度にスケーリング
    src_pts = np.float32(points) / scale
    
    # 補正後の座標（正方形の4隅）
    dst_pts = np.float32([
        [0, 0],
        [target_size, 0],
        [target_size, target_size],
        [0, target_size]
    ])

    # 変換行列を取得し、透視変換（Perspective Transform）を実行
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    rectified_img = cv2.warpPerspective(img, matrix, (target_size, target_size))

    # 出力ディレクトリの作成
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, rectified_img)
    print(f"Successfully rectified and saved: {output_path}")

    # 座標をJSONとして保存 (次回以降の自動化のため)
    import json
    coords_path = "data/output/corners.json"
    with open(coords_path, "w") as f:
        json.dump(points, f)
    print(f"Corner coordinates saved to: {coords_path}")

    # 結果を表示
    # cv2.imshow("Rectified Image", rectified_img)
    # print("Press any key to close the rectified image.")
    # cv2.waitKey(500) # 自動で閉じるように短く設定
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rectify a Shogi board from an image by selecting 4 corners.")
    parser.add_argument("--input", type=str, required=True, help="Path to input image file")
    parser.add_argument("--output", type=str, default="data/output/rectified/board.jpg", help="Path to save rectified image")
    parser.add_argument("--size", type=int, default=900, help="Target size")
    parser.add_argument("--coords", type=str, help="Path to JSON file containing coordinates for automatic rectification")

    args = parser.parse_args()
    
    # もし座標ファイルが指定されていれば自動実行
    if args.coords and os.path.exists(args.coords):
        import json
        with open(args.coords, "r") as f:
            points = json.load(f)
        
        img = cv2.imread(args.input)
        h, w = img.shape[:2]
        # 以前保存した座標（表示サイズ基準）を元に戻す必要があるため
        # 簡易化のため rectify_board 内のロジックを少し整理
        # (ここでは一旦、手動指定を1回だけ行い、その後 process_game で座標を使い回す形にします)
    
    rectify_board(args.input, args.output, args.size)
