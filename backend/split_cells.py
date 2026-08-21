import cv2
import numpy as np
import os
import argparse

def split_cells(image_path, output_dir, grid_size=9):
    """
    補正済みの正方形画像を 9x9 のマス目に分割して保存する。
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    h, w = img.shape[:2]
    cell_h = h // grid_size
    cell_w = w // grid_size

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Splitting image into {grid_size}x{grid_size} cells...")

    for row in range(grid_size):
        for col in range(grid_size):
            # マスの座標を計算
            y1 = row * cell_h
            y2 = (row + 1) * cell_h
            x1 = col * cell_w
            x2 = (col + 1) * cell_w

            cell_img = img[y1:y2, x1:x2]
            
            # ファイル名を決定 (例: cell_11.jpg, cell_12.jpg, ...)
            # 将棋の符号に合わせて 1-9 で保存
            shogi_col = 9 - col
            shogi_row = row + 1
            filename = f"cell_{shogi_col}{shogi_row}.jpg"
            
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, cell_img)

    print(f"Finished splitting. Cells saved to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split a rectified Shogi board into 81 cells.")
    parser.add_argument("--input", type=str, default="data/output/rectified/board.jpg", help="Path to rectified board image")
    parser.add_argument("--output", type=str, default="data/output/cells", help="Directory to save cell images")

    args = parser.parse_args()
    split_cells(args.input, args.output)
