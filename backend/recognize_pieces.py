# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
import argparse
import json
import shutil

def load_templates_individual(template_dir):
    templates = []
    if not os.path.exists(template_dir): return templates
    for f in os.listdir(template_dir):
        if f.endswith(".jpg") and "_" in f:
            name_part = f.replace(".jpg", "")
            parts = name_part.rsplit("_", 1)
            img = cv2.imread(os.path.join(template_dir, f), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                templates.append({"type": parts[0], "img": img, "pos": parts[1]})
    return templates

def is_empty_physical(crop, empty_level):
    _, thresh = cv2.threshold(crop, max(10, empty_level - 40), 255, cv2.THRESH_BINARY_INV)
    return np.sum(thresh == 255) < 50

def calibrate_ultimate_individual(cell_dir, template_dir):
    if os.path.exists(template_dir): shutil.rmtree(template_dir)
    os.makedirs(template_dir)
    brightness_values = []
    for r in [4, 5, 6]:
        for c in range(1, 10):
            path = os.path.join(cell_dir, f"cell_{c}{r}.jpg")
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                brightness_values.append(np.mean(img[int(img.shape[0]*0.2):int(img.shape[0]*0.8), int(img.shape[1]*0.2):int(img.shape[1]*0.8)]))
    empty_level = np.mean(brightness_values) if brightness_values else 200
    with open(os.path.join(template_dir, "config.txt"), "w") as f: f.write(str(empty_level))
    
    # 初期配置（平手）の駒種を記憶
    initial_mapping = {
        "11":"g_ky", "21":"g_ke", "31":"g_gi", "41":"g_ki", "51":"g_ou", "61":"g_ki", "71":"g_gi", "81":"g_ke", "91":"g_ky",
        # 後手は先手の180度回転なので、飛は8二・角は2二（逆にすると飛と角の
        # テンプレートが入れ替わる。平手は飛角以外が左右対称なので他は影響しない）
        "82":"g_hi", "22":"g_ka",
        "13":"g_hu", "23":"g_hu", "33":"g_hu", "43":"g_hu", "53":"g_hu", "63":"g_hu", "73":"g_hu", "83":"g_hu", "93":"g_hu",
        "17":"hu", "27":"hu", "37":"hu", "47":"hu", "57":"hu", "67":"hu", "77":"hu", "87":"hu", "97":"hu",
        "28":"hi", "88":"ka",
        "19":"ky", "29":"ke", "39":"gi", "49":"ki", "59":"gy", "69":"ki", "79":"gi", "89":"ke", "99":"ky"
    }
    for pos, p_type in initial_mapping.items():
        path = os.path.join(cell_dir, f"cell_{pos}.jpg")
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            crop = img[int(img.shape[0]*0.1):int(img.shape[0]*0.9), int(img.shape[1]*0.1):int(img.shape[1]*0.9)]
            cv2.imwrite(os.path.join(template_dir, f"{p_type}_{pos}.jpg"), crop)

def recognize_pieces(cell_dir, template_dir, calibrate=False, output_json=None, prev_board_json=None):
    if calibrate: calibrate_ultimate_individual(cell_dir, template_dir)
    
    templates = load_templates_individual(template_dir)
    with open(os.path.join(template_dir, "config.txt"), "r") as f: empty_level = float(f.read())

    # --- 重要：前回の盤面をベースにする ---
    if prev_board_json and os.path.exists(prev_board_json):
        with open(prev_board_json, "r") as f: board_result = json.load(f)
    else:
        # 初回（平手）
        board_result = [["" for _ in range(9)] for _ in range(9)]
        initial_mapping = {
            "11":"^ky", "21":"^ke", "31":"^gi", "41":"^ki", "51":"^ou", "61":"^ki", "71":"^gi", "81":"^ke", "91":"^ky",
            "22":"^hi", "82":"^ka",
            "13":"^hu", "23":"^hu", "33":"^hu", "43":"^hu", "53":"^hu", "63":"^hu", "73":"^hu", "83":"^hu", "93":"^hu",
            "17":"hu", "27":"hu", "37":"hu", "47":"hu", "57":"hu", "67":"hu", "77":"hu", "87":"hu", "97":"hu",
            "28":"hi", "88":"ka",
            "19":"ky", "29":"ke", "39":"gi", "49":"ki", "59":"gy", "69":"ki", "79":"gi", "89":"ke", "99":"ky"
        }
        for r in range(1, 10):
            for c in range(1, 10):
                board_result[r-1][9-c] = initial_mapping.get(f"{c}{r}", "empty")

    if calibrate:
        # 初回学習時は現状をそのまま出力
        pass 
    else:
        # --- 一手限定・差分更新ロジック ---
        diffs = []
        for r in range(9):
            for c in range(9):
                col, row = 9-c, r+1
                path = os.path.join(cell_dir, f"cell_{col}{row}.jpg")
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                crop = img[int(img.shape[0]*0.1):int(img.shape[0]*0.9), int(img.shape[1]*0.1):int(img.shape[1]*0.9)]
                
                # 自分の座標の初期状態（テンプレート）と比較
                my_template = next((t for t in templates if t["pos"] == f"{col}{row}"), None)
                d = np.mean(cv2.absdiff(crop, my_template["img"])) if my_template else 50.0
                diffs.append({"r": r, "c": c, "pos": f"{col}{row}", "diff": d, "crop": crop})

        # 変化の大きい上位2マス（移動元と移動先）だけを更新対象にする
        diffs.sort(key=lambda x: x["diff"], reverse=True)
        for s in diffs[:2]:
            r, c, crop = s["r"], s["c"], s["crop"]
            # そのマスを再認識
            if is_empty_physical(crop, empty_level):
                board_result[r][c] = "empty"
            else:
                best_type, best_score = "unknown", -1
                crop_norm = cv2.equalizeHist(crop)
                for t in templates:
                    t_img = cv2.resize(cv2.equalizeHist(t["img"]), (crop_norm.shape[1], crop_norm.shape[0]))
                    res = cv2.matchTemplate(crop_norm, t_img, cv2.TM_CCOEFF_NORMED)
                    _, score, _, _ = cv2.minMaxLoc(res)
                    if score > best_score:
                        best_score, best_type = score, t["type"]
                name = best_type.replace("g_", "")
                board_result[r][c] = ("^" + name) if best_type.startswith("g_") else name

    # 結果表示
    print("\n   9  8  7  6  5  4  3  2  1")
    for i, row_list in enumerate(board_result):
        print(f"{i+1} " + "".join([f"{item[:3]:^3}" if item != "empty" else " . " for item in row_list]))

    if output_json:
        with open(output_json, "w") as f: json.dump(board_result, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=str, default="data/output/cells")
    parser.add_argument("--templates", type=str, default="backend/templates")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--output_json", type=str)
    parser.add_argument("--prev_board", type=str)
    args = parser.parse_args()
    recognize_pieces(args.cells, args.templates, args.calibrate, args.output_json, args.prev_board)
