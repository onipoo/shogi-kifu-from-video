# -*- coding: utf-8 -*-
import cv2
import numpy as np
import os
import sys
import json
import re
import argparse
import subprocess

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))
import shogi
import legal_filter
import detect_corners
import split_cells

PAST_KEEP = 3   # 何手前までの局面を「画面の更新待ち」の照合に使うか

def run_command(cmd):
    print(f"Executing: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def auto_rectify(image_path, output_path, points, target_size=900):
    img = cv2.imread(image_path)
    if img is None: return False
    h, w = img.shape[:2]
    scale = min(800/h, 1200/w) if h > 800 or w > 1200 else 1.0
    src_pts = np.float32(points) / scale
    dst_pts = np.float32([[0, 0], [target_size, 0], [target_size, target_size], [0, target_size]])
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    rectified_img = cv2.warpPerspective(img, matrix, (target_size, target_size))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, rectified_img)
    return True

def clear_previous(output_dir):
    """前回の中間ファイル（マス画像・補正画像・局面）を消す。

    別の対局を続けて処理すると前回の分が残り、先読みで前回のマス画像を
    読んでしまう。1局分でマス画像が2万枚・160MB ほどになるので容量も食う。
    今回の分は残すので、処理後に中身を確認するのはこれまでどおりできる。
    棋譜・四隅・SFEN は結果なので消さない。
    """
    removed = 0
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if re.fullmatch(r"cells_\d+", name) and os.path.isdir(path):
            for f in os.listdir(path):
                os.remove(os.path.join(path, f))
                removed += 1
            os.rmdir(path)
        elif re.fullmatch(r"board_\d+\.json", name):
            os.remove(path)
            removed += 1
    rect = os.path.join(output_dir, "rectified")
    if os.path.isdir(rect):
        for f in os.listdir(rect):
            if f.startswith("step_") and f.endswith(".jpg"):
                os.remove(os.path.join(rect, f))
                removed += 1
    if removed:
        print(f"前回の中間ファイル{removed}個を消しました")


def print_board(board, title):
    print(f"\n--- {title} ---")
    print("   9  8  7  6  5  4  3  2  1")
    for i, row in enumerate(board):
        row_str = f"{i+1} "
        for item in row:
            label = " . " if item == "empty" or item == "" else f"{item[:3]:^3}"
            row_str += label
        print(row_str)

def write_kif(path, kif_moves, winner, reason, sente="", gote=""):
    """将棋ソフトで開ける KIF ファイルを書く。

    kif_moves は指し手の表記を順に並べたもの（`legal_filter.kif_move` の結果）。
    消費時間は動画から分からないので 0 を並べる。書式上この欄を省くと読めない
    ソフトがあるため、空欄にはしない。
    文字コードは KIF の慣例に合わせて Shift_JIS にする。
    対局者名は画像から分からないので、指定されたときだけ書く。
    """
    n = len(kif_moves)
    lines = ["#KIF version=2.0 encoding=Shift_JIS", "手合割：平手",
             f"先手：{sente}", f"後手：{gote}",
             "手数----指手---------消費時間--"]
    for i, text in enumerate(kif_moves, 1):
        lines.append(f"{i:>4} {text}   ( 0:00/00:00:00)")
    if winner:
        lines.append(f"{n + 1:>4} {reason}   ( 0:00/00:00:00)")
        lines.append({"sente": f"まで{n}手で先手の勝ち",
                      "gote": f"まで{n}手で後手の勝ち"}.get(winner, f"まで{n}手で引き分け"))
    with open(path, "w", encoding="shift_jis", errors="replace") as f:
        f.write("\n".join(lines) + "\n")


def clear_work(output_dir, frames_dir):
    """棋譜ができたら、途中で作ったファイルを消す。

    1局分でマス画像が2万枚・160MBほどになるので、残しておくと溜まり続ける。
    棋譜・SFEN・四隅は結果なので消さない。
    調べ物のために残したいときは --keep を付ける。
    """
    removed = 0
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if re.fullmatch(r"cells_\d+", name) and os.path.isdir(path):
            for f in os.listdir(path):
                os.remove(os.path.join(path, f))
                removed += 1
            os.rmdir(path)
        elif re.fullmatch(r"board_\d+\.json", name):
            os.remove(path)
            removed += 1
    for d in (os.path.join(output_dir, "rectified"), frames_dir):
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.startswith("step_") and f.endswith(".jpg"):
                    os.remove(os.path.join(d, f))
                    removed += 1
    print(f"途中のファイル{removed}個を消しました")


def result_lines(game_record, winner, reason):
    """棋譜の末尾に書く終局の記録を作る。KIF の書き方に合わせる"""
    n = len(game_record)
    lines = [f"{n + 1} {reason}"]
    if winner == "sente":
        lines.append(f"まで{n}手で先手の勝ち")
    elif winner == "gote":
        lines.append(f"まで{n}手で後手の勝ち")
    else:
        lines.append(f"まで{n}手で引き分け")
    return lines


def main(winner=None, reason="投了", keep=False, sente="", gote=""):
    frames_dir = "data/output/frames"
    output_dir = "data/output"
    template_dir = "backend/templates"
    corners_path = os.path.join(output_dir, "corners.json")
    frames = sorted([f for f in os.listdir(frames_dir) if f.endswith(".jpg")])
    if not frames: return
    clear_previous(output_dir)

    sboard = shogi.Board()   # 合法手フィルタが保持する「ルール上正しい局面」
    game_record = []
    kif_moves = []           # KIF ファイルに書く指し手
    prev_to = None           # 直前の手の移動先。「同　」を書くのに使う
    past_boards = []         # 少し前の局面。画面の更新遅れを見分けるのに使う

    def cells_of(step):
        return os.path.join(output_dir, f"cells_{step:03d}")

    # --- 準備: 全フレームを正方形に直して81マスに分けておく ---
    # 候補が複数残ったとき「次の画像」で絞り込むので、先に全部そろえておく必要がある
    print(f"{len(frames)}枚の画像を準備します...")
    for i, frame_file in enumerate(frames):
        step_num = i + 1
        frame_path = os.path.join(frames_dir, frame_file)
        rect_path = os.path.join(output_dir, "rectified", frame_file)

        if step_num == 1:
            # まず四隅の自動検出を試し、失敗したときだけ手動クリックに切り替える
            corners = detect_corners.detect_corners(
                frame_path, os.path.join(output_dir, "corners_check.jpg"))
            if corners is not None:
                points = (corners * detect_corners.display_scale(cv2.imread(frame_path))).tolist()
                with open(corners_path, "w") as f: json.dump(points, f)
                auto_rectify(frame_path, rect_path, points)
                print("  四隅を自動検出しました（確認用画像: data/output/corners_check.jpg）")
            else:
                print("  自動検出に失敗しました。四隅を手動で指定してください。")
                run_command(["python", "backend/rectify_board.py", "--input", frame_path, "--output", rect_path])
        else:
            if os.path.exists(corners_path):
                with open(corners_path, "r") as f: points = json.load(f)
                auto_rectify(frame_path, rect_path, points)
            else:
                run_command(["python", "backend/rectify_board.py", "--input", frame_path, "--output", rect_path])

        split_cells.split_cells(rect_path, cells_of(step_num))
        if step_num == 1:
            # 初期盤面（平手）から駒の見た目を学習する
            run_command(["python", "backend/recognize_pieces.py", "--cells", cells_of(1),
                         "--calibrate", "--output_json", os.path.join(output_dir, "board_001.json")])
            with open(os.path.join(output_dir, "board_001.json"), "w") as f:
                json.dump(legal_filter.board_to_array(sboard), f)
            print_board(legal_filter.board_to_array(sboard), f"Board at {frame_file}")

    # --- 解析 ---
    for i, frame_file in enumerate(frames):
        step_num = i + 1
        if step_num == 1:
            continue
        cells_dir = cells_of(step_num)
        json_path = os.path.join(output_dir, f"board_{step_num:03d}.json")
        # 候補が絞れないときに備えて、先の画像も渡しておく（使うのは絞れないときだけ）
        # 打つ駒の種類のように、数枚先まで見ないと決まらない場面がある
        # （4五に打った駒は、4手先で5三へ跳んで初めて桂だと分かった）
        future = [cells_of(step_num + k) for k in (1, 2, 3, 4, 5) if step_num + k <= len(frames)]

        print(f"\n[Step {step_num}/{len(frames)}] Analyzing {frame_file}...")
        status, moves, detail = legal_filter.analyze(
            sboard, cells_dir, cells_of(step_num - 1), template_dir,
            next_cells_dirs=future, past_boards=past_boards[-PAST_KEEP:])

        # 1手進んだと判定できなかった画像は、局面を進めずに読み飛ばす
        if status != "move":
            msg = {
                "no_change":   "駒の配置が前と同じです（指されていません）",
                "stale":       "少し前の局面が映っています（画面の更新待ち）",
                "occluded":    f"盤に何かが被っていて判定できません（ノイズ{detail.get('noise')}マス）",
                "unexplained": (
                    f"打ち {' / '.join(detail['dropped'])} はその駒が先の画像に残っていないので却下しました"
                    if detail.get("dropped") else
                    f"まとめ読み {detail['rejected']} は先の画像と合わないので却下しました"
                    if detail.get("rejected") else
                    f"配置が変わりましたが1手では説明できません（{detail.get('changed')}マス相違）"),
            }[status]
            print(f"  合法手フィルタ : {msg} -> この画像はスキップします")
            with open(json_path, "w") as f: json.dump(legal_filter.board_to_array(sboard), f)
            print_board(legal_filter.board_to_array(sboard), f"Board at {frame_file}")
            continue

        n_cand = detail.get("candidates", 1)
        if detail.get("drop_type"):
            note = f"配置で{n_cand}通り -> 打った駒の種類を先の画像の見た目で決定"
        elif n_cand == 1:
            note = "配置から一意に決定"
        elif detail.get("remaining", 1) == 1:
            note = f"配置で{n_cand}通り -> 次の画像で1つに絞れた"
        else:
            note = f"配置で{n_cand}通り"
            if detail.get("narrowed"):
                note += f" -> 次の画像で{detail['remaining']}通りに絞り"
            note += "、見た目で決定"
        if len(moves) > 1:
            note += f" / この画像までに{len(moves)}手進んでいます"
        kifs = []
        for mv in moves:
            past_boards.append(legal_filter.expected_occupancy(sboard))
            kifs.append(legal_filter.to_kif(sboard, mv, sboard.move_number))
            kif_moves.append(legal_filter.kif_move(sboard, mv, prev_to))
            prev_to = mv.to_square
            sboard.push(mv)
        print(f"  合法手フィルタ : {' / '.join(kifs)}  （{note}）")
        for m, s, d in detail.get("ranking", []):
            print(f"      候補 {m.usi():6s} score={s:.3f} {d}")

        game_record.extend(kifs)

        # 成った駒など、まだ見たことのない駒の見た目をここで覚える。
        # 覚えないと以降ずっと「駒でも空でもないマス」と判定されてしまう。
        learned = legal_filter.learn_new_pieces(sboard, cells_dir, template_dir)
        if learned:
            print(f"      新しい駒の見た目を学習: {', '.join(learned)}")
        corrected = legal_filter.board_to_array(sboard)
        with open(json_path, "w") as f: json.dump(corrected, f)
        print_board(corrected, f"Board at {frame_file}")

    # 終局の記録（勝敗は画像から判定できないので、指定されたときだけ書く）
    out_lines = list(game_record)
    if winner:
        out_lines += result_lines(game_record, winner, reason)

    print("\n=== Generated Game Record ===")
    for line in out_lines: print(line)
    print(f"\n{len(frames)}枚の画像から {len(game_record)} 手を読み取りました")
    with open(os.path.join(output_dir, "game_record.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines))
    kif_path = os.path.join(output_dir, "game_record.kif")
    write_kif(kif_path, kif_moves, winner, reason, sente, gote)
    print(f"棋譜を書きました: {kif_path}（将棋ソフトで開けます）")
    with open(os.path.join(output_dir, "final.sfen"), "w", encoding="utf-8") as f:
        f.write(sboard.sfen())

    if not keep:
        clear_work(output_dir, frames_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="抽出済みのフレームから棋譜を作る")
    parser.add_argument("--winner", choices=["sente", "gote", "draw"],
                        help="勝敗。指定しなければ棋譜に結果を書かない")
    parser.add_argument("--reason", type=str, default="投了",
                        help="終局の理由（投了 / 切れ負け / 反則負け / 詰み など）")
    parser.add_argument("--keep", action="store_true",
                        help="途中で作ったファイルを消さずに残す（原因を調べるとき用）")
    parser.add_argument("--sente", type=str, default="", help="先手の対局者名")
    parser.add_argument("--gote", type=str, default="", help="後手の対局者名")
    args = parser.parse_args()
    main(args.winner, args.reason, args.keep, args.sente, args.gote)
