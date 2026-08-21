# -*- coding: utf-8 -*-
"""動画から「盤がきれいに見えているフレーム」を抽出する

以前の「動きが止まってから30フレーム待つ」という時間の条件で抽出していたが、
早送りされた動画では待ち時間が足りず手を取りこぼす。また画面全体の変化量を見るため、
手ぶれや盤の外の動きと駒の移動を区別できなかった。

現在は時間の条件を一切使わず、各フレームについて
「空でもなく、どの駒にも似ていないマス」（＝手などで隠れているマス）
を数え、その数が少ないフレームだけを選ぶ。指している最中は手が盤にかかるので
この数が跳ね上がり、指し終えて手が引くと下がる。何倍速でも同じように働く。
"""
import cv2
import numpy as np
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shogi
import legal_filter as LF
from detect_corners import detect_corners_from_image

BOARD_SIZE = 900          # 盤を正方形に直したときの一辺
NOISE_LEVEL = 0.3         # しきい値を最小値と中央値の間のどこに置くか
GROUP_GAP = 3             # 調べたフレームがこの間隔以内なら同じ塊とみなす
COARSE_RATIO = 3          # 最初に粗く見るときの間隔（sample の何倍か）
MAX_PIECES = 40           # 盤上の駒はこれを超えない。超えたら駒が移動している途中
MIN_OBSERVATIONS = 2      # この回数以上見かけた配置だけを、実際に指された局面とみなす
POSITION_HOLD = 0.5       # 秒。本物の局面はこれ以上映り続ける（駒の移動や画面の切り替わりは一瞬）
VALLEY = 4                # 前後の局面がこの倍数より長ければ、その配置は指し手の途中とみなす
VALLEY_RUN = 2            # 続けて中間状態とみなす最大の枚数（3にすると中継が3枚落ちる）


def cells_of(frame, matrix):
    """フレームを81マスのグレー画像に切り分ける（legal_filter と同じ 10-90% クロップ）"""
    warp = cv2.warpPerspective(frame, matrix, (BOARD_SIZE, BOARD_SIZE))
    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    s = BOARD_SIZE // 9
    m = int(s * 0.1)
    return [[gray[r*s:(r+1)*s, c*s:(c+1)*s][m:s-m, m:s-m] for c in range(9)] for r in range(9)]


def build_templates(cells):
    """初期局面（平手）から駒の見た目を学習する。

    駒種ごとに1枚に集約すると、個体差や陰影の差で同じ種類の駒にも一致しなくなる
    （実測で40枚中8枚が一致しなかった）。40枚すべてを個別に持つ。
    """
    board = shogi.Board()
    templates, gote = [], []
    for sq in shogi.SQUARES:
        p = board.piece_at(sq)
        if p is None:
            continue
        r, c = LF.sq_to_rc(sq)
        if cells[r][c] is not None:
            templates.append(cells[r][c])
            gote.append(p.color == shogi.WHITE)   # 後手の駒は上下逆さまに写っている
    return templates, gote


def noise_cells(cells, templates, baseline, hint=None, prepared=None, gote=None):
    """空でもなく、どの駒にも似ていないマスの数と、駒の配置を返す"""
    occ = LF.classify_cells(cells, templates, baseline, hint, prepared, gote)
    return int(np.sum(occ == LF.CELL_NOISE)), occ


def piece_count(occ):
    """盤上の駒の数（先手・後手の合計）"""
    return int(np.sum((occ != LF.CELL_EMPTY) & (occ != LF.CELL_NOISE)))


def dwell_counts(measured):
    """配置ごとに、その配置が映っていた合計枚数を返す。

    連続した枚数ではなく合計で数える。中継のように読めないマスが揺らぐ動画では、
    同じ局面でも配置の読みが一瞬ぶれて連続が途切れるが、合計なら元に戻った分も足せる。
    """
    out = {}
    for n, occ in measured.values():
        k = occ.tobytes()
        out[k] = out.get(k, 0) + 1
    return out


def pick_changes(measured, threshold, hold=None):
    """盤がよく見えているフレームを時系列に見て、駒の配置が変わるたびに拾う。

    「手が盤を隠している間は飛ばす」だけでは、ゲーム画面のように手が写らない動画で
    区切りが付かない。配置そのものの変化で区切れば、実物でもゲーム画面でも同じに働く。

    駒が動いている最中は、移動元と移動先の両方に駒が見えてしまう
    （実測でゲームのアニメーション中に駒が42枚に見えた）。
    盤上の駒は初期の40枚を超えられない（取れば減り、打てば戻るだけ）ので、
    それを超えたフレームは移動の途中とみなして飛ばす。

    さらに、駒が滑らかに動く動画では途中の位置が一瞬だけ別の配置に見える。
    本当に指された局面は次の手まで留まるので何度も観測されるが、
    移動の途中は一度きりしか現れない。観測回数で見分ける。

    以上に加えて、「読めないマスが少ない」だけでは拾えない動画がある。
    中継のように盤が小さく写る動画では、ある局面はどのフレームでも数マス読めない。
    しきい値をどこに置いてもその局面は丸ごと落ちる。そこで、長く映っていた配置も
    使えるものとして扱う（合計 hold 枚以上）。本物の局面は次の手まで留まるが、
    駒の移動中や画面が切り替わった瞬間は一瞬しか映らない。
    """
    order = sorted(measured)
    dwell = dwell_counts(measured) if hold else {}

    def usable(idx):
        noise, occ = measured[idx]
        if piece_count(occ) > MAX_PIECES:
            return False
        return noise <= threshold or (hold and dwell.get(occ.tobytes(), 0) >= hold)

    seen = {}
    for idx in measured:
        if usable(idx):
            key = measured[idx][1].tobytes()
            seen[key] = seen.get(key, 0) + 1
    if not seen:
        return []

    # 盤がよく見える動画（ゲーム画面など）では同じ配置が何度も観測されるので、
    # 一度きりの配置＝移動の途中として弾ける。
    # 手が頻繁に盤を隠す動画ではどの配置も一度きりなので、この条件は使えない。
    min_obs = MIN_OBSERVATIONS if np.median(list(seen.values())) >= MIN_OBSERVATIONS else 1

    picks, saved = [], None
    for idx in order:
        if not usable(idx):
            continue
        occ = measured[idx][1]
        if seen[occ.tobytes()] < min_obs:
            continue
        if saved is None or not np.array_equal(occ, saved):
            picks.append(idx)
            saved = occ

    # 実物の対局では、駒を取る動作が「相手の駒を外す -> 自分の駒を進める」の2段階になり、
    # その中間状態が1秒近く盤に残る。配置だけを見ると本物の取る手と区別が付かない
    # （どちらも1マスが空になり、新たに駒の現れたマスは無い）。
    # 違うのは映っていた時間で、実測では前後の局面の5〜7分の1しかなかった。
    # 絶対の秒数では決められない。中継のように盤が細切れにしか映らない動画では、
    # 正しい局面でもこの中間状態より短く映るため。前後との比なら動画をまたいで比べられる。
    if hold and len(picks) >= 3:
        d = [dwell.get(measured[i][1].tobytes(), 0) for i in picks]
        # 中間状態は続けて2つ現れることがある（相手の駒を外した瞬間と、
        # 自分の駒を置いている途中）。1つずつ見ると、隣がもう一方の中間状態のせいで
        # 「前後とも十分長い」を満たせず素通りする。ひとまとまりとして見る。
        drop, k = set(), 1
        while k < len(picks) - 1:
            hit = 0
            for n in (VALLEY_RUN, 1):
                if k + n >= len(picks):
                    continue
                m = max(d[k:k + n])
                if d[k - 1] >= VALLEY * m and d[k + n] >= VALLEY * m:
                    hit = n
                    break
            if hit:
                drop.update(picks[k:k + hit])
                k += hit
            else:
                k += 1
        if drop:
            print(f"  指し手の途中とみなした配置を{len(drop)}個外しました"
                  f"（前後の局面の{VALLEY}分の1未満しか映っていない）")
            picks = [i for i in picks if i not in drop]
    return picks


def parse_time(text):
    """"95" や "1:35" のような時刻を秒に直す。空なら None"""
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
    return float(text)


def extract_stable_frames(video_path, output_dir, sample=5, start=None, end=None,
                          noise_max=None):
    """start / end は秒。対局が始まってから終わるまでの範囲だけを調べる。

    noise_max: 読めないマスがこの数までのフレームを使う。省略すると隠れ具合の
    分布から自動で決める。盤がきれいすぎる動画では、自動の式が
    「読めないマスが1つも無いこと」という極端な条件に崩れることがあるので、
    そのときだけ手で指定する（実測: ある中継動画で自動0.3 -> 16枚、指定3 -> 72枚）。
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"動画を開けません: {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"動画: {total}フレーム {total/max(fps,1):.1f}秒 (fps {fps:.1f})")

    f_start = 0 if start is None else max(0, int(start * fps))
    f_end = total if end is None else min(total, int(end * fps) + 1)
    if f_start >= f_end:
        print(f"開始({start})が終了({end})より後になっています")
        return
    whole = " （指定が無いので動画全体）" if start is None and end is None else ""
    print(f"対局の範囲: {f_start/fps:.1f}秒 〜 {(f_end-1)/fps:.1f}秒{whole}")

    # --- 準備: 対局開始のフレームで盤の位置を掴み、駒と空マスの見た目を学習する ---
    if f_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    ret, first = cap.read()
    if not ret:
        print("フレームを読めません")
        return
    corners = detect_corners_from_image(first)
    if corners is None:
        print("盤の四隅を検出できませんでした。1枚目に盤全体が写っているか確認してください。")
        return
    matrix = cv2.getPerspectiveTransform(
        corners, np.float32([[0, 0], [BOARD_SIZE, 0], [BOARD_SIZE, BOARD_SIZE], [0, BOARD_SIZE]]))
    cells0 = cells_of(first, matrix)
    templates, _ = build_templates(cells0)
    baseline = LF.empty_baseline(cells0, LF.board_to_array(shogi.Board()))
    if baseline is None:
        print("空マスの基準を作れませんでした")
        return
    print(f"駒の見た目を{len(templates)}種類、空マスの基準を学習しました")

    # --- 第1段: 各フレームがどれだけ隠れているかを測る ---
    # テンプレートの正規化とサイズ合わせは先に済ませておく（毎回やると同じ計算の繰り返しになる）
    prepared = LF.prepare_templates(templates, cells0[0][0].shape)
    hint = np.full((9, 9), -1, dtype=int)   # マスごとに前回一致したテンプレートを覚えておく
    measured = {}

    def measure(i):
        if i in measured:
            return measured[i]
        if i == f_start:
            frame = first
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                return None
        # 抽出では駒の向きを見ない。ここでの目的は「配置が変わったか」を知ることで、
        # 向きまで見ると、同じ局面でも判別が揺れたフレームが別の配置に見えてしまう。
        # 向きを使わなければテンプレート照合を途中で打ち切れるので速くもなる。
        measured[i] = noise_cells(cells_of(frame, matrix), templates, baseline, hint, prepared)
        return measured[i]

    # まず粗く見て、盤が見えていそうな時間帯だけを探す
    coarse_step = sample * COARSE_RATIO
    for i in range(f_start, f_end, coarse_step):
        measure(i)
    n_coarse = len(measured)
    counts = np.array([v[0] for v in measured.values()])
    rough = (float(noise_max) if noise_max is not None
             else counts.min() + (np.median(counts) - counts.min()) * NOISE_LEVEL)

    # 見込みのある時間帯だけを細かく測り直す（広めに取って谷を取りこぼさない）
    targets = set()
    for i in sorted(measured):
        if measured[i][0] <= max(rough * 2.0, rough + 2):
            for j in range(max(f_start, i - coarse_step), min(f_end, i + coarse_step + 1), sample):
                targets.add(j)
    for i in sorted(targets):
        measure(i)

    counts = np.array([v[0] for v in measured.values()])
    print(f"調べたフレーム: {len(measured)}枚（粗く{n_coarse}枚 + 細かく{len(measured) - n_coarse}枚）")
    print(f"隠れているマス数: 最小{counts.min()} 中央値{np.median(counts):.0f} 最大{counts.max()}")

    # --- 第2段: 盤がよく見えていて、かつ駒の配置が変わったフレームを保存する ---
    threshold = (float(noise_max) if noise_max is not None
                 else counts.min() + (np.median(counts) - counts.min()) * NOISE_LEVEL)
    # 持続時間の条件は、しきい値だけでは足りない動画のためのもの。
    # ほとんどのフレームが完璧に読める動画（中央値＝最小）ではノイズ数が信頼できるので
    # 使わない。使うと演出や選択ダイアログの安定した状態まで局面として拾ってしまう
    # （実測: ゲーム画面で 87枚→133枚 になり、54手目以降が別の手順に化けた）。
    hold = None
    if np.median(counts) > counts.min():
        hold = max(2, int(round(POSITION_HOLD * fps / sample)))
    picks = pick_changes(measured, threshold, hold)
    extra = f"（または合計{POSITION_HOLD}秒＝{hold}枚以上映った配置）" if hold else ""
    print(f"しきい値={threshold:.1f}{extra} -> 配置が変わった場面{len(picks)}個")

    # 前の動画のフレームが残っていると、枚数の少ない動画に切り替えたときに混ざり、
    # process_game.py がそれも解析して滅茶苦茶な棋譜になる。書き出す直前に消す
    # （抽出に失敗したときに前回の結果まで失わないよう、picks が決まってから消す）。
    old = [f for f in os.listdir(output_dir) if f.startswith("step_") and f.endswith(".jpg")]
    for f in old:
        os.remove(os.path.join(output_dir, f))
    if old:
        print(f"前回のフレーム{len(old)}枚を消しました")

    saved = 0
    for i, f_idx in enumerate(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        saved += 1
        path = os.path.join(output_dir, f"step_{saved:03d}.jpg")
        cv2.imwrite(path, frame)
        print(f"  保存: {path}  (frame {f_idx}, {f_idx/max(fps,1):.1f}秒)")
    cap.release()
    print(f"完了。{saved}枚を抽出しました（初期盤面＋{max(saved-1,0)}手分）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="動画から盤がきれいに見えるフレームを抽出する")
    parser.add_argument("--input", type=str, required=True, help="入力動画")
    parser.add_argument("--output", type=str, default="data/output/frames", help="保存先")
    parser.add_argument("--sample", type=int, default=5, help="何フレームごとに調べるか")
    parser.add_argument("--start", type=str, help="対局開始の時刻（例 5 または 0:05）")
    parser.add_argument("--end", type=str, help="対局終了の時刻（例 95 または 1:35）")
    parser.add_argument("--noise-max", type=float, dest="noise_max",
                        help="読めないマスがこの数までのフレームを使う。省略すると自動")
    args = parser.parse_args()
    extract_stable_frames(args.input, args.output, args.sample,
                          parse_time(args.start), parse_time(args.end), args.noise_max)
