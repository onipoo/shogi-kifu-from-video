# -*- coding: utf-8 -*-
"""盤の四隅（81マスを囲む罫線の枠）を自動検出する

手順:
  1. 画像に格子状の種点を置き、それぞれから領域を広げて盤の候補を機械的に作る
  2. 各候補を正方形に変換し、その中で罫線（細い暗線）を検出する
  3. 罫線が縦横10本ずつ取れた候補だけを残し、間隔が最も揃うものを採用する
  4. 最も外側の罫線が作る枠を元画像の座標に戻す

盤の色も位置も仮定していない。「罫線が縦横10本ずつ並ぶ」という将棋盤固有の条件が
選別を担うので、誤った候補はまず通らない。歪んだ元画像から罫線を直接探すことは
できない（薄い罫線は正方形化して積算しないと信号が立たない）ため、
候補を作ってから検証する順序になっている。

盤の外周ではなく罫線の枠を返すのは、この四隅がそのまま81マス分割に使われるため。
検出に失敗した場合は None を返すので、呼び出し側で手動指定にフォールバックする。
"""
import cv2
import numpy as np
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shogi

WARP_SIZE = 1000   # 罫線検出用の作業サイズ（1マス約100px）
SEED_GRID = 7      # 種点を置く格子の細かさ（7x7 = 49点）
FLOOD_TOLS = (10, 20, 35)   # 領域を広げるときの色の許容差。木目の盤ほど大きい値が効く


def display_scale(img):
    """rectify_board.py / process_game.py の表示リサイズと同じ倍率"""
    h, w = img.shape[:2]
    return min(800 / h, 1200 / w) if h > 800 or w > 1200 else 1.0


def order_pts(pts):
    """4点を TL, TR, BR, BL の順に並べる"""
    p = np.array(pts, dtype=np.float32).reshape(-1, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])


def quad_from_mask(mask):
    """マスクを四角形で近似する。盤は凸なので凸包にしてから頂点を減らす"""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_pts(approx)
    return None


def board_candidates(img, work=480, min_frac=0.06):
    """盤になりうる四角形を機械的に列挙する。

    画像に格子状の種点を置き、それぞれから色の似た範囲へ領域を広げる。
    盤がどこにあっても、どの色でも、どれかの種点が盤の内側に落ちる。
    ここでは絞り込まず、正しいかどうかの判定は罫線チェックに任せる。
    """
    h, w = img.shape[:2]
    sc = work / max(h, w)
    small = cv2.GaussianBlur(cv2.resize(img, (int(w * sc), int(h * sc))), (5, 5), 0)
    sh, sw = small.shape[:2]
    close_k = max(5, int(min(sh, sw) * 0.02)) | 1

    # 罫線がくっきりした盤ほど、塗り広げが線や駒で止まって盤全体に届かない。
    # 盤の輪郭を探す段階では罫線も駒も邪魔なだけなので、潰した画像でも探す。
    # 暗い罫線は埋め（CLOSE）、明るい駒は削る（OPEN）。どちらもマスより小さい。
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    flat = cv2.morphologyEx(small, cv2.MORPH_CLOSE, el)
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, el)

    out = []
    for src in (small, flat):
        for gy in range(1, SEED_GRID + 1):
            for gx in range(1, SEED_GRID + 1):
                seed = (int(sw * gx / (SEED_GRID + 1)), int(sh * gy / (SEED_GRID + 1)))
                for tol in FLOOD_TOLS:
                    mask = np.zeros((sh + 2, sw + 2), np.uint8)
                    cv2.floodFill(src.copy(), mask, seed, 0, (tol,) * 3, (tol,) * 3,
                                  4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))
                    m = mask[1:-1, 1:-1]
                    if np.mean(m > 0) < min_frac:
                        continue
                    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
                    quad = quad_from_mask(m)
                    if quad is None:
                        continue
                    quad = quad / sc
                    if any(np.max(np.linalg.norm(quad - o, axis=1)) < 25 for o in out):
                        continue      # 既に出ている候補とほぼ同じ
                    out.append(quad)
    return out


def find_line_peaks(prof, min_dist=60, frac=0.35):
    """投影プロファイルから罫線の位置（ピーク）を拾う"""
    thr = prof.max() * frac
    raw, i = [], 0
    while i < len(prof):
        if prof[i] >= thr:
            j = i
            while j < len(prof) and prof[j] >= thr:
                j += 1
            raw.append(i + int(np.argmax(prof[i:j])))
            i = j
        else:
            i += 1
    # 近すぎるピークは同じ罫線とみなして統合する
    out = []
    for p in raw:
        if out and p - out[-1] < min_dist:
            if prof[p] > prof[out[-1]]:
                out[-1] = p
        else:
            out.append(p)
    return out


def find_grid_lines(warp):
    """正方形化した盤画像から罫線の x / y 座標を求める"""
    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(warp, cv2.COLOR_BGR2HSV)
    # 駒（明るく彩度の低い白）は罫線検出の邪魔になるので除外する
    piece = cv2.inRange(hsv, (0, 0, 150), (180, 60, 255))
    piece = cv2.dilate(piece, np.ones((9, 9), np.uint8))

    # blackhat = 周囲より暗い細い構造だけを取り出す = 罫線
    bh_v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    bh_h = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    bh_v[piece > 0] = 0
    bh_h[piece > 0] = 0

    xs = find_line_peaks(bh_v.astype(np.float64).sum(axis=0))
    ys = find_line_peaks(bh_h.astype(np.float64).sum(axis=1))
    return xs, ys


def check_candidate(img, quad):
    """候補を正方形に直し、罫線が縦横10本ずつ取れるか確かめる。
    通れば (間隔のばらつき, 四隅, xs, ys, 変換行列) を返す"""
    side_a = np.linalg.norm(quad[1] - quad[0])
    side_b = np.linalg.norm(quad[3] - quad[0])
    if min(side_a, side_b) < 100 or max(side_a, side_b) / max(min(side_a, side_b), 1) > 2.0:
        return None      # 小さすぎる／細長すぎるものは盤ではない

    dst = np.float32([[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]])
    matrix = cv2.getPerspectiveTransform(quad, dst)
    warp = cv2.warpPerspective(img, matrix, (WARP_SIZE, WARP_SIZE))

    xs, ys = find_grid_lines(warp)
    if len(xs) != 10 or len(ys) != 10:
        return None

    frame = np.float32([[[xs[0], ys[0]], [xs[-1], ys[0]], [xs[-1], ys[-1]], [xs[0], ys[-1]]]])
    corners = cv2.perspectiveTransform(frame, np.linalg.inv(matrix))[0]
    # 正しく盤を捉えているほど、罫線の間隔が揃う
    spread = float(np.std(np.diff(xs)) + np.std(np.diff(ys)))
    return spread, corners, xs, ys, matrix


def pick_ten(peaks):
    """拾った線の中から、等間隔に並ぶ10本を選ぶ。選べなければ None。

    候補を広げて切り出すと盤の外の輪郭も混ざるので、本数が10本ちょうどにならない。
    9マス等間隔という将棋盤固有の条件で選び分ける。
    """
    if len(peaks) < 10:
        return None
    p = np.array(peaks, dtype=np.float64)
    best = None
    for i in range(len(p) - 9):
        for j in range(i + 9, len(p)):
            pick = [int(np.argmin(np.abs(p - v))) for v in np.linspace(p[i], p[j], 10)]
            if len(set(pick)) != 10:
                continue
            s = p[pick]
            d = np.diff(s)
            err = float(np.std(d) / max(np.mean(d), 1e-6))
            if best is None or err < best[0]:
                best = (err, s)
    return best


def check_candidate_wide(img, quad):
    """候補を1マス分広げて切り出し、等間隔の罫線10本を探す。

    塗り広げで得られる四角形は盤の内側に寄るため、いちばん外側の罫線が枠の外に
    出てしまうことがある。広げれば入るが盤の外も写るので、等間隔の条件で選び直す。
    """
    side_a = np.linalg.norm(quad[1] - quad[0])
    side_b = np.linalg.norm(quad[3] - quad[0])
    if min(side_a, side_b) < 100 or max(side_a, side_b) / max(min(side_a, side_b), 1) > 2.0:
        return None

    c = quad.mean(axis=0)
    wide = (c + (quad - c) * (1.0 + 1.0 / 9.0)).astype(np.float32)   # 1マス分だけ広げる
    dst = np.float32([[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]])
    matrix = cv2.getPerspectiveTransform(wide, dst)
    warp = cv2.warpPerspective(img, matrix, (WARP_SIZE, WARP_SIZE))

    gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    bh_v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    bh_h = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    bx = pick_ten(find_line_peaks(bh_v.astype(np.float64).sum(axis=0)))
    by = pick_ten(find_line_peaks(bh_h.astype(np.float64).sum(axis=1)))
    if bx is None or by is None:
        return None
    xs, ys = bx[1], by[1]
    frame = np.float32([[[xs[0], ys[0]], [xs[-1], ys[0]], [xs[-1], ys[-1]], [xs[0], ys[-1]]]])
    corners = cv2.perspectiveTransform(frame, np.linalg.inv(matrix))[0]
    return bx[0] + by[0], corners, xs, ys, matrix


# ---------------------------------------------------------------------------
# 盤が軸に平行で、罫線が薄い場合（ゲーム画面など）用の検出
# ---------------------------------------------------------------------------

def _line_profile(gray, axis, k=7):
    """罫線（周囲より暗い細い線）の強さを軸ごとに合計する"""
    ker = (k, 1) if axis == 0 else (1, k)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_RECT, ker))
    return bh.astype(np.float64).sum(axis=axis)


def _estimate_pitch(prof, lo=12, hi=120, top_n=3):
    """等間隔に並ぶ10本の線として最も辻褄が合う間隔を返す。
    罫線が薄くても、9マス等間隔という周期性は残るので拾える"""
    sigma = 15
    smooth = cv2.GaussianBlur(prof.reshape(-1, 1), (1, sigma * 6 + 1), sigma).ravel()
    d = prof - smooth
    hi = min(hi, (len(d) - 1) / 9.0)
    out = []
    for pitch in np.arange(lo, hi, 0.2):
        xs = pitch * np.arange(10)
        best = 0.0
        for off in np.arange(0, pitch, 1.0):
            p = xs + off
            if p[-1] >= len(d) - 1:
                break
            v = float(np.interp(p, np.arange(len(d)), d).sum())
            best = max(best, v)
        out.append((best, float(pitch)))
    out.sort(reverse=True)
    # 近い間隔ばかり並ぶので、離れたものを選ぶ
    picked = []
    for score, pitch in out:
        if all(abs(pitch - p) > 2.0 for _, p in picked):
            picked.append((score, pitch))
        if len(picked) >= top_n:
            break
    return [p for _, p in picked]


def _cell_std(sm, sq, x0, y0, px, py):
    """積分画像を使って、81マスそれぞれの中の散らばり具合を一度に求める"""
    xs = np.round(x0 + px * np.arange(10)).astype(int)
    ys = np.round(y0 + py * np.arange(10)).astype(int)
    mx, my = max(1, int(px * 0.2)), max(1, int(py * 0.2))
    x1, x2 = xs[:-1] + mx, xs[1:] - mx
    y1, y2 = ys[:-1] + my, ys[1:] - my
    if x1.min() < 0 or y1.min() < 0 or x2.max() >= sm.shape[1] or y2.max() >= sm.shape[0]:
        return None
    if (x2 <= x1).any() or (y2 <= y1).any():
        return None
    # 各マスの合計と二乗和を、積分画像の4隅の引き算で求める
    a = sm[np.ix_(y2, x2)] - sm[np.ix_(y1, x2)] - sm[np.ix_(y2, x1)] + sm[np.ix_(y1, x1)]
    b = sq[np.ix_(y2, x2)] - sq[np.ix_(y1, x2)] - sq[np.ix_(y2, x1)] + sq[np.ix_(y1, x1)]
    n = np.outer(y2 - y1, x2 - x1).astype(np.float64)
    var = b / n - (a / n) ** 2
    return np.sqrt(np.maximum(var, 0))


def _hirate_mask():
    """平手で駒があるマス（True）"""
    board = shogi.Board()
    m = np.zeros((9, 9), dtype=bool)
    for sq in shogi.SQUARES:
        if board.piece_at(sq) is not None:
            m[sq // 9][sq % 9] = True
    return m


def detect_corners_grid_fit(img, debug_path=None):
    """盤が軸に平行なとき用。罫線の周期でマスの大きさを求め、
    「駒のあるマスの並びが平手と一致する」位置を探す。

    ゲーム画面のように罫線が薄くて10本検出できない場合でも、
    駒の並びという強い手がかりで位置を決められる。初期局面が平手であることが前提。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    sm, sq = cv2.integral2(gray.astype(np.float64))
    truth = _hirate_mask()
    n_piece = int(truth.sum())

    pxs = _estimate_pitch(_line_profile(gray, 0))
    pys = _estimate_pitch(_line_profile(gray, 1))
    if not pxs or not pys:
        print("[detect_corners] マスの大きさを推定できませんでした")
        return None

    def fit(x0, y0, px, py):
        rough = _cell_std(sm, sq, x0, y0, px, py)
        if rough is None:
            return -1
        order = np.argsort(rough.ravel())[::-1][:n_piece]
        top = np.zeros(81, dtype=bool)
        top[order] = True
        return int((top.reshape(9, 9) == truth).sum())

    best = None
    for px in pxs:
        for py in pys:
            # まず粗く、次に周辺を細かく探す
            coarse = None
            for y0 in np.arange(0, h - py * 9, 3.0):
                for x0 in np.arange(0, w - px * 9, 3.0):
                    s = fit(x0, y0, px, py)
                    if coarse is None or s > coarse[0]:
                        coarse = (s, x0, y0)
            if coarse is None:
                continue
            for y0 in np.arange(max(0, coarse[2] - 3), coarse[2] + 3.1, 1.0):
                for x0 in np.arange(max(0, coarse[1] - 3), coarse[1] + 3.1, 1.0):
                    s = fit(x0, y0, px, py)
                    if best is None or s > best[0]:
                        best = (s, x0, y0, px, py)

    if best is None or best[0] < 75:
        print(f"[detect_corners] 駒の並びが平手と合いません（{best[0] if best else 0}/81マス）")
        return None
    s, x0, y0, px, py = best
    print(f"[detect_corners] 格子あてはめ: 駒の並びが平手と {s}/81マス一致 "
          f"（1マス {px:.1f}x{py:.1f}px）")
    corners = np.float32([[x0, y0], [x0 + px * 9, y0],
                          [x0 + px * 9, y0 + py * 9], [x0, y0 + py * 9]])
    if debug_path:
        vis = img.copy()
        for i in range(10):
            cv2.line(vis, (int(x0 + px * i), int(y0)), (int(x0 + px * i), int(y0 + py * 9)), (0, 255, 0), 1)
            cv2.line(vis, (int(x0), int(y0 + py * i)), (int(x0 + px * 9), int(y0 + py * i)), (0, 255, 0), 1)
        cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 0, 255), 2)
        os.makedirs(os.path.dirname(debug_path) or ".", exist_ok=True)
        cv2.imwrite(debug_path, vis)
        print(f"[detect_corners] 検出結果を保存: {debug_path}")
    return corners


def detect_corners(image_path, debug_path=None):
    """罫線の枠の四隅を元画像の解像度で返す（TL, TR, BR, BL）。失敗時は None"""
    img = cv2.imread(image_path)
    if img is None:
        print(f"[detect_corners] 画像を読めません: {image_path}")
        return None
    return detect_corners_from_image(img, debug_path)


def detect_corners_from_image(img, debug_path=None):
    """読み込み済みの画像から四隅を求める（動画のフレームを直接渡すとき用）"""
    cands = board_candidates(img)
    if not cands:
        print("[detect_corners] 盤の候補が1つも作れませんでした")
        return None

    passed = [r for r in (check_candidate(img, q) for q in cands) if r is not None]
    print(f"[detect_corners] 候補{len(cands)}個中、罫線10本ずつ取れたのは{len(passed)}個")
    if not passed:
        # 枠が盤の内側に寄って外側の罫線を取り逃している場合があるので、広げて探し直す
        passed = [r for r in (check_candidate_wide(img, q) for q in cands) if r is not None]
        print(f"[detect_corners] 広げて探し直したところ、罫線が揃ったのは{len(passed)}個")
    if not passed:
        # 罫線が薄くて拾えない盤（ゲーム画面など）は、駒の並びから位置を決める
        print("[detect_corners] 罫線での検出に失敗。駒の並びからの検出を試します")
        return detect_corners_grid_fit(img, debug_path)

    passed.sort(key=lambda r: r[0])       # 罫線の間隔が最も揃うものを選ぶ
    _, corners, xs, ys, matrix = passed[0]

    if debug_path:
        vis = img.copy()
        cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 0, 255), 4)
        # 内部の罫線も描いて、ずれていないか目視できるようにする
        inner = []
        for x in xs:
            inner.append([[x, ys[0]], [x, ys[-1]]])
        for y in ys:
            inner.append([[xs[0], y], [xs[-1], y]])
        for seg in inner:
            p = cv2.perspectiveTransform(np.float32([seg]), np.linalg.inv(matrix))[0]
            cv2.line(vis, tuple(p[0].astype(int)), tuple(p[1].astype(int)), (0, 255, 0), 2)
        os.makedirs(os.path.dirname(debug_path) or ".", exist_ok=True)
        cv2.imwrite(debug_path, vis)
        print(f"[detect_corners] 検出結果を保存: {debug_path}")

    return corners


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将棋盤の四隅を自動検出する")
    parser.add_argument("--input", required=True, help="入力画像")
    parser.add_argument("--output", default="data/output/corners.json", help="四隅の保存先")
    parser.add_argument("--debug", help="検出結果を描き込んだ確認用画像の保存先")
    args = parser.parse_args()

    corners = detect_corners(args.input, args.debug)
    if corners is None:
        print("自動検出に失敗しました。rectify_board.py で手動指定してください。")
        raise SystemExit(1)

    # corners.json は既存仕様に合わせて「表示リサイズ後」の座標で保存する
    img = cv2.imread(args.input)
    pts = (corners * display_scale(img)).tolist()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(pts, f)
    print(f"四隅を保存しました: {args.output}")
    print(corners.tolist())
