# -*- coding: utf-8 -*-
"""合法手フィルタ層

画像認識が出した「変化」を、将棋のルール上ありえるかどうかで検証・修正する。
python-shogi が持つ局面（盤面・持ち駒・手番）を正として保持し、
合法手の中から画像の変化に最も合致するものを採用する。
"""
import os
import cv2
import numpy as np
import shogi

# python-shogi のマス番号は 0=9a, 1=8a, ... 8=1a, 9=9b ... の順。
# 既存の board_result[r][c]（r=段-1, c=0 が 9筋）と完全に一致するため単純計算で変換できる。
def sq_to_rc(sq):
    return sq // 9, sq % 9

def rc_to_sq(r, c):
    return r * 9 + c

def rc_to_pos(r, c):
    """(0-8, 0-8) -> "76" のような 筋段 文字列"""
    return f"{9 - c}{r + 1}"

# 駒種 -> 既存コードの表記
# 成る前と成ったあとの対応。番号の足し算では求められない。
# 歩1〜銀4は +8 で合うが、間に玉8が入るため角6・飛7はずれる（角は14=竜、飛は15で存在しない）。
PROMOTED = {
    shogi.PAWN: shogi.PROM_PAWN, shogi.LANCE: shogi.PROM_LANCE,
    shogi.KNIGHT: shogi.PROM_KNIGHT, shogi.SILVER: shogi.PROM_SILVER,
    shogi.BISHOP: shogi.PROM_BISHOP, shogi.ROOK: shogi.PROM_ROOK,
}
UNPROMOTED = {v: k for k, v in PROMOTED.items()}

TYPE_NAME = {
    shogi.PAWN: "hu", shogi.LANCE: "ky", shogi.KNIGHT: "ke", shogi.SILVER: "gi",
    shogi.GOLD: "ki", shogi.BISHOP: "ka", shogi.ROOK: "hi", shogi.KING: "ou",
    shogi.PROM_PAWN: "to", shogi.PROM_LANCE: "ny", shogi.PROM_KNIGHT: "nk",
    shogi.PROM_SILVER: "ng", shogi.PROM_BISHOP: "um", shogi.PROM_ROOK: "ry",
}

# KIF 表記用の漢字
TYPE_KANJI = {
    shogi.PAWN: "歩", shogi.LANCE: "香", shogi.KNIGHT: "桂", shogi.SILVER: "銀",
    shogi.GOLD: "金", shogi.BISHOP: "角", shogi.ROOK: "飛", shogi.KING: "玉",
    shogi.PROM_PAWN: "と", shogi.PROM_LANCE: "成香", shogi.PROM_KNIGHT: "成桂",
    shogi.PROM_SILVER: "成銀", shogi.PROM_BISHOP: "馬", shogi.PROM_ROOK: "竜",
}
FILE_ZEN = "０１２３４５６７８９"
RANK_KAN = "〇一二三四五六七八九"

# 空マス判定に使う特徴量。駒には文字と輪郭があるのでマスの中がざらつく。
# 盤や駒の「色」は一切使わない（木目の盤や、盤と同系色の木駒でも成立させるため）。
TEXTURE_KEYS = ["std", "edge"]
# 参照マスがほぼ均一なときにゼロ除算しないための下限
TEXTURE_FLOOR = {"std": 2.0, "edge": 0.004}
# 参照マスの基準値の何倍ざらついていたら駒とみなすか。
# 実測では空マスが最大1.20倍、駒のあるマスが最小2.87倍で、間に2.39倍の開きがあった。
TEXTURE_THRESHOLD = 2.0
# 空マスの明るさからこれ以上離れていたら、ざらつきが小さくても空とはみなさない
LEVEL_FLOOR = 12.0

# マスの3分類。駒テンプレートとの一致がこの値未満なら「駒でも空でもない」＝何かが被っている。
# テンプレートは初期局面から作るので、同じ駒でも別のフレームでは一致度が下がる
# （実測で駒マス160個の5%点が0.251）。低めに取り、残ったノイズは判定から除外する。
MATCH_THRESHOLD = 0.25
# これ以上似ていれば、他のテンプレートを見ずに決めてよい（速度のため）
EARLY_BREAK = 0.55
# その盤の駒に比べて輪郭の広がりがこの割合未満なら、駒とみなさない（マウスカーソル対策）。
# 実測（ゲーム画面）では駒の中央値0.47・最小0.32に対しカーソルは0.04だった。
# カーソルの大きさは動画ごとに違うので、絶対値ではなく駒との比で見る。
SPREAD_RATIO = 0.4
# ノイズがこれを超えたら、盤が隠れていて判定できないとみなす
# （実測: 盤がきれいなフレームで数マス、手が写ると50マス以上）
MAX_NOISE_CELLS = 20
# マスの状態。後手の駒は上下逆さまに見えるので、向きで先手・後手を判別できる。
# ただし乱れたフレームでは判別を誤るので、自信の無いマスは CELL_PIECE（側は不明）に留める。
CELL_EMPTY, CELL_PIECE, CELL_NOISE = 0, 1, -1
CELL_SENTE, CELL_GOTE = 2, 3
# 向きを「照合の条件」にするか。False でも向きは読む（下の gote_flags を参照）。
# 条件にすると、向きを読み違えた1マスで手順が全滅する。実測では実物の盤（test.mp4）が
# 3手 -> 1手に落ちた。向きは条件ではなく「そのマスが信用できるか」の判断にだけ使う。
SIDE_STRICT = False
# 先手側テンプレートの最良値と後手側の最良値がこれだけ離れていなければ、向きを決めない。
# 向きを読めないマスは、演出やカーソルが被っている疑いがあるとみなす。
# 必要な差は動画によって違う（誤りが消えるのはゲーム画面で0.15、実物の盤で0.30）が、
# ここでは条件ではなく疑いの目印に使うだけなので、低めに取って構わない。
SIDE_MARGIN = 0.2
# 打った駒の種類を先の画像の見た目で決めるとき、これだけ差があれば決めてよい。
# 実測: 6六の歩打は 歩0.822/銀0.655（差0.167）で正しく、
# 4五の桂打は 香0.733/桂0.615（差0.117）で誤った。この間に置く。
# 差が足りなければ決めず、先読みに任せる。
DROP_TYPE_MARGIN = 0.15


def board_to_array(sboard):
    """shogi.Board -> 既存形式の 9x9 配列（後手は "^" 接頭辞、空きは "empty"）"""
    arr = [["empty" for _ in range(9)] for _ in range(9)]
    for sq in shogi.SQUARES:
        p = sboard.piece_at(sq)
        if p is None:
            continue
        r, c = sq_to_rc(sq)
        name = TYPE_NAME[p.piece_type]
        # 先手の王は既存コードで "gy"（玉）、後手は "ou"（王）
        if p.piece_type == shogi.KING:
            name = "gy" if p.color == shogi.BLACK else "ou"
        arr[r][c] = ("^" + name) if p.color == shogi.WHITE else name
    return arr


def template_key(piece_type, color):
    """テンプレートファイル名の種別キー（例: 先手歩="hu" / 後手歩="g_hu"）を返す。
    成駒（先手と金="to" 等）も同じ規則。初期盤面には無いが、対局中に学習して増やす。"""
    if piece_type == shogi.KING:
        base = "gy" if color == shogi.BLACK else "ou"
    else:
        base = TYPE_NAME[piece_type]
    return ("g_" + base) if color == shogi.WHITE else base


def learn_new_pieces(sboard, cells_dir, template_dir):
    """確定した局面と画像を突き合わせ、まだ知らない駒の見た目を覚える。

    成った駒は裏返って見た目が変わるため、初期盤面から作った40枚には含まれない。
    覚えておかないと以降ずっと「駒でも空でもないマス」＝ノイズと判定されてしまう。
    """
    templates = load_templates(template_dir)
    known = {t["type"] for t in templates}
    cells = load_cells(cells_dir)
    learned = []
    for sq in shogi.SQUARES:
        p = sboard.piece_at(sq)
        if p is None:
            continue
        key = template_key(p.piece_type, p.color)
        if key in known:
            continue
        r, c = sq_to_rc(sq)
        if cells[r][c] is None:
            continue
        cv2.imwrite(os.path.join(template_dir, f"{key}_{rc_to_pos(r, c)}.jpg"), cells[r][c])
        known.add(key)
        learned.append(f"{key}({rc_to_pos(r, c)})")
    return learned


def load_templates(template_dir):
    from recognize_pieces import load_templates_individual
    return load_templates_individual(template_dir)


_CELLS_CACHE = {}      # 直近に読んだセル画像。同じ画像を何度も読み直さないため
_CELLS_ORDER = []
_CELLS_KEEP = 10


def load_cells(cells_dir):
    """セル画像を 9x9 で読み込む（テンプレートと同じ 10%-90% クロップ）"""
    if cells_dir in _CELLS_CACHE:
        return _CELLS_CACHE[cells_dir]
    cells = [[None] * 9 for _ in range(9)]
    for r in range(9):
        for c in range(9):
            path = os.path.join(cells_dir, f"cell_{rc_to_pos(r, c)}.jpg")
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            h, w = img.shape[:2]
            cells[r][c] = img[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]
    _CELLS_CACHE[cells_dir] = cells
    _CELLS_ORDER.append(cells_dir)
    while len(_CELLS_ORDER) > _CELLS_KEEP:
        _CELLS_CACHE.pop(_CELLS_ORDER.pop(0), None)
    return cells


def change_map(cur_cells, prev_cells):
    """前フレームとの画素変化量（マスごとの平均絶対差）"""
    ch = np.zeros((9, 9), dtype=np.float64)
    for r in range(9):
        for c in range(9):
            a, b = cur_cells[r][c], prev_cells[r][c]
            if a is None or b is None:
                continue
            if a.shape != b.shape:
                b = cv2.resize(b, (a.shape[1], a.shape[0]))
            ch[r][c] = float(np.mean(cv2.absdiff(a, b)))
    return ch


def cell_texture(crop):
    """マス中央60%のざらつき具合。駒には文字と輪郭があるので大きくなる"""
    h, w = crop.shape[:2]
    core = crop[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    return {
        "std": float(np.std(core)),
        "edge": float(np.mean(cv2.Canny(core, 50, 150) > 0)),
    }


def edge_spread(crop):
    """マスの中で、輪郭がどれだけ広い範囲に散らばっているかを 0〜1 で返す。

    駒はマスの大部分に輪郭と文字があるので大きくなるが、
    マウスカーソルのような小さなものは一部にしか出ないので小さい。
    実測（ゲーム画面）では駒が最小0.32、カーソルが0.04で完全に分かれた。
    """
    h, w = crop.shape[:2]
    core = crop[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    ys, xs = np.nonzero(cv2.Canny(core, 50, 150))
    if len(xs) < 4:
        return 0.0
    area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
    return float(area) / float(core.shape[0] * core.shape[1])


def empty_baseline(cells, board_array):
    """空だと分かっているマスから「空マスの見え方」の基準を作る。

    どのマスが空かは局面から分かるので、専用の記録を持ち回る必要はない。
    盤ごとに基準が作り直されるため、木目が強い盤では基準も自動的に上がる。
    """
    idx = [(r, c) for r in range(9) for c in range(9)
           if cells[r][c] is not None and board_array[r][c] == "empty"]
    if not idx:
        return None
    feats = [cell_texture(cells[r][c]) for r, c in idx]
    base = {k: max(float(np.percentile([f[k] for f in feats], 95)), TEXTURE_FLOOR[k])
            for k in TEXTURE_KEYS}
    # 明るさも覚えておく。ざらつきが小さくても、空マスと明るさが違えば空ではない
    levels = np.array([float(np.mean(cells[r][c])) for r, c in idx])
    base["_level"] = float(np.median(levels))
    base["_level_tol"] = max(float(np.percentile(np.abs(levels - np.median(levels)), 95)) * 2.5,
                             LEVEL_FLOOR)

    # 駒のあるマスで輪郭がどれだけ広がるかを覚えておく。
    # マウスカーソルのように駒より明らかに小さいものを見分けるのに使う。
    # カーソルの大きさは動画ごとに違うので、その盤の駒との比で判断する。
    on = [(r, c) for r in range(9) for c in range(9)
          if cells[r][c] is not None and board_array[r][c] != "empty"]
    base["_spread"] = float(np.median([edge_spread(cells[r][c]) for r, c in on])) if on else 0.0
    return base


def is_empty(crop, baseline):
    """マスが空かどうかを、空マスの基準に対する相対値で判定する"""
    if baseline is None:
        return False
    f = cell_texture(crop)
    if max(f[k] / baseline[k] for k in TEXTURE_KEYS) >= TEXTURE_THRESHOLD:
        return False
    # 駒が選択されて白く光っている場合、ざらつきは小さくなるが明るさが大きく変わる。
    # 空マスの明るさから離れていれば、空とはみなさない（駒でもないのでノイズになる）
    return abs(float(np.mean(crop)) - baseline["_level"]) <= baseline["_level_tol"]


def match_score(crop, templates, type_key):
    """指定した駒種のテンプレート群に対する最良一致スコア（-1..1）"""
    best = -1.0
    for t in templates:
        if t["type"] != type_key:
            continue
        t_img = cv2.resize(cv2.equalizeHist(t["img"]), (crop.shape[1], crop.shape[0]))
        res = cv2.matchTemplate(cv2.equalizeHist(crop), t_img, cv2.TM_CCOEFF_NORMED)
        _, s, _, _ = cv2.minMaxLoc(res)
        best = max(best, s)
    return best if best > -1.0 else 0.0


def best_match_any(crop, templates):
    """全テンプレート中の最良一致スコア（成駒判定の補助に使う）"""
    best = -1.0
    for t in templates:
        t_img = cv2.resize(cv2.equalizeHist(t["img"]), (crop.shape[1], crop.shape[0]))
        res = cv2.matchTemplate(cv2.equalizeHist(crop), t_img, cv2.TM_CCOEFF_NORMED)
        _, s, _, _ = cv2.minMaxLoc(res)
        best = max(best, s)
    return best if best > -1.0 else 0.0


def prepare_templates(template_images, shape):
    """照合用に、明るさをそろえてサイズを合わせたものを先に作っておく。
    毎回の照合でやると同じ計算を何万回も繰り返すことになる"""
    out = []
    for t in template_images:
        e = cv2.equalizeHist(t)
        if e.shape != shape:
            e = cv2.resize(e, (shape[1], shape[0]))
        out.append(e)
    return out


def classify_cells(cells, template_images, baseline, hint=None, prepared=None, gote=None):
    """81マスを 空 / 先手の駒 / 後手の駒 / ノイズ に分ける。

    空マスの基準に当てはまれば空、どれかの駒に似ていれば駒、
    どちらでもなければ「何かが被っている」＝ノイズ。
    後手の駒は上下逆さまに見えるので、どのテンプレートに一致したかで手番も分かる。

    hint: マスごとに「前回そこで一致したテンプレートの番号」を入れた 9x9 の配列。
          同じマスには前回と同じ駒がある場合が多いので、そこから試すと照合回数が減る。
          その場で更新するので、連続するフレームを処理するときは使い回すこと。
    gote: テンプレートごとに「後手の駒か」を並べた列。省略すると先手後手を区別しない。
    """
    occ = np.full((9, 9), CELL_NOISE, dtype=int)
    tpl = prepared
    n = len(template_images)
    for r in range(9):
        for c in range(9):
            crop = cells[r][c]
            if crop is None:
                continue
            if is_empty(crop, baseline):
                occ[r][c] = CELL_EMPTY
                continue
            if tpl is None:
                tpl = prepare_templates(template_images, crop.shape)
            norm = cv2.equalizeHist(crop)
            first = hint[r][c] if hint is not None else -1
            order = range(n) if first < 0 else [first] + [i for i in range(n) if i != first]
            best, best_i = -1.0, -1
            side_best = [-1.0, -1.0]      # [先手側の最良, 後手側の最良]
            for i in order:
                _, s, _, _ = cv2.minMaxLoc(cv2.matchTemplate(norm, tpl[i], cv2.TM_CCOEFF_NORMED))
                if s > best:
                    best, best_i = s, i
                if gote is not None:
                    k = 1 if gote[i] else 0
                    if s > side_best[k]:
                        side_best[k] = s
                elif best >= EARLY_BREAK:
                    break                  # 向きを見ないなら、十分似た時点で打ち切ってよい
            if best >= MATCH_THRESHOLD and baseline.get("_spread", 0) > 0 \
                    and edge_spread(crop) < baseline["_spread"] * SPREAD_RATIO:
                # 駒テンプレートに似ていても、その盤の駒に比べて輪郭が狭い範囲にしか
                # 無いなら駒ではない。マウスカーソルが駒と誤認され、
                # ありもしない打ちを読む原因になっていた。
                continue                       # ノイズのまま（判定から除外される）
            if best >= MATCH_THRESHOLD:
                # 駒の種類まで含めた最良一致で向きを決めると、
                # 香と桂のように別の駒が僅差で並んだときに取り違える。
                # 先手側どうし・後手側どうしの最良を比べる。
                # 差が小さいときは決めつけず「駒（側は不明）」にしておく。
                # 全マスに向きを強制すると、乱れた1マスで候補が全滅してしまう。
                if gote is None or abs(side_best[0] - side_best[1]) < SIDE_MARGIN:
                    occ[r][c] = CELL_PIECE
                else:
                    occ[r][c] = CELL_GOTE if side_best[1] > side_best[0] else CELL_SENTE
                if hint is not None:
                    hint[r][c] = best_i
    return occ


def expected_occupancy(sboard):
    """局面から「どのマスに、どちらの駒があるか」を作る"""
    occ = np.full((9, 9), CELL_EMPTY, dtype=int)
    for sq in shogi.SQUARES:
        p = sboard.piece_at(sq)
        if p is not None:
            r, c = sq_to_rc(sq)
            if not SIDE_STRICT:
                occ[r][c] = CELL_PIECE      # 向きを問わない（照合では「駒がある」だけを見る）
            else:
                occ[r][c] = CELL_GOTE if p.color == shogi.WHITE else CELL_SENTE
    return occ


def gote_flags(templates):
    """テンプレートごとに「後手の駒か」を並べる（ファイル名が g_ で始まる）。

    向きは常に読む。ただし読んだ結果を照合の条件にはしない（SIDE_STRICT を参照）。
    使い道は「向きを決められないマス＝何かが被っている疑いがある」という目印で、
    ありもしない打ちを読んでしまう場面を防ぐのに使う。
    """
    return [t["type"].startswith("g_") for t in templates]


def occupancy_matches(occ, expected, known):
    """判定できたマスだけを見て、駒の配置が一致するか調べる。

    向きを決めきれなかったマス（CELL_PIECE）は「駒がある」ことだけを見る。
    向きまで分かったマスは先手・後手まで一致していなければならない。
    これが効くのは、たとえば「先手が5三に銀を打つ」と「後手が5三に角を打つ」のように、
    どのマスが埋まるかだけでは全く区別がつかない場面である。
    """
    return occupancy_diff(occ, expected, known) == 0


def occupancy_diff(occ, expected, known):
    """判定できたマスのうち、実際に食い違っている数を返す。

    向きを決めきれなかったマス（CELL_PIECE）は「駒がある／無い」だけを比べる。
    単純な != で数えると、向きまで読めた駒がすべて食い違い扱いになってしまう。
    """
    o, e = occ[known], expected[known]
    vague = (o == CELL_PIECE) | (e == CELL_PIECE)
    on = (o != CELL_EMPTY) != (e != CELL_EMPTY)
    return int(np.sum(np.where(vague, on, o != e)))


def move_sequences_matching(sboard, occ, known, max_depth=2, sure=None):
    """指した結果の駒の配置が、画像から読み取った配置と一致する手順を返す。

    駒の種類は見ずに「どのマスが埋まっているか」だけで絞るので、
    見た目の判定に頼らずに候補を大幅に減らせる。
    ノイズと判定されたマスは分からないものとして比較から外す。

    1手で説明できればそれを優先し、できなければ2手の組を探す。
    手番の間隔が短くて、片方の手の直後だけクリアな画像が撮れなかった場合に効く。
    配置が完全に一致することを条件にするので、深さを増やしても誤りが入りにくい。

    sure: 向きまで判別できたマス（known より狭い）。
    深さを増やす前に、こちらだけで説明できないかを試す。
    盤に演出やカーソルが重なると、空マスが「駒らしいが向きが読めない」状態になり、
    それを駒と信じたまま深さを増やすと、ありもしない打ちを作ってしまう。
    実例として、演出の帯が横切ったマスに後手の角を打たせて手番までずらしたことがある。
    深さを増やすより、怪しいマスを外して浅く説明するほうが安全である。
    """
    masks = [known] if sure is None else [known, sure]
    for depth in range(1, max_depth + 1):
        for mask in masks:
            found = []

            def walk(seq):
                if len(seq) == depth:
                    if occupancy_matches(occ, expected_occupancy(sboard), mask):
                        found.append(list(seq))
                    return
                for move in sboard.legal_moves:
                    sboard.push(move)
                    seq.append(move)
                    walk(seq)
                    seq.pop()
                    sboard.pop()

            walk([])
            if found:
                return found
    return []


def score_move(move, sboard, cur_cells, baseline, ch, maxc, templates):
    """合法手 1 手が画像の変化とどれだけ合致するかを採点する"""
    tr, tc = sq_to_rc(move.to_square)
    ct = ch[tr][tc] / maxc
    score = 0.0
    detail = {}

    if move.from_square is None:
        # 打ち：移動元のマスが無いので、移動元由来の点は基準値で補う
        score += 1.0 + 1.5 * ct
        piece_type = move.drop_piece_type
        color = sboard.turn
    else:
        fr, fc = sq_to_rc(move.from_square)
        cf = ch[fr][fc] / maxc
        score += cf                                       # 移動元が変化しているか
        # 駒が動いた以上、移動元と移動先は「どちらも」変化しているはず。
        # 片方しか変化していない手を弾くため、小さい方の変化量を重く見る。
        score += 1.5 * min(cf, ct)
        # 駒が移動した以上、移動元は必ず空になる（打ち以外）。
        # 空になっていない手は矛盾なので減点する。空判定自体も誤りうるため除外まではしない。
        if cur_cells[fr][fc] is not None:
            if is_empty(cur_cells[fr][fc], baseline):
                score += 0.6
            else:
                score -= 1.0
        detail["from_change"] = round(ch[fr][fc], 1)
        p = sboard.piece_at(move.from_square)
        piece_type = p.piece_type
        color = p.color
        if move.promotion:
            piece_type = PROMOTED[piece_type]

    score += ct                                           # 移動先が変化しているか
    detail["to_change"] = round(ch[tr][tc], 1)

    crop = cur_cells[tr][tc]
    if crop is not None:
        key = template_key(piece_type, color)
        if move.promotion:
            # 成った駒は「成る前の駒に見えないこと」を根拠にする。
            # 成った駒のテンプレートを学習していても、そちらとの照合は使わない。
            # 枚数が1〜2枚しかなく、照明や角度が変わると一致しないためである。
            # 実測では、3手目に1枚だけ学習した馬と照合したせいで、9手目の正しい
            # 「角成」を落として「角」と読み、そこから棋譜が総崩れになった。
            # 成らない手なら同じマスで元の駒に見えるはずなので、これで両者を分けられる。
            m = match_score(crop, templates, template_key(UNPROMOTED[piece_type], color))
            score += 1.2 * (1.0 - m)
            detail["match"] = f"成り(元の駒との一致 {m:.2f})"
        elif any(t["type"] == key for t in templates):
            m = match_score(crop, templates, key)
            score += 1.2 * m                              # 移動先がその駒に見えるか
            detail["match"] = m
        else:
            # まだ見たことのない駒。既知のどの駒にも似ていないほど、その駒である見込みが高い
            m = max(0.0, 1.0 - best_match_any(crop, templates))
            score += 0.3 * m
            detail["match"] = None

    return score, detail


def read_occupancy(sboard, cells, template_images, gote=None):
    """画像から駒の配置を読む。判定できたマスの印も返す。

    配置は画像から読むものなので、どの候補手を仮定しても結果は同じ。
    候補ごとに読み直さず、一度読んで使い回す。
    """
    baseline = empty_baseline(cells, board_to_array(sboard))
    if baseline is None:
        return None, None
    occ = classify_cells(cells, template_images, baseline, gote=gote)
    known = occ != CELL_NOISE
    if int(np.sum(~known)) > MAX_NOISE_CELLS:
        return None, None      # 盤が隠れすぎていて判定材料にならない
    return occ, known


def verify_sequence(sboard, seq, future_cells, template_images, gote=None):
    """この手順を指したとして、先の画像と辻褄が合うか確かめる。

    占有が1マスでも誤ると「1手では説明できない」となり、2手の組み合わせで
    無理に辻褄を合わせてしまう。実例として、実際は1手だけの場面を2手と読み、
    存在しない手を作ったうえ手番までずれたことがある。
    まとめ読みは疑わしいので、先の画面と矛盾しないかを必ず確かめる。
    """
    for mv in seq:
        sboard.push(mv)
    try:
        checked = 0
        for cells in future_cells:
            occ, known = read_occupancy(sboard, cells, template_images, gote)
            if occ is None:
                continue          # その画像では判定できない。次を見る
            checked += 1
            if occupancy_matches(occ, expected_occupancy(sboard), known):
                return True
            # 先の画像が何手進んでいるかは分からないので、少し深めに探す
            if move_sequences_matching(sboard, occ, known, max_depth=3):
                return True
        # どの画像でも説明できなかったときだけ却下する。
        # 1枚で決めつけると、たまたま乱れた画像で正しい読みまで落としてしまう。
        return checked == 0
    finally:
        for _ in seq:
            sboard.pop()


def drops_confirmed(sboard, seq, future_cells, template_images, gote=None):
    """手順に含まれる「打ち」が、先の画像にも残っているかを確かめる。

    盤に重なったもの（マウスカーソル、演出の帯、成／不成の選択ダイアログ）を
    駒と読み違えると、必ず「打ち」として現れる。駒を無から作れるのは打ちだけで、
    移動や取りは移動元の変化も要求されるため、重なりでは作れないからである。
    実際、これまでの捏造はすべて打ちだった（７五角打・６三角打・７四銀打）。

    そして本当に打った駒は次の画像にも同じマスに残るが、重なっていたものは消える。
    見た目を一切知らずに見分けられるので、別の将棋ゲームでもそのまま通じる。
    """
    targets = [sq_to_rc(m.to_square) for m in seq if m.from_square is None]
    if not targets:
        return True
    for mv in seq:
        sboard.push(mv)
    try:
        for cells in future_cells:
            occ, known = read_occupancy(sboard, cells, template_images, gote)
            if occ is None:
                continue
            judged = [(r, c) for r, c in targets if known[r][c]]
            if not judged:
                continue          # そのマスをまだ判定できない。次の画像を見る
            return all(occ[r][c] != CELL_EMPTY for r, c in judged)
        return True               # 先の画像で確かめられないなら疑わない
    finally:
        for _ in seq:
            sboard.pop()


def drop_type_score(sboard, seq, cells, templates):
    """手順に含まれる打ちについて、その駒種が指定の画像でどれだけ似ているかを返す。

    **どの駒を打ったかは、駒の配置では決して分からない。** 持ち駒に歩と銀があれば、
    どちらを打っても「そのマスに駒が現れる」だけで変化は同じである。
    しかも打った直後のマスは白く光っていて駒種を読みにくいので、先の画像を使う。
    """
    drops = [m for m in seq if m.from_square is None]
    if not drops:
        return None
    for mv in seq:
        sboard.push(mv)
    try:
        vals = []
        for m in drops:
            r, c = sq_to_rc(m.to_square)
            p = sboard.piece_at(m.to_square)
            if cells[r][c] is None or p is None:
                continue          # 読めない、またはもう取られている
            vals.append(match_score(cells[r][c], templates,
                                    template_key(p.piece_type, p.color)))
        return float(np.mean(vals)) if vals else None
    finally:
        for _ in seq:
            sboard.pop()


def choose_drop_type(sboard, seqs, future_cells, templates):
    """打った駒の種類を、先の画像の多数決で決める。

    どの画像が使えるかは場面による。打った直後のマスは光っていて読めず、
    実測（4五の桂打）では1枚先で香0.733/桂0.615 と香が勝っていたのに、
    3枚先では桂0.802/香0.571 と逆転して明確になった。

    **打った駒がもうそのマスに無い画像は使わない。** 取られたり動いたりした後の
    マスはどの駒にも似ておらず、駒種を何も語らない。それでも候補どうしの差は
    偶然大きくなることがある。実測（ゲーム画面の6五への香打）では、駒が残っている
    4枚すべてで香が1位だったのに、駒が消えた後の画像で差が最大になり、
    そこだけを見て角と誤った。**差が大きいことと、判断材料があることは別である。**

    使える画像が決まったら、その多数決で決める。1枚に賭けると、
    光っている画像や隠れた画像がたまたま選ばれたときに全体が狂う。

    戻り値は (決まった手順, 残した候補)。
    決まらなくても**明らかに劣る駒は捨てる**。ここで諦めて採点に任せると、
    最も当てにならない「打った直後の画像」で決まってしまう。
    """
    rows = []
    for cells in future_cells:
        vals = [(drop_type_score(sboard, s, cells, templates), s) for s in seqs]
        if any(v is None for v, _ in vals):
            continue              # この画像では確かめられない候補がある
        rows.append(sorted(vals, key=lambda x: -x[0]))
    # 1位でさえ駒に見えない画像は、打った駒がもうそこに無い
    usable = [r for r in rows if r[0][0] >= MATCH_THRESHOLD]
    if not usable:
        return None, seqs

    # 駒が最もはっきり見えている画像で決める。差が最大の画像ではない。
    # 差が大きいことと、判断材料があることは別である。
    clear = max(usable, key=lambda r: r[0][0])
    if clear[0][0] - clear[1][0] >= DROP_TYPE_MARGIN:
        return clear[0][1], [clear[0][1]]

    # 僅差なら、使える画像すべての多数決に回す。
    # 実測（ゲーム画面の6五への香打）では最も鮮明な画像でも差0.118しかなかったが、
    # 使える4枚すべてで香が1位だった。
    wins = {id(s): 0 for s in seqs}
    for r in usable:
        wins[id(r[0][1])] += 1
    # 全会一致のときだけ決める。割れる場面は本当に見分けが付いていないので、
    # ここで決めずに先読みと採点に任せる。実測（7五への打ち）では角と銀が
    # 最大でも0.094しか違わず、無理に決めると誤る。
    top = max(seqs, key=lambda s: wins[id(s)])
    if len(usable) >= 2 and wins[id(top)] == len(usable):
        return top, [top]

    # 決まらないときは、使える画像での平均で明らかに劣る候補だけ捨てる
    mean = {id(s): sum(v for r in usable for v, t in r if t is s) / len(usable)
            for s in seqs}
    best = max(mean.values())
    kept = [s for s in seqs if mean[id(s)] >= best - DROP_TYPE_MARGIN]
    return None, (kept or seqs)


def narrow_by_future(sboard, seqs, future_cells, template_images, gote=None, limit=6):
    """候補が複数あるとき、先の画像も見て絞り込む。

    誤った手を指すと、その先の画像がいずれ説明できなくなる。
    駒の種類の見た目で選ぶより確実で、1枚で決まらなければ2枚目、3枚目と見ていく。
    1つに絞れた時点で打ち切るので、たいていは1〜2枚で済む。
    """
    if len(seqs) > limit:
        return seqs
    for cells in future_cells:
        if len(seqs) <= 1:
            break
        occ, known = read_occupancy(sboard, cells, template_images, gote)
        if occ is None:
            continue
        survivors = []
        for seq in seqs:
            for mv in seq:
                sboard.push(mv)
            try:
                ok = (occupancy_matches(occ, expected_occupancy(sboard), known)
                      or bool(move_sequences_matching(sboard, occ, known)))
            finally:
                for _ in seq:
                    sboard.pop()
            if ok:
                survivors.append(seq)
        if survivors:
            seqs = survivors
    return seqs


def analyze(sboard, cur_cells_dir, prev_cells_dir, template_dir, top_n=3,
            next_cells_dirs=None, past_boards=None):
    """画像1枚を読み、局面が1手進んだかどうかを判定する。

    戻り値: (status, move, detail)
      status = "move"        1手進んだ。move が指し手
             = "no_change"   駒の配置が前と同じ。指されていない
             = "occluded"    手などが盤に被っていて判定できない
             = "unexplained" 配置は変わったが、1手では説明できない

    駒の種類ではなく「どのマスが埋まっているか」で候補を絞るのが要点。
    候補が複数残ったときだけ、見た目と変化量による採点で決める。
    """
    templates = load_templates(template_dir)
    cur_cells = load_cells(cur_cells_dir)
    baseline = empty_baseline(cur_cells, board_to_array(sboard))
    if baseline is None:
        return "occluded", None, {"reason": "空マスの基準を作れない"}

    gote = gote_flags(templates)
    occ = classify_cells(cur_cells, [t["img"] for t in templates], baseline, gote=gote)
    known = occ != CELL_NOISE
    n_noise = int(np.sum(~known))
    if n_noise > MAX_NOISE_CELLS:
        return "occluded", None, {"noise": n_noise}

    before = expected_occupancy(sboard)
    if occupancy_matches(occ, before, known):
        return "no_change", None, {"noise": n_noise}

    # 画面の更新が追いつかず、少し前の局面が映っていることがある。
    # 実測では ▲同桂 の直後に、取られたはずの桂がまだ元のマスに見えていた。
    # それを「駒が現れた」と解釈すると、ありもしない打ちを読んでしまう。
    for old in (past_boards or []):
        if occupancy_matches(occ, old, known):
            return "stale", None, {"noise": n_noise}

    # 向きまで判別できたマス。演出やカーソルが重なったマスはここから外れる
    sure = (known & (occ != CELL_PIECE)) if gote is not None else None
    seqs = move_sequences_matching(sboard, occ, known, sure=sure)
    if not seqs:
        return "unexplained", None, {
            "changed": occupancy_diff(occ, before, known), "noise": n_noise}
    future = [load_cells(d) for d in (next_cells_dirs or []) if os.path.exists(d)]

    # 打ちを含む候補は、その駒が先の画像にも残っているかを確かめる。
    # 盤に重なったものを駒と読み違えた候補は、ここで落ちる。
    if future:
        imgs = [t["img"] for t in templates]
        kept = [s for s in seqs if drops_confirmed(sboard, s, future, imgs, gote)]
        if not kept:
            return "unexplained", None, {"dropped": [s[0].usi() for s in seqs][:3],
                                         "noise": n_noise}
        seqs = kept

    # どの駒を打ったかは配置では決まらないので、先の画像の見た目で決める。
    # ここだけは見た目を先読みより先に使う。駒種については見た目が直接の証拠であり、
    # 先読み（narrow_by_future）は2手までしか探索しないので、数枚先の決定的な画像に
    # 届かないためである（4五の桂打を示す画像は4手先にあった）。
    # 候補がすべて打ちを含むときだけ比べる（打ちと移動を混ぜて比べても意味が無い）。
    if len(seqs) > 1 and future and all(any(m.from_square is None for m in s) for s in seqs):
        picked, seqs = choose_drop_type(sboard, seqs, future, templates)
        if picked is not None:
            return "move", picked, {"candidates": len(seqs), "depth": len(picked),
                                    "drop_type": True}

    if len(seqs) == 1:
        # まとめ読みを先の画像で検証する案（verify_sequence）は不採用。
        # 先の画像が何手進んでいるか分からないため、正しい読みまで却下してしまう。
        return "move", seqs[0], {"candidates": 1, "depth": len(seqs[0])}

    # 同じ配置になる手順が複数ある（成る／成らない、同じマスに複数の駒が動ける等）。
    # まず次の画像を見て絞る。ここで誤ると以降がすべて破綻するので、
    # 見た目の判定より先に、次の局面と辻褄が合うかを確かめる。
    n_before = len(seqs)
    narrowed = False
    if future:
        seqs = narrow_by_future(sboard, seqs, future, [t["img"] for t in templates], gote)
        narrowed = len(seqs) < n_before
        if len(seqs) == 1:
            return "move", seqs[0], {"candidates": n_before, "depth": len(seqs[0]),
                                     "narrowed": True}

    # それでも決まらなければ、見た目と変化量で決める。手順の1手目だけを比べれば足りる。
    prev_cells = load_cells(prev_cells_dir)
    ch = change_map(cur_cells, prev_cells)
    maxc = max(float(ch.max()), 1e-6)
    ranking = []
    for seq in seqs:
        s, d = score_move(seq[0], sboard, cur_cells, baseline, ch, maxc, templates)
        ranking.append((seq, s, d))
    ranking.sort(key=lambda x: x[1], reverse=True)
    return "move", ranking[0][0], {
        "candidates": n_before, "remaining": len(seqs), "narrowed": narrowed,
        "depth": len(ranking[0][0]),
        "ranking": [(s[0], sc, d) for s, sc, d in ranking[:top_n]]}


def kif_move(sboard, move, prev_to=None):
    """KIF形式の指し手1つ分（手数と消費時間は付けない。sboard は push 前の局面）。

    KIF では手番が手数の偶奇で分かるので ▲△ は書かない。
    直前の手と同じマスに指したときは「同　」と書く（全角空白を入れるのが決まり）。
    """
    tr, tc = sq_to_rc(move.to_square)
    dst = "同　" if move.to_square == prev_to else FILE_ZEN[9 - tc] + RANK_KAN[tr + 1]
    if move.from_square is None:
        return f"{dst}{TYPE_KANJI[move.drop_piece_type]}打"
    p = sboard.piece_at(move.from_square)
    fr, fc = sq_to_rc(move.from_square)
    return f"{dst}{TYPE_KANJI[p.piece_type]}{'成' if move.promotion else ''}({rc_to_pos(fr, fc)})"


def to_kif(sboard, move, move_number):
    """指し手を KIF 風の日本語表記にする（sboard は push 前の局面）"""
    side = "▲" if sboard.turn == shogi.BLACK else "△"
    tr, tc = sq_to_rc(move.to_square)
    dst = FILE_ZEN[9 - tc] + RANK_KAN[tr + 1]
    if move.from_square is None:
        return f"{move_number} {side}{dst}{TYPE_KANJI[move.drop_piece_type]}打"
    p = sboard.piece_at(move.from_square)
    name = TYPE_KANJI[p.piece_type]
    suffix = "成" if move.promotion else ""
    fr, fc = sq_to_rc(move.from_square)
    return f"{move_number} {side}{dst}{name}{suffix}({rc_to_pos(fr, fc)})"
