"""πai — chess knowledge module. Designed & made by Lee Seong Jun (이성준).

체스 가이드 문서의 원칙을 점수로 옮긴 평가 함수(선생님)와 보드 인코더.
index.html 의 evaluate() 와 같은 규칙입니다.
"""
import math
import chess
import numpy as np

V = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
     chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def knowledge_eval(bd):
    """센티폰 단위, 백 기준 점수."""
    pm = bd.piece_map()
    pw = {True: [0] * 8, False: [0] * 8}
    und = {True: 0, False: 0}
    mat = 0
    for sq, p in pm.items():
        f, rk = chess.square_file(sq), chess.square_rank(sq)
        rr = rk if p.color else 7 - rk
        if p.piece_type == chess.PAWN:
            pw[p.color][f] += 1
        elif p.piece_type != chess.KING:
            mat += V[p.piece_type]
        if p.piece_type in (chess.KNIGHT, chess.BISHOP) and rr == 0:
            und[p.color] += 1
    end = mat < 2600

    def pf(col, f):
        return pw[col][f] if 0 <= f < 8 else 0

    s = 0
    for sq, p in pm.items():
        me, op, t = p.color, not p.color, p.piece_type
        f, rk = chess.square_file(sq), chess.square_rank(sq)
        rr = rk if me else 7 - rk
        cen = (3.5 - abs(f - 3.5)) + (3.5 - abs(rk - 3.5))
        v = V[t]
        if t == chess.PAWN:
            v += cen * 4 + rr * (12 if end else 5)
            if pw[me][f] > 1:
                v -= 15                                    # 더블 폰
            if not pf(me, f - 1) and not pf(me, f + 1):
                v -= 12                                    # 고립 폰
            if not pw[op][f] and not pf(op, f - 1) and not pf(op, f + 1):
                v += 15 + rr * 6                           # 통과 폰
        elif t == chess.KNIGHT:
            v += cen * 8 + (10 if rr > 0 else -10)         # 중앙·전개
            if 3 <= rr <= 5:                               # 아웃포스트
                pr = rk - 1 if me else rk + 1
                for df in (-1, 1):
                    q = bd.piece_at(chess.square(f + df, pr)) if 0 <= f + df < 8 and 0 <= pr < 8 else None
                    if q and q.piece_type == chess.PAWN and q.color == me:
                        v += 15
                        break
        elif t == chess.BISHOP:
            v += cen * 4 + (10 if rr > 0 else -10)
        elif t == chess.ROOK:
            if not pw[me][f] and not pw[op][f]:
                v += 20                                    # 열린 파일
            elif not pw[me][f]:
                v += 10
            if rr == 6:
                v += 20                                    # 7번째 랭크
        elif t == chess.QUEEN:
            if not end and rr > 0 and und[me] >= 2:
                v -= 30                                    # 퀸 조기 출동
        else:
            if end:
                v += cen * 10                              # 킹 활성화
            else:
                if rr == 0 and f in (6, 2):
                    v += 30                                # 캐슬링
                elif rr > 0:
                    v -= 30
                fr = rk + 1 if me else rk - 1
                for df in (-1, 0, 1):
                    if 0 <= f + df < 8 and 0 <= fr < 8:
                        q = bd.piece_at(chess.square(f + df, fr))
                        if q and q.piece_type == chess.PAWN and q.color == me:
                            v += 10                        # 폰 방패
        s += v if me else -v
    return s


def teacher_value(bd):
    """-1(흑 승) ~ +1(백 승)."""
    if bd.is_checkmate():
        return -1.0 if bd.turn else 1.0
    if bd.is_stalemate() or bd.is_insufficient_material():
        return 0.0
    return math.tanh(knowledge_eval(bd) / 400.0)


def encode(bd):
    """13x8x8(기물 12면 + 차례 1면)을 832 벡터로."""
    x = np.zeros((13, 8, 8), np.float32)
    for sq, p in bd.piece_map().items():
        x[(p.piece_type - 1) + (0 if p.color else 6), sq >> 3, sq & 7] = 1
    if bd.turn:
        x[12] = 1
    return x.reshape(-1)
