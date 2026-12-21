"""πai trainer — designed & made by Lee Seong Jun (이성준).

1) 지식 증류: 가이드 문서 지식(knowledge_eval)을 신경망이 먼저 배움
2) self-play: 신경망끼리 대국하며 승패로 학습
3) 승격 테스트: 기존 최고 모델을 이길 때만 교체
4) ONNX 출력: 웹페이지에서 쓸 pi_value.onnx 생성

Colab 사용:
  !pip -q install python-chess onnx
  !python pi_train.py --iters 10 --games 60
"""
import argparse, os, random, time
import numpy as np
import chess, chess.pgn
import torch, torch.nn as nn
from pi_knowledge import encode, teacher_value

RES = {'1-0': 1.0, '0-1': -1.0, '1/2-1/2': 0.0}


class PiNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(832, 512), nn.ReLU(), nn.Linear(512, 128),
                            nn.ReLU(), nn.Linear(128, 1), nn.Tanh())

    def forward(s, x):
        return s.f(x).squeeze(-1)   # 백 기준 승률 -1~+1


@torch.no_grad()
def value_batch(net, xs, dev):
    return net(torch.from_numpy(np.stack(xs)).to(dev)).cpu().numpy()


def pick(net, bd, dev, temp):
    moves = list(bd.legal_moves)
    q = np.zeros(len(moves), np.float32)
    xs, idx = [], []
    for i, m in enumerate(moves):
        bd.push(m)
        if bd.is_checkmate():
            q[i] = 1.0                       # 둔 사람이 이김
        elif bd.is_stalemate() or bd.is_insufficient_material():
            q[i] = 0.0
        else:
            xs.append(encode(bd)); idx.append(i)
        bd.pop()
    if xs:
        v = value_batch(net, xs, dev)
        q[idx] = v if bd.turn else -v        # 둔 사람 기준으로 변환
    if temp <= 0:
        return moves[int(np.argmax(q + np.random.rand(len(q)) * 1e-4))]
    p = np.exp((q - q.max()) / temp)
    return moves[np.random.choice(len(moves), p=p / p.sum())]


def self_play(net, dev, lam, max_plies=160):
    bd, rows = chess.Board(), []
    while not bd.is_game_over(claim_draw=True) and bd.ply() < max_plies:
        rows.append((encode(bd), teacher_value(bd)))
        bd.push(pick(net, bd, dev, 0.15 if bd.ply() < 20 else 0.03))
    res = RES.get(bd.result(claim_draw=True), 0.0)
    return [(x, lam * res + (1 - lam) * t) for x, t in rows], res


def random_positions(n_games):
    out = []
    for _ in range(n_games):
        bd = chess.Board()
        for _ in range(random.randint(10, 80)):
            if bd.is_game_over():
                break
            bd.push(random.choice(list(bd.legal_moves)))
            if random.random() < 0.3:
                out.append((encode(bd), teacher_value(bd)))
    return out


def load_pgn(path, lam):
    """사람 대국(PGN)을 보조 데이터로. 결과 라벨 + 선생님 라벨을 섞음."""
    out = []
    with open(path, encoding='utf-8', errors='ignore') as f:
        while (g := chess.pgn.read_game(f)):
            res = RES.get(g.headers.get('Result', '*'))
            if res is None:
                continue
            bd = g.board()
            for m in g.mainline_moves():
                bd.push(m)
                if random.random() < 0.5:
                    out.append((encode(bd), lam * res + (1 - lam) * teacher_value(bd)))
    return out


def fit(net, data, dev, epochs=4, bs=256, lr=1e-3):
    X = torch.from_numpy(np.stack([d[0] for d in data]))
    Y = torch.tensor([d[1] for d in data], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    net.train()
    for ep in range(epochs):
        perm, tot = torch.randperm(len(X)), 0.0
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]
            loss = nn.functional.mse_loss(net(X[b].to(dev)), Y[b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        print(f'  epoch {ep + 1}/{epochs} loss {tot / len(X):.4f}')
    net.eval()


def arena(new, old, dev, n):
    """new 의 점수율(0~1). 색을 번갈아 n판."""
    score = 0.0
    for g in range(n):
        bd, new_white = chess.Board(), g % 2 == 0
        while not bd.is_game_over(claim_draw=True) and bd.ply() < 200:
            net = new if (bd.turn == new_white) else old
            bd.push(pick(net, bd, dev, 0.1 if bd.ply() < 10 else 0.0))
        r = RES.get(bd.result(claim_draw=True), 0.0)
        score += 0.5 + 0.5 * (r if new_white else -r)
    return score / n


def export_onnx(net, path):
    cpu = PiNet(); cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()}); cpu.eval()
    dummy = torch.zeros(1, 832)
    kw = dict(input_names=['x'], output_names=['v'], dynamic_axes={'x': {0: 'n'}, 'v': {0: 'n'}}, opset_version=17)
    try:
        torch.onnx.export(cpu, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(cpu, dummy, path, **kw)
    print('ONNX 저장:', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=10)
    ap.add_argument('--games', type=int, default=60, help='반복당 self-play 판 수')
    ap.add_argument('--distill-games', type=int, default=3000)
    ap.add_argument('--arena-games', type=int, default=20)
    ap.add_argument('--lam', type=float, default=0.6, help='승패 라벨 비중(나머지는 지식 평가)')
    ap.add_argument('--pgn', nargs='*', default=[], help='사람 대국 PGN 파일들')
    ap.add_argument('--out', default='models')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev)
    ck = os.path.join(a.out, 'best.pt')
    net, best = PiNet().to(dev), PiNet().to(dev)
    buf = []
    for p in a.pgn:
        buf += load_pgn(p, a.lam)
    print('사람 대국 샘플:', len(buf))

    if os.path.exists(ck):
        net.load_state_dict(torch.load(ck, map_location=dev))
    else:
        print('[1/2] 지식 증류')
        fit(net, random_positions(a.distill_games) + buf, dev, epochs=8)
        torch.save(net.state_dict(), ck)
    best.load_state_dict(net.state_dict()); best.eval()
    export_onnx(best, os.path.join(a.out, 'pi_value.onnx'))

    print('[2/2] self-play 강화')
    for it in range(1, a.iters + 1):
        t0, wins = time.time(), 0
        for _ in range(a.games):
            rows, res = self_play(best, dev, a.lam)
            buf += rows; wins += res != 0
        buf = buf[-200000:]
        fit(net, buf, dev)
        sc = arena(net, best, dev, a.arena_games)
        ok = sc >= 0.55
        print(f'iter {it}: 샘플 {len(buf)}, 결정국 {wins}/{a.games}, 신/구 점수율 {sc:.2f} -> {"승격" if ok else "유지"} ({time.time() - t0:.0f}s)')
        if ok:
            best.load_state_dict(net.state_dict()); best.eval()
            torch.save(best.state_dict(), ck)
            export_onnx(best, os.path.join(a.out, 'pi_value.onnx'))
        else:
            net.load_state_dict(best.state_dict())


if __name__ == '__main__':
    main()
