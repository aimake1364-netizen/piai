"""CPU 전용 테스트 (GitHub Actions에서 실행). Made by Lee Seong Jun."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
from pi_knowledge import knowledge_eval, teacher_value, encode

def play(moves):
    b = chess.Board()
    for m in moves: b.push_san(m)
    return b

assert knowledge_eval(chess.Board()) == 0
assert encode(chess.Board()).shape == (832,)
good = knowledge_eval(play(["e4","e5","Nf3","Nc6","Bc4","Bc5","O-O"]))
early_q = knowledge_eval(play(["e4","e5","Qh5","Nc6","Qf3"]))
assert good > early_q, (good, early_q)          # 전개·캐슬링 > 퀸 조기 출동
assert teacher_value(play(["f3","e5","g4","Qh4"])) == -1.0   # 체크메이트(흑 승)
print("모든 테스트 통과")
