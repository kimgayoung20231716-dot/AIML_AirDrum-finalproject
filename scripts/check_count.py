"""COUNT 모드 회귀 검사. 새 데이터의 손가락 1·2·3개 프레임과 합성한 주먹·펼친 손을 구분한다."""
from pathlib import Path
from itertools import product
import numpy as np
if __package__:
    from .finger_count import FingerCounter, finger_pattern, NOTES
    from .p2_create_dataset import load_raw_keypoints
else:
    from finger_count import FingerCounter, finger_pattern, NOTES
    from p2_create_dataset import load_raw_keypoints

ROOT = Path(__file__).resolve().parents[1]


def poses():
    """새 데이터(손가락 1·2·3개)의 실제 테스트 프레임과 합성한 주먹·펼친 손을 쓴다."""
    if __package__:
        from .check_count_sensitivity import hand
    else:
        from check_count_sensitivity import hand

    def read(folder, name, index):
        path = ROOT / "data" / folder / name.split("_")[0] / (name + ".webm.npz")
        return load_raw_keypoints(path)[index]

    # 새 데이터에는 주먹과 네 손가락을 모두 편 영상이 없어 두 자세만 합성한다.
    fist, palm = hand("0000"), hand("1111")
    one = read("test_keypoints", "KICK_31", 10)
    two = read("test_keypoints", "SNARE_32", 10)
    three = read("test_keypoints", "CYMBAL_33", 10)
    return fist, one, two, three, palm


def main():
    samples = poses()
    assert [finger_pattern(p) for p in samples] == ["0000","1000","1100","1110","1111"]
    # 엄지 위치, 좌우, 크기와 방향을 바꿔도 같은 모양이다.
    for i, pose in enumerate(samples):
        for thumb in (samples[0], samples[4]):
            for mirror in (-1, 1):
                p = pose.copy()
                p[1:5] = thumb[1:5]
                p = p[:,[2,0,1]] * [mirror,1,1] * 0.16 + np.array([0.4,1,-1.0])
                assert finger_pattern(p) == "1"*i+"0"*(4-i)
    def run(seq, fps=30):
        gate = FingerCounter()
        return [n for k, i in enumerate(seq)
                if (n := gate.step(k / fps, None if i is None else samples[i]))]
    for fps in (15,30,60):
        rest = [0]*4
        for i, j in product((1,2,3), repeat=2):
            assert run([i]*12, fps) == []
            assert run(rest + [i]*15 + [j]*10, fps) == [NOTES[i]]
            assert run(rest + [i]*10 + rest + [j]*10, fps) == [NOTES[i],NOTES[j]]
            assert run(rest + [i]*10 + [0] + [j]*10, fps) == [NOTES[i]]
            assert run(rest + [i]*10 + [None]*16 + [j]*10, fps) == [NOTES[i]]
        assert run(rest + [4]*15 + [3]*8 + [2]*8 + [1]*8, fps) == []
        assert run(rest + [1,2] + [3]*12, fps) == ["CYMBAL"]
        assert run(rest + [1]*8 + rest + [1]*8, fps) == ["KICK","KICK"]
        assert run(rest * 10, fps) == []
        left, right = FingerCounter(), FingerCounter()
        events = []
        for tick,(a,b) in enumerate([(0,0)]*6 + [(1,2)]*10 + [(0,2)]*6 + [(3,2)]*10):
            pair = (left.step(tick/fps,samples[a]), right.step(tick/fps,samples[b]))
            if any(pair):events.append(pair)
        assert events == [("KICK","SNARE"),("CYMBAL",None)],events
    # 새 테스트 영상의 실제 관절을 주먹 4프레임 뒤에 15fps로 재생하면 해당 악기가 한 번만 울려야 한다.
    for name, note in (("KICK_31", "KICK"), ("SNARE_32", "SNARE"), ("CYMBAL_33", "CYMBAL")):
        clip = load_raw_keypoints(ROOT / "data" / "test_keypoints" / note / (name + ".webm.npz"))
        gate = FingerCounter()
        seq = [samples[0]] * 4 + list(clip)
        actual = [n for idx, p in enumerate(seq) if (n := gate.step(idx / 15, p))]
        assert actual == [note], (name, actual)
    print("[OK] 테스트 31·32·33번 관절 재생에서 킥·스네어·심벌 각 1회")
    print("[OK] 양손 동시 입력, 주먹 복귀, 유지, 전환, 연타, 추적 중단 점검 (15, 30, 60fps)")

if __name__ == "__main__":
    main()
