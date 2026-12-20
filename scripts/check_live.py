"""녹화한 좌표의 재생과 모의 타격 테스트. 웹캠 연주 성능이나 독립 테스트 점수가 아니다."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import math

import numpy as np

if __package__:
    from . import airdrum as drum
    from .p2_create_dataset import load_raw_keypoints
else:
    import airdrum as drum
    from p2_create_dataset import load_raw_keypoints

ROOT = Path(__file__).resolve().parents[1]


def replay(mode, clips):
    model = drum.load_predictor(mode)
    if model.responsive:
        model.snare_l = False  # 영상에 실제로 찍힌 브이 사인으로 기존 실험을 재현한다.
    print("Replay", mode, "  Clip  First  Kick  Snare  Cymbal  Held")
    for n, (truth, points) in sorted(clips.items()):
        hand = drum.HandPlayer("LEFT", model.responsive)
        count = Counter()
        first = None
        for i, frame in enumerate(points, 1):
            valid = np.isfinite(frame).all()
            if not valid:
                hand.frames.clear()
                continue
            _, _, label = model.predict_details(frame, hand.frames)
            if label and first is None:
                first = i
            count[label] += 1
        print(f"{truth:8s} {n:2d} {str(first):>6}", *(f"{count[k]:6d}" for k in (*drum.KEYS, None)))
    return model


def direction(angle):
    a = math.radians(angle)
    return (0., math.cos(a), -math.sin(a))


def gated(model, clips):
    # 실제 손 모양을 강체 회전해 같은 궤적에서 악기 교체와 타격을 점검한다.
    poses = {clips[n][0]: clips[n][1][10] for n in (31, 32, 33)}
    def rotated(points, angle):
        start = np.array(drum.hand_direction(points))
        end = np.array(direction(angle))
        cross = np.cross(start, end)
        x, y, z = cross
        skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        rot = np.eye(3) + skew + (skew @ skew) / (1 + start @ end)
        return (points @ rot.T).astype(np.float32)

    def new_hand(side):
        hand = drum.HandPlayer(side, True)
        hand.tap.calibrate(direction(0), direction(25))
        return hand

    def feed(h, tick, pose, angle, fps):
        t = tick / fps
        xyz = None if pose is None else rotated(pose, angle)
        h.observe(t, drum.hand_direction(xyz))
        return h.play(t, xyz, None, model, {})

    for fps in (15, 30, 60):
        for a, b in permutations(drum.KEYS, 2):
            h = new_hand("LEFT")
            changes = [(a,0)] * 4 + [(b,angle) for angle in (0,0,5,17,21,6,0,0,5,19,24,0)]
            hits = [feed(h,i,poses[name],deg,fps) for i,(name,deg) in enumerate(changes)]
            assert [n for n in hits if n] == [b,b], (a,b,fps,hits)
            # 중립 한 프레임 뒤에 바로 꺾는 속도에서도 새 악기를 선택할 수 있어야 한다.
            h = new_hand("LEFT")
            changes = [(a,0)] * 4 + [(b,x) for x in (0,17,19,5,0)]
            hits = [feed(h,i,poses[name],deg,fps) for i,(name,deg) in enumerate(changes)]
            assert [n for n in hits if n] == [b], (a,b,fps,hits)
            # 새 모양이 타격선에서 처음 관측되면 이전 소리를 내지 않는다.
            h = new_hand("LEFT")
            changes = [(a,0)] * 4 + [(a,5)] + [(b,20)] * 4
            hits = [feed(h,i,poses[name],deg,fps) for i,(name,deg) in enumerate(changes)]
            assert not any(hits), (a,b,fps,hits)

        hand = new_hand("RIGHT")
        miss = [(poses["CYMBAL"],0)] * 4 + [(None,0)] + [(poses["KICK"],20)] * 3
        assert not any(feed(hand,i,p,a,fps) for i,(p,a) in enumerate(miss))
        left, right = new_hand("LEFT"), new_hand("RIGHT")
        paired = []
        for tick, angle in enumerate([0,0,0,5,18,23,7,0,0,-18,-25,0,0]):
            l = feed(left,tick,poses["KICK"],angle,fps)
            r = feed(right,tick,poses["SNARE"],angle,fps)
            if tick == 2:
                assert drum.DuoSync.window(50, right, True) == 0
            if tick == 3:
                assert drum.DuoSync.window(50, right, True) == 75
            if l or r:
                paired.append((l,r))
        assert paired == [("KICK","SNARE")], paired
    slots = {side:new_hand(side) for side in drum.SIDES}
    slots["LEFT"].observe(0., direction(0))
    assert drum.solo_slot(0.51, slots) == "LEFT"
    assert drum.solo_slot(0.70, slots) == "RIGHT"
    slots["RIGHT"].recalibrate()
    assert drum.solo_slot(0.52, slots) == "LEFT"
    print("[OK] Simulated transitions, repeats, tracking loss, reverse motion and two hands at 15/30/60 fps.")


def check_thumb_index(clips):
    """학습에서 제외한 11번 후반부와 좌우 반전 좌표로 개인 스네어 판정을 점검한다."""
    from collections import deque
    model = drum.load_predictor("live")
    assert model.snare_l
    path = ROOT / "data" / "raw_keypoints" / "SNARE" / "SNARE_11.webm.npz"
    motion = load_raw_keypoints(path)
    for sign in (1, -1):
        points = motion * np.array([sign, 1, 1], dtype=np.float32)
        frames = deque(maxlen=2)
        selected = [model.predict_details(p, frames)[2] for p in points[46:53]]
        assert selected == [None] + ["SNARE"] * 6, selected

        # 엄지만 접거나 검지만 접는 모의 입력, 기존 브이, 실제 촬영한 주먹과 펼친 손
        for ids in (slice(1,5), slice(5,9)):
            one_finger = points[49].copy()
            one_finger[ids] = points[15,ids]
            frames.clear()
            for _ in range(3):
                assert model.predict_details(one_finger, frames)[2] != "SNARE"
        for n, expected in ((31, "KICK"), (32, None), (33, "CYMBAL")):
            frames.clear()
            for sample in clips[n][1][10:14]:
                candidate = model.predict_details(sample, frames)[2]
            assert candidate == expected, (n, candidate)
        # 같은 손목 회전 시험에 L 모양만 교체해 악기 전환, 연타, 양손 동시 타격을 검사한다.
        custom = dict(clips)
        custom[32] = ("SNARE", np.repeat(points[49:50], 11, axis=0))
        gated(model, custom)
    print("[OK] Thumb + index only, mirrored coordinates, isolated fingers and V rejection.")


def main():
    clips = {}
    for path in sorted((ROOT/"data"/"test_keypoints").glob("*/*.npz")):
        n = int(path.name.split("_")[-1].split(".")[0])
        clips[n] = path.parent.name, load_raw_keypoints(path)
    replay("mean", clips)
    model = replay("live", clips)
    gated(model, clips)
    check_thumb_index(clips)

if __name__ == "__main__":
    main()
