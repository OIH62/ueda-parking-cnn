"""제출된 원본 사진과 칸별 기록으로 발표의 숫자를 다시 집계한다."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# JSON 파일을 읽어 파이썬 값으로 바꾼다.
def read_json(path):
    return json.loads(path.read_bytes())


# 아침·낮·밤 사진마다 빈자리, 주차 중, 보류 칸의 수를 센다.
def scene_counts():
    folder = ROOT / "data" / "ueda-history"
    manifest = read_json(folder / "manifest.json")
    predictions = read_json(folder / "inference.json")
    for frame in manifest["frames"]:
        digest = sha256((folder / frame["file"]).read_bytes()).hexdigest()
        if digest != frame["sha256"]:
            raise ValueError(f"{frame['file']} 원본 사진의 해시가 일치하지 않습니다.")
        bays = predictions["frames"][digest]["result"]["bays"]
        counts = Counter(bay["state"] for bay in bays)
        print(f"{frame['period']} ({len(bays)}칸)  빈자리 {counts['vacant']}  "
              f"주차 중 {counts['occupied']}  보류 {counts['unknown']}")


# 모델의 판정과 사람이 확인한 결과가 일치하는지 구분한다.
def outcome(label, prediction):
    if label == "unclear":
        return "육안 불명"
    if prediction in {"unknown", "unobservable"}:
        return "보류"
    if label == prediction:
        return "일치"
    return "빈자리로 오판" if prediction == "vacant" else "주차 중으로 오판"


# 판정 기준을 바꾸기 전후의 오판 수와 재검사 결과를 집계한다.
def validation_counts():
    frames = read_json(ROOT / "results" / "ueda-recovery-check.json")["frames"]
    observations = [bay for frame in frames for bay in frame["bays"]]
    print(f"\n칸별 판정 기준 비교 · 사진 {len(frames)}장, 관측 {len(observations)}건")
    for key, caption in [("before", "변경 전"), ("after", "변경 후")]:
        counts = Counter(outcome(bay["visual"], bay[key]) for bay in observations)
        print(caption, " / ".join(f"{name} {counts[name]}" for name in
              ("일치", "빈자리로 오판", "주차 중으로 오판", "보류", "육안 불명")))

    frames = read_json(ROOT / "results" / "ueda-review-check.json")["frames"]
    initial = sum(frame["initialUnknown"] for frame in frames)
    changes = [change for frame in frames for change in frame["reviewChanges"]]
    correct = sum(change["state"] == change["visual"] for change in changes)
    print(f"\n보류 칸 재분석 · 보류 {initial}건 중 추가 판정 {len(changes)}건, "
          f"육안과 일치 {correct}건, 최종 보류 {initial - len(changes)}건")


if __name__ == "__main__":
    scene_counts()
    validation_counts()
