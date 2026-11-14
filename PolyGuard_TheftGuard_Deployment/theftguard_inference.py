import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class TheftGuardMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(x.mean(dim=1))


class TheftGuard:
    def __init__(self, model_dir=None, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        base = Path(model_dir or Path(__file__).parent / "models")

        checkpoint = torch.load(
            base / "theftguard_mlp_best.pt",
            map_location="cpu",
            weights_only=True
        )

        self.model = TheftGuardMLP().to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()

        backbone_weights = torch.load(
            base / "resnet18_backbone.pt",
            map_location="cpu",
            weights_only=True
        )

        self.backbone.load_state_dict(backbone_weights)
        self.backbone = self.backbone.to(self.device).eval()

        self.feature_mean = checkpoint["feature_mean"].to(self.device)
        self.feature_std = checkpoint["feature_std"].to(self.device)

        self.preprocess = ResNet18_Weights.DEFAULT.transforms()
        self.num_frames = 16

    def _extract_features(self, frames):
        tensors = []

        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            tensor = torch.from_numpy(
                rgb.copy()
            ).permute(2, 0, 1)

            tensors.append(self.preprocess(tensor))

        batch = torch.stack(tensors).to(self.device)

        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):
                    features = self.backbone(batch)
            else:
                features = self.backbone(batch)

        return features.float().unsqueeze(0)

    @torch.inference_mode()
    def predict_frames(self, frames, threshold=0.5):
        if len(frames) != self.num_frames:
            raise ValueError("Exactly 16 frames are required.")

        features = self._extract_features(frames)

        features = (
            features - self.feature_mean
        ) / self.feature_std

        logits = self.model(features)

        score = torch.softmax(logits, dim=1)[0, 1].item()

        return {
            "shoplifting_score": round(float(score), 4),
            "prediction": (
                "potential_shoplifting"
                if score >= threshold else "normal"
            ),
            "review_required": bool(score >= threshold)
        }

    def predict_video(
        self,
        video_path,
        window_seconds=4,
        stride_seconds=2,
        threshold=0.5
    ):
        if window_seconds <= 0 or stride_seconds <= 0:
            raise ValueError("Window and stride must be positive.")

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise RuntimeError("Invalid video metadata.")

        window_frames = max(1, round(window_seconds * fps))
        stride_frames = max(1, round(stride_seconds * fps))

        if total_frames <= window_frames:
            starts = [0]
        else:
            starts = list(
                range(
                    0,
                    total_frames - window_frames + 1,
                    stride_frames
                )
            )

            final_start = total_frames - window_frames

            if starts[-1] != final_start:
                starts.append(final_start)

        results = []

        try:
            for start in starts:
                end = min(start + window_frames, total_frames)

                indices = np.linspace(
                    start, end - 1, self.num_frames
                ).astype(int)

                frames = []

                for index in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    success, frame = cap.read()

                    if not success:
                        raise RuntimeError(
                            f"Cannot decode frame {index}"
                        )

                    frames.append(frame)

                result = self.predict_frames(
                    frames, threshold=threshold
                )

                result["start_sec"] = round(start / fps, 2)
                result["end_sec"] = round(end / fps, 2)

                results.append(result)
        finally:
            cap.release()

        return results


def main():
    parser = argparse.ArgumentParser(
        description="PolyGuard TheftGuard video inference"
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--window", type=float, default=4)
    parser.add_argument("--stride", type=float, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default="predictions.csv")

    args = parser.parse_args()

    detector = TheftGuard()

    results = detector.predict_video(
        args.video,
        window_seconds=args.window,
        stride_seconds=args.stride,
        threshold=args.threshold
    )

    if not results:
        raise RuntimeError("No predictions generated.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("Windows analyzed:", len(results))
    print(
        "Review windows:",
        sum(r["review_required"] for r in results)
    )
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
