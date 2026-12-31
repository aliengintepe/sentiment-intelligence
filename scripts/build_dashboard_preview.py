"""Render a clearly labeled, data-backed dashboard illustration for README.

This is not a browser screenshot. It uses a real prediction from the trusted
local BERT ONNX artifacts; run from the project root after model import.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from sentiment.runtime import Predictor

ROOT = Path(__file__).resolve().parents[1]

def main():
    example = "Excellent service and friendly staff."
    result = Predictor(ROOT / "artifacts" / "bert", "onnx").predict([example])[0]
    image = Image.new("RGB", (1440, 880), "#f5f7fb")
    draw = ImageDraw.Draw(image)

    def font(size, bold=False):
        candidates = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
                      "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"]
        for candidate in candidates:
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    def label(x, y, value, size=24, color="#24334b", bold=False):
        draw.text((x, y), value, font=font(size, bold), fill=color)

    def panel(bounds, fill="white", outline="#e1e7ef", radius=16):
        draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=outline, width=2)

    label(65, 48, "Sentiment Intelligence", 43, "#19283d", True)
    label(67, 108, "Customer feedback analysis  |  English", 23, "#607089")
    for x, tab in [(67, "Analyze feedback"), (315, "Batch CSV"), (488, "Model benchmark")]:
        label(x, 169, tab, 23, "#193c75" if x == 67 else "#607089", x == 67)
    draw.line((65, 210, 1375, 210), fill="#dbe3ef", width=2)
    draw.line((65, 210, 285, 210), fill="#2866c7", width=4)
    panel((65, 242, 1375, 491))
    label(90, 263, "Model", 20, bold=True)
    panel((90, 294, 666, 347), "#f8fafc")
    label(106, 306, "BERT", 24, bold=True)
    label(694, 263, "Inference engine", 20, bold=True)
    label(694, 309, "ONNX  (selected)     Native", 22, "#2866c7")
    label(90, 366, "Customer feedback", 20, bold=True)
    panel((90, 399, 1197, 465), "#f8fafc")
    label(106, 419, example, 23)
    panel((1210, 399, 1350, 465), "#2866c7", "#2866c7")
    label(1230, 419, "Analyze", 22, "white", True)
    panel((65, 516, 490, 780))
    label(91, 543, "Sentiment", 22, "#607089")
    label(91, 579, result["label"].title(), 46, "#14804a", True)
    label(91, 661, "Model confidence", 22, "#607089")
    label(91, 696, f"{result['confidence']:.1%}", 44, "#19283d", True)
    panel((514, 516, 1375, 780))
    label(542, 543, "Class probabilities", 25, bold=True)
    for index, (name, color) in enumerate([("negative", "#c95a61"), ("neutral", "#c49446"), ("positive", "#14804a")]):
        y = 605 + index * 52
        probability = result["probabilities"][name]
        label(542, y - 4, name.title(), 20)
        draw.rounded_rectangle((680, y, 1240, y + 22), radius=9, fill="#e9eef5")
        width = round(probability * 560)
        if width > 0:
            draw.rounded_rectangle((680, y, 680 + width, y + 22), radius=min(9, width // 2), fill=color)
        label(1255, y - 3, f"{probability:.1%}", 19, bold=True)
    label(67, 804, "Confidence is a model probability, not a guarantee of correctness.", 19, "#607089")
    label(67, 845, "Dashboard interface illustration | Actual BERT ONNX prediction | Not a browser screenshot", 17, "#607089")
    path = ROOT / "docs" / "dashboard-preview.png"
    image.save(path, optimize=True)
    print(path, result)

if __name__ == "__main__":
    main()
